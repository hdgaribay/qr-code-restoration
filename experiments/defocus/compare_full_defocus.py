"""Score pilot and full-run checkpoints on shared validation data; never test."""

from experiments.scripts.paths import resolve_path

import argparse
from collections import Counter
import copy
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from experiments.defocus.defocus_data import PROJECT_ROOT, create_dataloaders
from experiments.defocus.defocus_unet import DefocusUNet
from experiments.defocus.train_defocus import masked_bce_loss
from experiments.defocus.check_defocus_epoch import module_error, outcome


def read_json(path):
    return json.loads(path.read_text())


def history(path):
    with path.open(newline='') as file:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]


def aggregate(records, label):
    n = len(records)
    assert n > 0
    counts = Counter(r[label]['outcome'] for r in records)
    result = {'pairs': n, 'identities': len({r['qr_id'] for r in records}),
        'decoding': {status: counts[status] for status in ['correct', 'failed', 'wrong payload']},
        'decode_success_rate': counts['correct']/n,
        'module_error_rate': float(np.mean([r[label]['module_error_rate'] for r in records]))}
    if label != 'raw':
        confusion = np.sum([r[label]['confusion_tp_fp_fn_tn'] for r in records], axis=0)
        tp, fp, fn, tn = (int(value) for value in confusion)
        result.update(validation_loss=float(np.mean([r[label]['masked_bce'] for r in records])),
            pixel_accuracy=(tp+tn)/(tp+fp+fn+tn),
            black_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
            recoveries_vs_raw=sum(r['raw']['outcome'] != 'correct' and r[label]['outcome'] == 'correct' for r in records),
            regressions_vs_raw=sum(r['raw']['outcome'] == 'correct' and r[label]['outcome'] != 'correct' for r in records))
    if label.startswith('full_'):
        result.update(
            recoveries_vs_pilot=sum(r['pilot_best']['outcome'] != 'correct' and r[label]['outcome'] == 'correct' for r in records),
            regressions_vs_pilot=sum(r['pilot_best']['outcome'] == 'correct' and r[label]['outcome'] != 'correct' for r in records))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-run', type=Path, required=True)
    parser.add_argument('--full-run', type=Path, required=True)
    parser.add_argument('--allow-interrupted', action='store_true',
                        help='Evaluate completed epochs after an explicitly stopped training run')
    args = parser.parse_args()
    torch.set_num_threads(2)
    histories = {'pilot':history(args.pilot_run/'history.csv'),
                 'full':history(args.full_run/'history.csv')}
    completed_epochs = len(histories['full'])
    assert completed_epochs >= 1
    configs = [read_json(path/'run_config.json') for path in [args.pilot_run, args.full_run]]
    matched = ['batch_size', 'learning_rate', 'base_channels', 'image_size',
               'seed', 'num_workers', 'resolved_device', 'torch_version', 'model_config',
               'manifest_sha256', 'input_convention', 'target_convention', 'loss']
    assert all(configs[0][key] == configs[1][key] for key in matched)
    assert completed_epochs <= configs[1]['epochs']
    if not args.allow_interrupted:
        assert completed_epochs == configs[1]['epochs']
    assert (configs[0]['train_identity_count'], configs[0]['validation_identity_count']) == (100,20)
    assert (configs[1]['train_identity_count'], configs[1]['validation_identity_count']) == (1600,200)
    for config in configs:
        assert config['max_train_batches'] is None and config['max_validation_batches'] is None
        assert config['test_set_used'] is False
    for path, expected in configs[1]['manifest_sha256'].items():
        assert hashlib.sha256((resolve_path(path)).read_bytes()).hexdigest() == expected

    train, loader = create_dataloaders(batch_size=4)
    assert len(train.dataset.qr_ids) == 1600 and len(loader.dataset.qr_ids) == 200
    assert len(train.dataset) == 20800 and len(loader.dataset) == 2600
    assert not train.dataset.qr_ids & loader.dataset.qr_ids
    references = {r['pair_id']: r for r in loader.dataset.rows}
    previous = read_json(args.pilot_run/'comparison_to_one_epoch.json')
    previous_pairs = {r['pair_id']: r for r in previous['pairs']}
    pilot_ids = set(previous['summary']['validation_identity_ids'])
    assert len(pilot_ids) == 20 and pilot_ids <= loader.dataset.qr_ids
    sample_id = sorted(pilot_ids)[0]
    paths = {'pilot_best': args.pilot_run/'best.pt',
             'full_last': args.full_run/'last.pt', 'full_best': args.full_run/'best.pt'}
    records, panels, metadata = {}, {}, {}
    decoder = cv2.QRCodeDetector()
    for label, path in paths.items():
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        expected_steps = checkpoint['epoch'] * (325 if label == 'pilot_best' else 5200)
        assert {int(state['step']) for state in checkpoint['optimizer_state_dict']['state'].values()} == {expected_steps}
        if label == 'full_last':
            assert checkpoint['epoch'] == completed_epochs
        metadata[label] = {'checkpoint': str(path), 'epoch': checkpoint['epoch'],
            'optimizer_steps': expected_steps,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'training_memory_format': checkpoint['run_config'].get('memory_format', 'contiguous')}
        if label == 'pilot_best':
            assert metadata[label]['sha256'] == previous['summary']['checkpoint_sha256']['ten_epoch_best']
        if label == 'full_best' and checkpoint['epoch'] == metadata['full_last']['epoch']:
            last = torch.load(paths['full_last'], map_location='cpu', weights_only=True)
            assert all(torch.equal(value,last['model_state_dict'][key]) for key,value in checkpoint['model_state_dict'].items())
            for r in records.values():
                r[label] = copy.deepcopy(r['full_last'])
            for panel in panels.values():
                panel[label] = panel['full_last']
            metadata[label]['evaluation_loss_matches_saved_validation'] = True
            print('Full best and last checkpoints match; reused identical predictions.', flush=True)
            continue

        model = DefocusUNet(**checkpoint['model_config'])
        model.load_state_dict(checkpoint['model_state_dict'])
        assert all(torch.isfinite(value).all() for value in model.state_dict().values())
        model.eval()
        loss_sum = 0.0
        valid_count = 0
        with torch.inference_mode():
            for batch_index, batch in enumerate(loader, start=1):
                logits = model(batch['image'])
                assert torch.isfinite(logits).all()
                pixels = int(batch['valid_mask'].sum())
                loss_sum += float(masked_bce_loss(logits,batch['target'],batch['valid_mask'])) * pixels
                valid_count += pixels
                probs = logits.sigmoid()
                pred, truth, valid = probs > .5, batch['target'].bool(), batch['valid_mask'].bool()
                confusion = torch.stack([
                    (pred & truth & valid).sum(dim=(1,2,3)),
                    (pred & ~truth & valid).sum(dim=(1,2,3)),
                    (~pred & truth & valid).sum(dim=(1,2,3)),
                    (~pred & ~truth & valid).sum(dim=(1,2,3))], dim=1).tolist()
                for j,pair_id in enumerate(batch['pair_id']):
                    row = references[pair_id]
                    h,w = batch['original_size'][j].tolist()
                    left,_,top,_ = batch['padding'][j].tolist()
                    raw = batch['image'][j,0,top:top+h,left:left+w].numpy()
                    probability = probs[j,0,top:top+h,left:left+w].numpy()
                    target = batch['target'][j,0,top:top+h,left:left+w]
                    item_loss = float(F.binary_cross_entropy_with_logits(logits[j,0,top:top+h,left:left+w],target))
                    pp,border = int(row['pixels_per_module']),int(row['border_modules'])
                    radius = int(row['blur_radius_px'])
                    grid = resolve_path(row['module_path'])
                    binary = np.where(probability > .5,0,255).astype(np.uint8)
                    if pair_id not in records:
                        records[pair_id] = {'pair_id':pair_id,'qr_id':row['qr_id'],
                            'expected_payload':row['payload'],'radius':radius,
                            'in_original_pilot_validation':row['qr_id'] in pilot_ids,
                            'raw':{**outcome(decoder,np.round(raw*255).astype(np.uint8),row['payload']),
                                   'module_error_rate':module_error(1-raw,grid,pp,border)}}
                    records[pair_id][label] = {**outcome(decoder,binary,row['payload']),
                        'module_error_rate':module_error(probability,grid,pp,border),
                        'masked_bce':item_loss,'confusion_tp_fp_fn_tn':confusion[j]}
                    if row['qr_id'] == sample_id and radius in [8,10,11,12]:
                        panel = panels.setdefault(radius,{'raw':raw.copy(),'target':1-target.numpy()})
                        panel[label] = binary.copy()/255.0
                if batch_index % 100 == 0:
                    print(f'{label}: {batch_index}/{len(loader)} validation batches scored', flush=True)
        loss = loss_sum/valid_count
        if label != 'pilot_best':
            assert np.isclose(loss,checkpoint['validation_metrics']['loss'],atol=1e-7,rtol=1e-5)
        metadata[label]['evaluation_loss_matches_saved_validation'] = True if label != 'pilot_best' else None
        if label == 'pilot_best':
            metadata[label]['validation_reference_note'] = 'Saved loss uses 20 identities; this evaluation uses 200. The original 20-identity loss and decoding are verified separately.'
        print(f'{label}: epoch {checkpoint["epoch"]}, shared validation loss={loss:.7f}',flush=True)

    pairs = list(records.values())
    assert len(pairs) == 2600
    original = [r for r in pairs if r['in_original_pilot_validation']]
    assert len(original) == 260 and {r['pair_id'] for r in original} == set(previous_pairs)
    for record in original:
        old = previous_pairs[record['pair_id']]
        for label,old_label in [('raw','raw'),('pilot_best','ten_epoch_best')]:
            assert record[label]['outcome'] == old[old_label]['outcome']
            assert record[label]['decoded_payload'] == old[old_label]['decoded_payload']
    labels = ['raw',*paths]
    populations = {'all_200_validation_identities':pairs,
                   'original_20_pilot_validation_identities':original,
                   'other_180_validation_identities':[r for r in pairs if not r['in_original_pilot_validation']]}
    results = {name:{label:aggregate(rows,label) for label in labels} for name,rows in populations.items()}
    assert np.isclose(results['original_20_pilot_validation_identities']['pilot_best']['validation_loss'],
                      previous['summary']['results']['ten_epoch_best']['validation_loss'],atol=1e-7)
    radius_results = []
    for radius in range(13):
        rr = [r for r in pairs if r['radius'] == radius]
        assert len(rr) == 200
        radius_results.append({'radius':radius,'results':{label:aggregate(rr,label) for label in labels}})
    for name,rows in histories.items():
        expected_epochs = 10 if name == 'pilot' else completed_epochs
        assert [int(row['epoch']) for row in rows] == list(range(1,expected_epochs+1))
        expected = (1300,260,325,65) if name == 'pilot' else (20800,2600,5200,650)
        for row in rows:
            assert tuple(int(row[key]) for key in ['train_pairs','validation_pairs','train_batches','validation_batches']) == expected
    assert metadata['full_best']['epoch'] == int(min(histories['full'],key=lambda r:r['validation_loss'])['epoch'])
    summary = {'test_set_used':False,'validation_identities':200,'validation_pairs':2600,
        'planned_full_epochs':configs[1]['epochs'],'completed_full_epochs':completed_epochs,
        'training_stopped_by_user':args.allow_interrupted and completed_epochs < configs[1]['epochs'],
        'training_identity_counts':{'pilot':100,'full':1600},
        'full_training_identities':sorted(train.dataset.qr_ids),
        'validation_identity_ids':sorted(loader.dataset.qr_ids),
        'original_pilot_validation_ids':sorted(pilot_ids),
        'matched_training_settings':{key:configs[0][key] for key in matched},
        'comparison_scope':'Both trained models scored on identical full validation set; original pilot subset also reported',
        'training_budget_note':f'Full run completed {completed_epochs} epochs ({completed_epochs*5200} optimizer steps); pilot completed 10 (3250 steps). Both data and training compute differ.',
        'checkpoint_selection':'Minimum validation masked BCE within each run; full final checkpoint also scored',
        'decoding_protocol':'OpenCV QRCodeDetector; exact payload match; original 290x290 crop; model black probability >0.5 becomes black; no postprocessing',
        'module_scoring':'Mean black probability per known original module; threshold >0.5; quiet zone excluded',
        'pixel_scoring':'Original image pixels including original quiet zone; artificial padding excluded',
        'pilot_subset_decoding_reproduced_exactly':True,'checkpoints':metadata,
        'results':results,'by_radius':radius_results,'history':histories}
    (args.full_run/'comparison_to_pilot.json').write_text(json.dumps({'summary':summary,'pairs':pairs},indent=2)+'\n')
    make_plots(args.full_run,summary,panels,sample_id,pairs)
    print(json.dumps({'checkpoints':metadata,'shared_validation_results':results['all_200_validation_identities']},indent=2),flush=True)


def make_plots(run,summary,panels,sample_id,pairs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    display = {'raw':'Raw blurred','pilot_best':f'Pilot best (epoch {summary["checkpoints"]["pilot_best"]["epoch"]})',
               'full_last':f'Full last (epoch {summary["checkpoints"]["full_last"]["epoch"]})',
               'full_best':f'Full best (epoch {summary["checkpoints"]["full_best"]["epoch"]})'}
    fig,axes = plt.subplots(1,2,figsize=(13,4.8))
    for name,rows in summary['history'].items():
        for key,style in [('train_loss','--'),('validation_loss','-')]:
            label = f'{name.capitalize()} {"training" if key=="train_loss" else "validation"}'
            axes[0].plot([r['epoch'] for r in rows],[r[key] for r in rows],style,marker='o',label=label)
    axes[0].set(xlabel='Epoch',ylabel='Masked binary cross-entropy (log scale)',
                title='Training history: validation set sizes differ',xticks=range(1,11),yscale='log')
    axes[0].legend(fontsize=8)
    for label in display:
        axes[1].plot(range(13),[r['results'][label]['decode_success_rate']*100 for r in summary['by_radius']],
                     '--' if label=='full_best' else '-',marker='o',label=display[label],alpha=.85)
    axes[1].set(xlabel='Disk blur radius (pixels)',ylabel='Correct payloads (%)',
                title='Shared validation: same 200 identities for all models',xticks=range(13),ylim=(-2,102))
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(run/'pilot_vs_full_comparison.png',dpi=160)
    plt.close(fig)

    fig,axes=plt.subplots(4,5,figsize=(13,11))
    for i,radius in enumerate([8,10,11,12]):
        record=next(r for r in pairs if r['qr_id']==sample_id and r['radius']==radius)
        for j,label in enumerate(['raw','pilot_best','full_last','full_best','target']):
            axes[i,j].imshow(panels[radius][label],cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            axes[i,j].set_xticks([])
            axes[i,j].set_yticks([])
            if i==0:
                axes[i,j].set_title('Clean target' if label=='target' else display[label],fontsize=10)
            if label!='target':
                axes[i,j].set_xlabel(record[label]['outcome'],fontsize=9)
        axes[i,0].set_ylabel(f'Radius {radius} px')
    fig.suptitle(f'Validation identity {sample_id}: pilot versus full-data models',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(run/'validation_comparison.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    main()
