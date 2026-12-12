"""Compare saved defocus checkpoints on the same validation identities only."""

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

from experiments.defocus.defocus_data import PROJECT_ROOT, create_dataloaders
from experiments.defocus.defocus_unet import DefocusUNet
from experiments.defocus.train_defocus import masked_bce_loss
from experiments.defocus.check_defocus_epoch import module_error, outcome


def load_json(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--one-run', type=Path, required=True)
    parser.add_argument('--ten-run', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    configs = [load_json(p / 'run_config.json') for p in [args.one_run, args.ten_run]]
    settings = ['batch_size', 'learning_rate', 'base_channels', 'image_size', 'seed',
                'num_workers', 'resolved_device', 'torch_version', 'model_config',
                'train_identity_count', 'validation_identity_count', 'train_pair_count',
                'validation_pair_count', 'manifest_sha256', 'input_convention',
                'target_convention', 'loss']
    assert all(configs[0][key] == configs[1][key] for key in settings)
    assert configs[0]['epochs'] == 1 and configs[1]['epochs'] == 10
    for config in configs:
        assert config['max_train_batches'] is None
        assert config['max_validation_batches'] is None
        assert config['test_set_used'] is False
    for path, expected in configs[0]['manifest_sha256'].items():
        assert hashlib.sha256((resolve_path(path)).read_bytes()).hexdigest() == expected

    train, loader = create_dataloaders(batch_size=4, train_identities=100,
                                     validation_identities=20)
    assert len(train.dataset.qr_ids) == 100 and len(loader.dataset.qr_ids) == 20
    assert len(train.dataset) == 1300 and len(loader.dataset) == 260
    assert not train.dataset.qr_ids & loader.dataset.qr_ids
    references = {row['pair_id']: row for row in loader.dataset.rows}
    first_id = sorted(loader.dataset.qr_ids)[0]
    decoder = cv2.QRCodeDetector()
    records, panels, results = {}, {}, {}
    paths = {'one_epoch': args.one_run / 'best.pt',
             'ten_epoch_last': args.ten_run / 'last.pt',
             'ten_epoch_best': args.ten_run / 'best.pt'}
    checkpoint_hashes = {}

    for label, path in paths.items():
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if label == 'one_epoch':
            assert checkpoint['epoch'] == 1
        elif label == 'ten_epoch_last':
            assert checkpoint['epoch'] == 10
        expected_steps = checkpoint['epoch'] * 325
        optimizer_steps = {int(state['step'].item())
                           for state in checkpoint['optimizer_state_dict']['state'].values()}
        assert optimizer_steps == {expected_steps}
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        checkpoint_hashes[label] = digest
        if label == 'ten_epoch_best' and checkpoint['epoch'] == results['ten_epoch_last']['epoch']:
            last = torch.load(paths['ten_epoch_last'], map_location='cpu', weights_only=True)
            assert all(torch.equal(value, last['model_state_dict'][key])
                       for key, value in checkpoint['model_state_dict'].items())
            results[label] = copy.deepcopy(results['ten_epoch_last'])
            for record in records.values():
                record[label] = copy.deepcopy(record['ten_epoch_last'])
            for panel in panels.values():
                panel[label] = panel['ten_epoch_last']
            print('Best and last checkpoints are the same epoch; reused identical predictions.', flush=True)
            continue

        model = DefocusUNet(**checkpoint['model_config'])
        model.load_state_dict(checkpoint['model_state_dict'])
        assert all(torch.isfinite(value).all() for value in model.state_dict().values())
        model.eval()
        total_loss = 0.0
        valid_count = tp = fp = fn = tn = 0
        with torch.inference_mode():
            for batch in loader:
                logits = model(batch['image'])
                assert torch.isfinite(logits).all()
                n = int(batch['valid_mask'].sum())
                total_loss += float(masked_bce_loss(logits, batch['target'], batch['valid_mask'])) * n
                valid_count += n
                probs = logits.sigmoid()
                pred = probs > 0.5
                truth, valid = batch['target'].bool(), batch['valid_mask'].bool()
                tp += int((pred & truth & valid).sum())
                fp += int((pred & ~truth & valid).sum())
                fn += int((~pred & truth & valid).sum())
                tn += int((~pred & ~truth & valid).sum())
                for j, pair_id in enumerate(batch['pair_id']):
                    row = references[pair_id]
                    height, width = batch['original_size'][j].tolist()
                    left, _, top, _ = batch['padding'][j].tolist()
                    raw = batch['image'][j, 0, top:top+height, left:left+width].numpy()
                    probability = probs[j, 0, top:top+height, left:left+width].numpy()
                    target = batch['target'][j, 0, top:top+height, left:left+width].numpy()
                    radius, pp, border = (int(row[key]) for key in
                                         ['blur_radius_px', 'pixels_per_module', 'border_modules'])
                    grid_path = resolve_path(row['module_path'])
                    binary = np.where(probability > 0.5, 0, 255).astype(np.uint8)
                    if pair_id not in records:
                        records[pair_id] = {'pair_id': pair_id, 'qr_id': row['qr_id'],
                            'radius': radius, 'expected_payload': row['payload'],
                            'raw': {**outcome(decoder, np.round(raw * 255).astype(np.uint8), row['payload']),
                                    'mer': module_error(1-raw, grid_path, pp, border)}}
                    records[pair_id][label] = {
                        **outcome(decoder, binary, row['payload']),
                        'mer': module_error(probability, grid_path, pp, border)}
                    if row['qr_id'] == first_id and radius in [8, 9, 10, 12]:
                        panel = panels.setdefault(radius, {'raw': raw.copy(), 'target': (1-target).copy()})
                        panel[label] = binary.copy() / 255.0
        loss = total_loss / valid_count
        assert np.isclose(loss, checkpoint['validation_metrics']['loss'], atol=1e-7)
        results[label] = {'epoch': checkpoint['epoch'], 'validation_loss': loss,
            'optimizer_steps': expected_steps,
            'pixel_accuracy': (tp+tn)/valid_count, 'black_f1': 2*tp/(2*tp+fp+fn),
            'black_precision': tp/(tp+fp), 'black_recall': tp/(tp+fn)}
        print(f'{label}: epoch {checkpoint["epoch"]}, validation loss={loss:.6f}', flush=True)

    assert len(records) == 260
    pairs = list(records.values())
    labels = ['raw', *paths]
    for label in labels:
        result = results.setdefault(label, {})
        counts = Counter(record[label]['outcome'] for record in pairs)
        result.update({'decoding': {status: counts[status] for status in ['correct', 'failed', 'wrong payload']},
                       'decode_success_rate': counts['correct']/len(pairs),
                       'module_error_rate': float(np.mean([record[label]['mer'] for record in pairs]))})
        if label != 'raw':
            result['recoveries_vs_raw'] = sum(r['raw']['outcome'] != 'correct' and r[label]['outcome'] == 'correct' for r in pairs)
            result['regressions_vs_raw'] = sum(r['raw']['outcome'] == 'correct' and r[label]['outcome'] != 'correct' for r in pairs)
        if label.startswith('ten_'):
            result['recoveries_vs_one_epoch'] = sum(r['one_epoch']['outcome'] != 'correct' and r[label]['outcome'] == 'correct' for r in pairs)
            result['regressions_vs_one_epoch'] = sum(r['one_epoch']['outcome'] == 'correct' and r[label]['outcome'] != 'correct' for r in pairs)

    old = load_json(args.one_run/'learning_check.json')
    assert checkpoint_hashes['one_epoch'] == old['summary']['checkpoint_sha256']
    old_pairs = {r['pair_id']: r for r in old['pairs']}
    assert set(old_pairs) == set(records)
    for pair_id, record in records.items():
        for original, current in [('raw', 'raw'), ('model', 'one_epoch')]:
            assert record[current]['outcome'] == old_pairs[pair_id][original]['outcome']
            assert record[current]['decoded_payload'] == old_pairs[pair_id][original]['decoded_payload']
    assert np.isclose(results['one_epoch']['validation_loss'], old['summary']['masked_bce'], atol=1e-7)

    with (args.ten_run/'history.csv').open(newline='') as file:
        history = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]
    assert [int(row['epoch']) for row in history] == list(range(1, 11))
    assert all(row['train_pairs'] == 1300 and row['validation_pairs'] == 260
               and row['train_batches'] == 325 and row['validation_batches'] == 65 for row in history)
    assert np.isclose(history[0]['validation_loss'], results['one_epoch']['validation_loss'], atol=1e-7)
    assert results['ten_epoch_best']['epoch'] == int(min(history, key=lambda row: row['validation_loss'])['epoch'])
    per_radius = []
    for radius in range(13):
        rr = [r for r in pairs if r['radius'] == radius]
        assert len(rr) == 20
        per_radius.append({'radius': radius, 'pairs': len(rr), **{
            label: {'correct': sum(r[label]['outcome']=='correct' for r in rr),
                    'module_error_rate': float(np.mean([r[label]['mer'] for r in rr]))} for label in labels}})
    summary = {'validation_identities': 20, 'validation_pairs': 260, 'test_set_used': False,
        'training_identities': sorted(train.dataset.qr_ids),
        'validation_identity_ids': sorted(loader.dataset.qr_ids),
        'matched_settings': {key: configs[0][key] for key in settings},
        'fresh_seeded_runs': True, 'ten_epoch_run_reproduces_original_first_epoch_loss': True,
        'one_epoch_decoding_reproduced_exactly': True,
        'checkpoint_sha256': checkpoint_hashes,
        'checkpoint_selection': 'Minimum validation masked BCE; final epoch also reported',
        'decoding_protocol': 'OpenCV QRCodeDetector; exact payload match; original 290x290 crop; model black probability >0.5 becomes black; no postprocessing',
        'module_scoring': 'Mean black probability per known original module, threshold >0.5; quiet zone excluded',
        'results': results, 'by_radius': per_radius, 'history': history}
    (args.ten_run/'comparison_to_one_epoch.json').write_text(json.dumps({'summary': summary, 'pairs': pairs}, indent=2)+'\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    epochs = [int(row['epoch']) for row in history]
    axes[0].plot(epochs, [r['train_loss'] for r in history], 'o-', label='Training')
    axes[0].plot(epochs, [r['validation_loss'] for r in history], 'o-', label='Validation')
    axes[0].axhline(results['one_epoch']['validation_loss'], color='gray', linestyle=':', label='One-epoch validation')
    axes[0].axvline(results['ten_epoch_best']['epoch'], color='#238b45', linestyle='--', label='Lowest validation loss')
    axes[0].set(xlabel='Epoch', ylabel='Masked binary cross-entropy', title='Loss over 10 total epochs', xticks=epochs)
    axes[0].legend(fontsize=8)
    display = {'raw': 'Raw blurred', 'one_epoch': 'One epoch', 'ten_epoch_last': 'Epoch 10',
               'ten_epoch_best': f'Best validation (epoch {results["ten_epoch_best"]["epoch"]})'}
    for label in labels:
        axes[1].plot(range(13), [r[label]['correct'] for r in per_radius], marker='o',
                     linestyle='--' if label == 'ten_epoch_best' else '-', label=display[label], alpha=.85)
    axes[1].set(xlabel='Disk blur radius (pixels)', ylabel='Correct payloads out of 20 identities',
                title='Same validation identities and decoding protocol', xticks=range(13), yticks=range(0,21,5), ylim=(-.5,20.5))
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(args.ten_run/'training_and_decoding_comparison.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(4, 5, figsize=(13, 11))
    columns = ['raw', 'one_epoch', 'ten_epoch_last', 'ten_epoch_best', 'target']
    for i, radius in enumerate([8, 9, 10, 12]):
        record = next(r for r in pairs if r['qr_id'] == first_id and r['radius'] == radius)
        for j, label in enumerate(columns):
            axes[i,j].imshow(panels[radius][label], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            axes[i,j].set_xticks([])
            axes[i,j].set_yticks([])
            if i == 0:
                axes[i,j].set_title('Clean target' if label == 'target' else display[label], fontsize=10)
            if label != 'target':
                axes[i,j].set_xlabel(record[label]['outcome'], fontsize=9)
        axes[i,0].set_ylabel(f'Radius {radius} px')
    fig.suptitle(f'Validation identity {first_id}: the same image pairs at each checkpoint', fontsize=13)
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(args.ten_run/'validation_comparison.png', dpi=150)
    plt.close(fig)
    print(json.dumps({'results': results, 'by_radius': per_radius}, indent=2), flush=True)


if __name__ == '__main__':
    main()
