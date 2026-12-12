"""Compare seeded initialization with a trained checkpoint on validation only."""

from experiments.scripts.paths import resolve_path

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from experiments.defocus.defocus_data import PROJECT_ROOT, create_dataloaders
from experiments.defocus.defocus_unet import DefocusUNet
from experiments.defocus.train_defocus import masked_bce_loss


def module_error(black_probability, matrix_path, pixels_per_module, border):
    modules = np.load(matrix_path, allow_pickle=False)
    nrows, ncols = modules.shape
    if black_probability.shape != (nrows * pixels_per_module, ncols * pixels_per_module):
        raise ValueError('Module grid does not match the known synthetic geometry')
    means = black_probability.reshape(nrows, pixels_per_module, ncols, pixels_per_module).mean(axis=(1, 3))
    estimated = means > 0.5
    core = (slice(border, -border), slice(border, -border)) if border else (slice(None), slice(None))
    return float(np.mean(estimated[core] != modules[core]))


def outcome(decoder, pixels, payload):
    text, _, _ = decoder.detectAndDecode(pixels)
    return {'outcome': 'correct' if text == payload else ('failed' if not text else 'wrong payload'),
            'decoded_payload': text}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--initial', action='store_true')
    parser.add_argument('--initial-reference', type=Path,
                        default=PROJECT_ROOT/'results/defocus_unet/initial_validation_seed42.json')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    initial = DefocusUNet(base_channels=16)
    if args.initial:
        model = initial
        checkpoint = None
    else:
        checkpoint = torch.load(args.run_dir / 'best.pt', map_location='cpu', weights_only=True)
        assert checkpoint['run_config']['train_identity_count'] == 100
        assert checkpoint['run_config']['validation_identity_count'] == 20
        assert checkpoint['run_config']['epochs'] == 1
        assert checkpoint['run_config']['max_train_batches'] is None
        assert checkpoint['run_config']['max_validation_batches'] is None
        model = DefocusUNet(**checkpoint['model_config'])
        model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    _, loader = create_dataloaders(batch_size=4, train_identities=100, validation_identities=20)
    references = {r['pair_id']: r for r in loader.dataset.rows}
    first_id = sorted(loader.dataset.qr_ids)[0]
    decoder = cv2.QRCodeDetector()
    losses = 0.0
    valid_total = 0
    tp = fp = fn = tn = 0
    black_sum = white_sum = 0.0
    count = 0
    by_radius = defaultdict(list)
    pairs = []
    panels = {}

    with torch.inference_mode():
        for batch in loader:
            logits = model(batch['image'])
            assert torch.isfinite(logits).all()
            loss = masked_bce_loss(logits, batch['target'], batch['valid_mask'])
            pixels = int(batch['valid_mask'].sum().item())
            losses += loss.item() * pixels
            valid_total += pixels
            probs = logits.sigmoid()
            valid = batch['valid_mask'].bool()
            truth = batch['target'].bool()
            pred = probs > 0.5
            tp += int((pred & truth & valid).sum())
            fp += int((pred & ~truth & valid).sum())
            fn += int((~pred & truth & valid).sum())
            tn += int((~pred & ~truth & valid).sum())
            black_sum += float(probs[truth & valid].sum())
            white_sum += float(probs[~truth & valid].sum())

            for j, pair_id in enumerate(batch['pair_id']):
                row = references[pair_id]
                height, width = batch['original_size'][j].tolist()
                left, right, top, bottom = batch['padding'][j].tolist()
                raw = batch['image'][j, 0, top:top+height, left:left+width].numpy()
                probability = probs[j, 0, top:top+height, left:left+width].numpy()
                target = batch['target'][j, 0, top:top+height, left:left+width].numpy()
                pp = int(row['pixels_per_module'])
                border = int(row['border_modules'])
                path = resolve_path(row['module_path'])
                predicted_mer = module_error(probability, path, pp, border)
                record = dict(pair_id=pair_id, qr_id=row['qr_id'], radius=int(row['blur_radius_px']),
                              model_mer=predicted_mer, raw_mer=module_error(1.0-raw, path, pp, border))
                if not args.initial:
                    raw_pixels = np.round(raw * 255).astype(np.uint8)
                    restored_pixels = np.where(probability > 0.5, 0, 255).astype(np.uint8)
                    record['raw'] = outcome(decoder, raw_pixels, row['payload'])
                    record['model'] = outcome(decoder, restored_pixels, row['payload'])
                    raw_good = record['raw']['outcome'] == 'correct'
                    model_good = record['model']['outcome'] == 'correct'
                    record['recovery'] = not raw_good and model_good
                    record['regression'] = raw_good and not model_good
                    if row['qr_id'] == first_id and record['radius'] in [0, 8, 12]:
                        panels[record['radius']] = (raw.copy(), probability.copy(), restored_pixels.copy(), (1-target).copy(), record)
                pairs.append(record)
                by_radius[record['radius']].append(record)
                count += 1

    assert count == 260 and len({r['qr_id'] for r in pairs}) == 20
    summary = {
        'phase': 'initialization' if args.initial else 'after_one_epoch',
        'validation_identities': 20, 'validation_pairs': count,
        'masked_bce': losses / valid_total,
        'pixel_accuracy': (tp+tn) / valid_total,
        'always_white_pixel_accuracy': (tn+fp) / valid_total,
        'black_precision': tp / (tp+fp) if tp+fp else 0.0,
        'black_recall': tp / (tp+fn) if tp+fn else 0.0,
        'black_f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0,
        'predicted_black_fraction': (tp+fp) / valid_total,
        'true_black_fraction': (tp+fn) / valid_total,
        'mean_black_probability_on_black_pixels': black_sum/(tp+fn),
        'mean_black_probability_on_white_pixels': white_sum/(tn+fp),
        'model_mer': float(np.mean([r['model_mer'] for r in pairs])),
        'raw_mer': float(np.mean([r['raw_mer'] for r in pairs])),
        'module_scoring': 'Mean black probability per original module, threshold >0.5; quiet zone excluded; known synthetic grid',
        'pixel_scoring': 'Original image pixels, including original quiet zone; artificial padding excluded',
        'test_set_used': False,
    }
    if args.initial:
        output = args.initial_reference
    else:
        assert np.isclose(summary['masked_bce'], checkpoint['validation_metrics']['loss'], atol=1e-7)
        changed = [name for name, value in model.state_dict().items() if not torch.equal(value, initial.state_dict()[name])]
        summary['changed_parameter_tensors'] = len(changed)
        summary['total_parameter_tensors'] = len(model.state_dict())
        summary['checkpoint_sha256'] = hashlib.sha256((args.run_dir/'best.pt').read_bytes()).hexdigest()
        summary['raw_decoding'] = dict(Counter(r['raw']['outcome'] for r in pairs))
        summary['model_decoding'] = dict(Counter(r['model']['outcome'] for r in pairs))
        summary['recoveries'] = sum(r['recovery'] for r in pairs)
        summary['regressions'] = sum(r['regression'] for r in pairs)
        summary['by_radius'] = [dict(radius=radius, n=len(rr),
            raw_correct=sum(r['raw']['outcome']=='correct' for r in rr),
            model_correct=sum(r['model']['outcome']=='correct' for r in rr),
            raw_mer=float(np.mean([r['raw_mer'] for r in rr])),
            model_mer=float(np.mean([r['model_mer'] for r in rr]))) for radius,rr in sorted(by_radius.items())]
        before = json.loads(args.initial_reference.read_text())['summary']
        summary['initial_validation'] = before
        summary['checkpoint_validation_matches_training_log'] = True
        output = args.run_dir / 'learning_check.json'

        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(3,4,figsize=(11,8.5))
        for i,radius in enumerate([0,8,12]):
            raw, probability, restored, target, record = panels[radius]
            for j,(array,title) in enumerate([(raw,'Blurred input'),(1-probability,'Network probability image'),(restored/255,'Network binary output'),(target,'Clean target')]):
                axes[i,j].imshow(array,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
                axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
                if i==0:axes[i,j].set_title(title,fontsize=11)
            axes[i,0].set_ylabel(f'Radius {radius} px',fontsize=11)
            axes[i,2].set_xlabel(f"Decode: {record['model']['outcome']}",fontsize=10)
        fig.suptitle(f'Validation identity {first_id}: predictions after one epoch',fontsize=14)
        fig.tight_layout(rect=(0,0,1,0.96))
        fig.savefig(args.run_dir/'validation_examples.png',dpi=150)
        plt.close(fig)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'summary':summary,'pairs':pairs},indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
