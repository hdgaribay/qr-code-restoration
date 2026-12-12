"""Compare saved U-Net validation scores with the existing RL baseline.

Only the locked validation manifest is evaluated. The saved U-Net results are
reused after verifying the checkpoint, manifest hashes, and exact pair coverage.
RL uses the known synthetic disk radius, not a PSF estimated from a photograph.
"""

from experiments.scripts.paths import resolve_path

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import scipy
import skimage
from skimage.restoration import richardson_lucy
import torch

from experiments.scripts.synthetic.defocus.defocus import disk_psf
from experiments.defocus.defocus_data import DefocusDataset, PROJECT_ROOT
from experiments.defocus.defocus_unet import DefocusUNet


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_image(path):
    with Image.open(path) as image:
        return np.array(image.convert('L'))


def decode(detector, pixels, payload):
    try:
        text, _, _ = detector.detectAndDecode(pixels)
    except cv2.error as error:
        # A decoder exception is a failure to decode this image, not an exclusion.
        return {'outcome':'failed','decoded_payload':'','decoder_error':str(error)}
    return {'outcome': 'correct' if text == payload else ('failed' if not text else 'wrong payload'),
            'decoded_payload': text}


def restore_rl(image, radius, iterations):
    """Preserve the original float64, white-padding, and clipping conventions."""
    if radius < 0 or iterations < 1:
        raise ValueError('Radius must be nonnegative and iterations positive')
    image = np.asarray(image, dtype=np.float64)
    if radius == 0:
        # Identity PSF: also avoids the empty crop produced by [0:-0].
        return image.copy()
    padding = 2 * radius
    padded = np.pad(image, padding, mode='constant', constant_values=1.0)
    restored = richardson_lucy(padded, disk_psf(radius), num_iter=iterations, clip=False)
    restored = restored[padding:-padding, padding:-padding]
    if restored.shape != image.shape or not np.isfinite(restored).all():
        raise ValueError('Invalid restoration geometry or non-finite values')
    return np.clip(restored, 0.0, 1.0)


def grayscale_uint8(restored):
    return np.round(np.clip(restored, 0.0, 1.0) * 255).astype(np.uint8)


def module_error(black_probability, modules, pixels_per_module, border):
    nrows, ncols = modules.shape
    expected = (nrows*pixels_per_module, ncols*pixels_per_module)
    if black_probability.shape != expected:
        raise ValueError('Image does not match the known synthetic module geometry')
    means = black_probability.reshape(nrows, pixels_per_module, ncols, pixels_per_module).mean(axis=(1,3))
    core = (slice(border,-border), slice(border,-border)) if border else (slice(None),slice(None))
    return float(np.mean((means > .5)[core] != modules[core]))


def verify_legacy_outputs():
    """Compare actual saved development images, rather than an implementation copy."""
    count = 0
    for radius in [7,9,12]:
        original = PROJECT_ROOT/f'datasets/synthetic/development/blurred/qr_0001/r{radius}/qr_0001_blur_r{radius}.png'
        image = read_image(original).astype(np.float64)/255.0
        for iterations in [5,20,40]:
            expected = PROJECT_ROOT/f'results/defocus_development/rl_deconv/iter_{iterations}/qr_0001/r{radius}/qr_0001_blur_r{radius}_rl.png'
            observed = grayscale_uint8(restore_rl(image,radius,iterations))
            if not np.array_equal(observed,read_image(expected)):
                raise ValueError(f'RL no longer reproduces the saved baseline: {expected}')
            count += 1
    clean_control = np.array([[0.,1.],[1.,0.]])
    assert np.array_equal(restore_rl(clean_control,0,20),clean_control)
    return count


def aggregate(records, method):
    counts = Counter(record['methods'][method]['outcome'] for record in records)
    n = len(records)
    result = {'pairs':n, 'identities':len({r['qr_id'] for r in records}),
        'correct':counts['correct'], 'failed':counts['failed'], 'wrong_payload':counts['wrong payload'],
        'decoder_errors':sum('decoder_error' in r['methods'][method] for r in records),
        'decode_success_rate':counts['correct']/n,
        'module_error_rate':float(np.mean([r['methods'][method]['module_error_rate'] for r in records]))}
    if method != 'raw':
        result['recoveries_vs_raw'] = sum(r['methods']['raw']['outcome'] != 'correct' and r['methods'][method]['outcome'] == 'correct' for r in records)
        result['regressions_vs_raw'] = sum(r['methods']['raw']['outcome'] == 'correct' and r['methods'][method]['outcome'] != 'correct' for r in records)
    if method.startswith('rl_'):
        result['unet_recovers_rl_failures'] = sum(r['methods'][method]['outcome'] != 'correct' and r['methods']['unet_epoch2']['outcome'] == 'correct' for r in records)
        result['rl_recovers_unet_failures'] = sum(r['methods'][method]['outcome'] == 'correct' and r['methods']['unet_epoch2']['outcome'] != 'correct' for r in records)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unet-run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--iterations', nargs='+', type=int, default=[5,10,20,40])
    parser.add_argument('--resume', action='store_true',
                        help='Continue this exact comparison from completed per-pair records')
    args = parser.parse_args()
    iterations = sorted(set(args.iterations))
    if not iterations or min(iterations) < 1 or 20 not in iterations:
        parser.error('Iteration settings must be positive and include the preselected 20-iteration baseline')
    torch.set_num_threads(2)
    source_path = args.unet_run/'comparison_to_pilot.json'
    source = json.loads(source_path.read_text())
    config = json.loads((args.unet_run/'run_config.json').read_text())
    expected_checkpoint_hash = source['summary']['checkpoints']['full_best']['sha256']
    checkpoint_path = args.unet_run/'best.pt'
    assert sha256(checkpoint_path) == expected_checkpoint_hash
    checkpoint = torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    assert checkpoint['epoch'] == 2
    assert not source['summary']['test_set_used'] and not config['test_set_used']
    for path, expected in config['manifest_sha256'].items():
        assert sha256(resolve_path(path)) == expected, path
    dataset = DefocusDataset('validation')
    assert len(dataset.qr_ids) == 200 and len(dataset) == 2600
    previous = {r['pair_id']:r for r in source['pairs']}
    assert len(previous) == 2600 and set(previous) == {r['pair_id'] for r in dataset.rows}
    assert dataset.qr_ids == set(source['summary']['validation_identity_ids'])
    legacy_checks = verify_legacy_outputs()
    print(f'Verified {legacy_checks} saved RL images byte-for-byte and radius-0 handling.',flush=True)

    grids, clean_images = {}, {}
    for row in dataset.rows:
        if row['qr_id'] in grids:
            continue
        grid = np.load(resolve_path(row['module_path']),allow_pickle=False)
        clean = read_image(resolve_path(row['clean_image_path']))
        pp,border = int(row['pixels_per_module']),int(row['border_modules'])
        assert np.array_equal(np.repeat(np.repeat(grid,pp,axis=0),pp,axis=1),clean < 128)
        assert module_error((clean < 128).astype(np.float32),grid,pp,border) == 0
        grids[row['qr_id']],clean_images[row['qr_id']] = grid,clean
    assert len(grids) == 200
    output = args.output_dir.resolve()
    if args.resume:
        assert (output/'run_config.json').is_file()
        assert (output/'per_pair_results.jsonl').is_file()
    else:
        output.mkdir(parents=True,exist_ok=False)
    methods = ['raw',*[f'rl_{n}_gray' for n in iterations],*[f'rl_{n}_binary' for n in iterations],'unet_epoch2']
    experiment = {'created_utc':datetime.now(timezone.utc).isoformat(),'scope':'Synthetic validation comparison',
        'validation_identities':200,'validation_pairs':2600,'radii_px':list(range(13)),
        'test_set_used':False,'iteration_settings':iterations,'preselected_rl_iterations':20,
        'rl_iteration_selection':'20 selected on earlier separate 20-identity development data; other settings are a validation sensitivity analysis',
        'rl_psf':'Known true synthetic disk radius from pair metadata; no PSF estimation',
        'rl_boundary':'White padding of 2*radius pixels; crop back to original image',
        'rl_dtype':'float64','rl_clip':'clip=False in scikit-image, then clip image to [0,1]',
        'rl_gray_decoding':'Round clipped restoration*255 to uint8, matching original PNG baseline',
        'rl_binary_decoding':'Fixed threshold: black intensity >0.5 becomes black, matching U-Net threshold convention',
        'radius_zero':'Identity PSF, image passed through unchanged',
        'unet_epoch':2,'unet_checkpoint':str(checkpoint_path.resolve()),'unet_checkpoint_sha256':expected_checkpoint_hash,
        'unet_scores_source':str(source_path.resolve()),'unet_scores_source_sha256':sha256(source_path),
        'unet_scores_reused':True,'unet_input':'Blurred image only; radius and ground-truth grid are not network inputs',
        'manifest_sha256':config['manifest_sha256'],
        'legacy_output_checks_passed':legacy_checks,'clean_grid_alignment_checks_passed':200,
        'decoder':'cv2.QRCodeDetector.detectAndDecode, exact expected-payload match',
        'decoder_error_policy':'OpenCV exceptions count as failed decodes, remain in the denominator, and are recorded separately with error details',
        'module_scoring':'Mean pre-binarization black intensity/probability per known module; float32; >0.5 is black; quiet zone excluded. RL gray and binary share the same underlying restoration MER.',
        'versions':{'opencv':cv2.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'scikit_image':skimage.__version__,'torch':str(torch.__version__)}}
    records = []
    if args.resume:
        prior_config = json.loads((output/'run_config.json').read_text())
        for key in ['iteration_settings','preselected_rl_iterations','rl_psf','rl_boundary',
                    'rl_dtype','rl_clip','rl_gray_decoding','rl_binary_decoding','radius_zero',
                    'unet_epoch','unet_checkpoint_sha256','unet_scores_source_sha256',
                    'manifest_sha256','module_scoring','versions']:
            assert prior_config[key] == experiment[key], key
        records = [json.loads(line) for line in (output/'per_pair_results.jsonl').read_text().splitlines()]
        assert len(records) == len({r['pair_id'] for r in records})
        assert {r['pair_id'] for r in records} <= set(previous)
        for r in records:
            assert set(r['methods']) == set(methods)
            assert sha256(resolve_path(r['blurred_image_path'])) == r['blurred_image_sha256']
            assert r['payload'] == previous[r['pair_id']]['expected_payload']
        experiment['created_utc'] = prior_config['created_utc']
        experiment['resumed_utc'] = datetime.now(timezone.utc).isoformat()
        experiment['resumed_completed_pairs'] = len(records)
        print(f'Resuming {len(records)} verified completed pairs; all inputs and settings unchanged.',flush=True)
    (output/'run_config.json').write_text(json.dumps(experiment,indent=2)+'\n')
    detector = cv2.QRCodeDetector()
    panels = {}
    completed_ids = {r['pair_id'] for r in records}
    sample_id = sorted(dataset.qr_ids)[0]
    started = time.perf_counter()
    with (output/'per_pair_results.jsonl').open('a' if args.resume else 'w') as per_pair:
        for index,row in enumerate(dataset.rows,start=1):
            pair_id,qr_id = row['pair_id'],row['qr_id']
            prior = previous[pair_id]
            radius = int(row['blur_radius_px'])
            assert prior['radius'] == radius and prior['expected_payload'] == row['payload']
            if pair_id in completed_ids:
                if qr_id == sample_id and radius in [7,8,9,12]:
                    pixels = read_image(resolve_path(row['blurred_image_path']))
                    restored = restore_rl(pixels.astype(np.float64)/255.0,radius,20)
                    panels[radius] = {'raw':pixels.copy(),'rl_20_gray':grayscale_uint8(restored),
                        'rl_20_binary':np.where((1-restored).astype(np.float32) > .5,0,255).astype(np.uint8),
                        'target':clean_images[qr_id],'row':row}
                continue
            image_path = resolve_path(row['blurred_image_path'])
            pixels = read_image(image_path)
            image = pixels.astype(np.float64)/255.0
            pp,border = int(row['pixels_per_module']),int(row['border_modules'])
            grid = grids[qr_id]
            raw = {**decode(detector,pixels,row['payload']),
                   'module_error_rate':module_error(1-pixels.astype(np.float32)/255.0,grid,pp,border)}
            assert raw['outcome'] == prior['raw']['outcome']
            assert raw['decoded_payload'] == prior['raw']['decoded_payload']
            assert np.isclose(raw['module_error_rate'],prior['raw']['module_error_rate'],atol=1e-12)
            unet = prior['full_best']
            record = {'pair_id':pair_id,'qr_id':qr_id,'payload':row['payload'],'radius_px':radius,
                'blurred_image_path':row['blurred_image_path'],'blurred_image_sha256':sha256(image_path),
                'methods':{'raw':raw,'unet_epoch2':{key:unet[key] for key in ['outcome','decoded_payload','module_error_rate']}}}
            for n in iterations:
                restored = restore_rl(image,radius,n)
                gray_pixels = grayscale_uint8(restored)
                black_probability = (1-restored).astype(np.float32)
                binary_pixels = np.where(black_probability > .5,0,255).astype(np.uint8)
                mer = module_error(black_probability,grid,pp,border)
                record['methods'][f'rl_{n}_gray'] = {**decode(detector,gray_pixels,row['payload']),'module_error_rate':mer}
                record['methods'][f'rl_{n}_binary'] = {**decode(detector,binary_pixels,row['payload']),'module_error_rate':mer}
                if qr_id == sample_id and radius in [7,8,9,12] and n == 20:
                    panels[radius] = {'raw':pixels.copy(),'rl_20_gray':gray_pixels.copy(),
                        'rl_20_binary':binary_pixels.copy(),'target':clean_images[qr_id], 'row':row}
            records.append(record)
            per_pair.write(json.dumps(record)+'\n')
            if index % 100 == 0:
                per_pair.flush()
                print(f'Scored {index}/2600 pairs ({len({r["qr_id"] for r in records})}/200 identities); elapsed {time.perf_counter()-started:.1f}s',flush=True)
    assert len(records) == 2600 and len({r['qr_id'] for r in records}) == 200
    totals = {method:aggregate(records,method) for method in methods}
    per_radius = []
    for radius in range(13):
        rr = [r for r in records if r['radius_px'] == radius]
        assert len(rr) == 200
        per_radius.append({'radius_px':radius,'methods':{method:aggregate(rr,method) for method in methods}})
    summary = {**experiment,'last_invocation_processing_seconds':time.perf_counter()-started,
        'timing_scope':'Comparison processing includes restoration and decoding; resumed runs report only the last invocation. U-Net scores are reused, so these timings are not a method-speed benchmark.',
        'results':totals,'by_radius':per_radius,
        'best_rl_gray_on_validation':max((f'rl_{n}_gray' for n in iterations),key=lambda key:totals[key]['correct']),
        'best_rl_binary_on_validation':max((f'rl_{n}_binary' for n in iterations),key=lambda key:totals[key]['correct'])}
    assert totals['unet_epoch2']['correct'] == source['summary']['results']['all_200_validation_identities']['full_best']['decoding']['correct']
    (output/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    make_plots(output,summary,panels,checkpoint,previous,sample_id)
    make_best_examples(output,summary,dataset,checkpoint,previous)
    print(json.dumps({'results':totals,'best_rl_gray_on_validation':summary['best_rl_gray_on_validation'],
                      'best_rl_binary_on_validation':summary['best_rl_binary_on_validation'],'test_set_used':False},indent=2),flush=True)


def make_plots(output,summary,panels,checkpoint,previous,sample_id):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(13,4.8))
    for ax,suffix,title in zip(axes,['gray','binary'],['Original grayscale RL output','RL with a fixed 0.5 threshold']):
        selected = ['raw',*[f'rl_{n}_{suffix}' for n in summary['iteration_settings']],'unet_epoch2']
        for key in selected:
            label = 'Raw input' if key == 'raw' else ('U-Net epoch 2' if key == 'unet_epoch2' else f'RL {key.split("_")[1]} iterations')
            values = [r['methods'][key]['decode_success_rate']*100 for r in summary['by_radius']]
            ax.plot(range(13),values,marker='o',label=label,linestyle='--' if key == 'unet_epoch2' else '-')
        ax.set(xlabel='Disk blur radius (pixels)',ylabel='Correct payloads (%)',title=title,xticks=range(13),ylim=(-2,102))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Same 200 validation identities; known disk PSF supplied to RL',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(output/'decoding_by_radius.png',dpi=160)
    plt.close(fig)

    model = DefocusUNet(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    detector = cv2.QRCodeDetector()
    fig,axes = plt.subplots(4,5,figsize=(13,11))
    for i,radius in enumerate([7,8,9,12]):
        panel = panels[radius]
        image = panel['raw'].astype(np.float32)/255.0
        image = torch.from_numpy(np.pad(image,15,constant_values=1.0))[None,None]
        with torch.inference_mode():
            probability = model(image).sigmoid()[0,0,15:-15,15:-15].numpy()
        panel['unet_epoch2'] = np.where(probability > .5,0,255).astype(np.uint8)
        row = panel['row']
        decoded = decode(detector,panel['unet_epoch2'],row['payload'])
        assert decoded['outcome'] == previous[row['pair_id']]['full_best']['outcome']
        for j,(key,title) in enumerate([('raw','Raw blurred'),('rl_20_gray','RL 20 iterations'),
                                        ('rl_20_binary','RL 20 + threshold'),('unet_epoch2','U-Net epoch 2'),('target','Clean target')]):
            axes[i,j].imshow(panel[key],cmap='gray',vmin=0,vmax=255,interpolation='nearest')
            axes[i,j].set_xticks([])
            axes[i,j].set_yticks([])
            if i == 0:
                axes[i,j].set_title(title,fontsize=10)
            if key != 'target':
                axes[i,j].set_xlabel(decode(detector,panel[key],row['payload'])['outcome'],fontsize=9)
        axes[i,0].set_ylabel(f'Radius {radius} px')
    fig.suptitle(f'Validation identity {sample_id}: original RL baseline and epoch-2 U-Net',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(output/'restoration_examples.png',dpi=150)
    plt.close(fig)


def make_best_examples(output,summary,dataset,checkpoint,previous):
    """Show the strongest checked classical configuration alongside the U-Net."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected = summary['best_rl_binary_on_validation']
    iterations = int(selected.split('_')[1])
    sample_id = sorted(dataset.qr_ids)[0]
    model = DefocusUNet(**checkpoint['model_config']).eval()
    model.load_state_dict(checkpoint['model_state_dict'])
    detector = cv2.QRCodeDetector()
    fig,axes = plt.subplots(4,5,figsize=(13,11))
    for i,radius in enumerate([8,9,10,12]):
        row = next(r for r in dataset.rows if r['qr_id']==sample_id and int(r['blur_radius_px'])==radius)
        raw = read_image(resolve_path(row['blurred_image_path']))
        restored = restore_rl(raw.astype(np.float64)/255.0,radius,iterations)
        gray = grayscale_uint8(restored)
        binary = np.where((1-restored).astype(np.float32) > .5,0,255).astype(np.uint8)
        image = torch.from_numpy(np.pad(raw.astype(np.float32)/255.0,15,constant_values=1.0))[None,None]
        with torch.inference_mode():
            probability = model(image).sigmoid()[0,0,15:-15,15:-15].numpy()
        unet = np.where(probability > .5,0,255).astype(np.uint8)
        assert decode(detector,unet,row['payload'])['outcome']==previous[row['pair_id']]['full_best']['outcome']
        target = read_image(resolve_path(row['clean_image_path']))
        for j,(pixels,title) in enumerate([(raw,'Raw blurred'),(gray,f'RL {iterations} grayscale'),
                                         (binary,f'RL {iterations} + threshold'),(unet,'U-Net epoch 2'),(target,'Clean target')]):
            axes[i,j].imshow(pixels,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
            axes[i,j].set_xticks([])
            axes[i,j].set_yticks([])
            if i==0:
                axes[i,j].set_title(title,fontsize=10)
            if j<4:
                axes[i,j].set_xlabel(decode(detector,pixels,row['payload'])['outcome'],fontsize=9)
        axes[i,0].set_ylabel(f'Radius {radius} px')
    fig.suptitle(f'Validation identity {sample_id}: strongest checked RL configuration and epoch-2 U-Net',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(output/'best_rl_restoration_examples.png',dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
