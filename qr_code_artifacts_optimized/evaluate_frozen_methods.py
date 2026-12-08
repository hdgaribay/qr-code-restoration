#!/usr/bin/env python3
"""Evaluate frozen seven-method systems on independent synthetic test and V2 exploratory data."""
from __future__ import annotations
import json, math, os, random, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, zxingcpp
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.classical import basic,classical_original,qr_aware
from src.metrics import decode_all,image_quality,module_error_metrics
from src.unet import CompactUNet

torch.set_num_threads(min(6,os.cpu_count() or 1)); DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAIN=['RAW','BASIC','CLASSICAL_ORIGINAL','QR_AWARE_CLASSICAL','U-NET_SINGLE','U-NET_ALL','U-NET_QR_LOSS']
EXTRA=['QR_AWARE_NO_MODULE_ADAPT','QR_AWARE_NO_MODULE_ADAPT_MATCHED','QR_AWARE_NO_ANCHORS','QR_AWARE_NO_GUIDED_FILTER','U-NET_QR_STRUCTURE_ONLY','U-NET_QR_GRADIENT_ONLY']
ALL=MAIN+EXTRA; CONDITIONS=['clean','S','DS','SG','DSG']

def load_models():
    files={'U-NET_SINGLE':'unet_single.pt','U-NET_ALL':'unet_all.pt','U-NET_QR_LOSS':'unet_qr_loss.pt',
        'U-NET_QR_STRUCTURE_ONLY':'unet_qr_structure_only.pt','U-NET_QR_GRADIENT_ONLY':'unet_qr_gradient_only.pt'}
    models={}; cfgs={}
    for name,f in files.items():
        ck=torch.load(ROOT/'checkpoints'/f,map_location='cpu',weights_only=False);m=CompactUNet();m.load_state_dict(ck['state_dict']);m.to(DEVICE,memory_format=torch.channels_last).eval()
        models[name]=m;cfgs[name]=ck['config']
    return models,cfgs

def neural_restore(gray,model,threshold):
    h,w=gray.shape; ph=(8-h%8)%8; pw=(8-w%8)%8
    g=cv2.copyMakeBorder(gray,0,ph,0,pw,cv2.BORDER_CONSTANT,value=255) if ph or pw else gray
    x=torch.from_numpy(g.copy()).float()[None,None].to(DEVICE)/255.;x=x.contiguous(memory_format=torch.channels_last)
    with torch.no_grad():prob=model(x)[0,0].float().cpu().numpy()[:h,:w]
    return np.where(prob>=threshold,255,0).astype(np.uint8)

def restore(method,gray,configs,models,model_cfgs,inter=None):
    if method=='RAW':return gray.copy(),{}
    if method=='BASIC':return basic(gray,configs['basic']),{}
    if method=='CLASSICAL_ORIGINAL':return classical_original(gray,configs['original_classical'],inter),{}
    if method.startswith('QR_AWARE'):
        cfg={'guided_radius_multiplier':2.0,'guided_eps':1e-3,**configs['qr_aware']}
        if method=='QR_AWARE_NO_MODULE_ADAPT':
            fixed=configs['qr_aware_fixed_no_module_adaptation'];cfg.update(closing_multiplier=None,window_multiplier=None,
                closing_kernel_px=fixed['fixed_kernel_px'],sauvola_window_px=fixed['fixed_window_px'],k=fixed['k'])
        elif method=='QR_AWARE_NO_MODULE_ADAPT_MATCHED':
            fixed=configs['qr_aware_fixed_no_module_adaptation_matched'];cfg.update(closing_multiplier=None,window_multiplier=None,
                closing_kernel_px=fixed['fixed_kernel_px'],sauvola_window_px=fixed['fixed_window_px'],k=fixed['k'])
        elif method=='QR_AWARE_NO_ANCHORS':cfg['use_anchors']=False
        elif method=='QR_AWARE_NO_GUIDED_FILTER':cfg['use_guided_filter']=False
        out,diag=qr_aware(gray,cfg,inter,pitch_fallback=configs['default_pitch_fallback_px']);return out,diag
    model=models[method];c=model_cfgs[method];return neural_restore(gray,model,c['selected_threshold']),{'threshold':c['selected_threshold']}

def synthetic_records():
    df=pd.read_csv(ROOT/'datasets/synthetic/manifests/test_manifest.csv');clean={r.identity:r.path for r in df[df.condition=='clean'].itertuples()}
    rs=[]
    for r in df.to_dict('records'):
        rs.append({'identity':r['identity'],'condition':r['condition'],'path':ROOT/'datasets/synthetic'/r['path'],
            'reference':ROOT/'datasets/synthetic'/clean[r['identity']],'expected':r['payload'],'matrix_json':ROOT/'datasets/synthetic'/r['matrix_path'],
            'domain':'synthetic_test','tier':r['tier'],'version':int(r['version'])})
    return rs

def exploratory_records():
    root=ROOT/'datasets/realphoto_based_v2'; expected={}
    for p in sorted((root/'clean').glob('*.png')):
        g=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE);rs,txt,_=decode_all(g)
        if txt:expected[p.stem]=txt[0]
    if len(expected)!=20:raise RuntimeError('V2 clean references did not all decode')
    rows=[]
    for c in CONDITIONS:
        for p in sorted((root/c).glob('*.png')):
            rows.append({'identity':p.stem,'condition':c,'path':p,'reference':root/'clean'/p.name,'expected':expected[p.stem],
                'matrix_json':None,'domain':'v2_exploratory','tier':'unknown','version':'NA'})
    return rows

def write_intermediates(method,inter,domain,condition,identity):
    if not inter:return
    base=ROOT/'intermediate_images'/domain/condition/identity;base.mkdir(parents=True,exist_ok=True)
    for k,v in inter.items():cv2.imwrite(str(base/(k+'.png')),v)

def evaluate(records,configs,models,model_cfgs,save_examples=True):
    output=[]; intermediates_saved=0; counts={}
    selected_inter={('TEST-00001',c) for c in CONDITIONS}|{('ECE253-QR-0001',c) for c in CONDITIONS}
    for idx,rec in enumerate(records,1):
        gray=cv2.imread(str(rec['path']),cv2.IMREAD_GRAYSCALE); ref=cv2.imread(str(rec['reference']),cv2.IMREAD_GRAYSCALE)
        if gray is None or ref is None: raise IOError(rec['path'])
        expected=rec['expected']; matrix=json.loads(rec['matrix_json'].read_text()) if rec['matrix_json'] else None
        for method in ALL:
            inter={}; t0=time.perf_counter(); restored,diag=restore(method,gray,configs,models,model_cfgs,inter if method=='QR_AWARE_CLASSICAL' and (rec['identity'],rec['condition']) in selected_inter else None)
            restore_ms=(time.perf_counter()-t0)*1000
            t1=time.perf_counter(); decoded,strings,err=decode_all(restored); decode_ms=(time.perf_counter()-t1)*1000
            exact=int(expected in strings); false=int(bool(strings) and not exact); fail=int(not strings)
            save=ROOT/'restored_images'/rec['domain']/method/rec['condition']/(rec['identity']+'.png');save.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(save),restored)
            if inter:write_intermediates(method,inter,rec['domain'],rec['condition'],rec['identity']);intermediates_saved+=len(inter)
            psnr,ssim=image_quality(restored,ref)
            mer=module_error_metrics(restored,matrix) if matrix else None
            row={'domain':rec['domain'],'identity':rec['identity'],'condition':rec['condition'],'severity':rec['tier'],'qr_version':rec['version'],
                'method':method,'expected_payload':expected,'decoded_payloads':json.dumps(strings),'exact_decode':exact,'false_decode':false,'decode_failure':fail,
                'restoration_ms':restore_ms,'decoder_ms':decode_ms,'total_ms':restore_ms+decode_ms,'psnr_db':psnr,'ssim':ssim,
                'overall_mer':mer['mer']['mer'] if mer else 'NA_no_original_matrix','overall_mer_errors':mer['mer']['errors'] if mer else 'NA',
                'overall_mer_modules':mer['mer']['modules'] if mer else 'NA','finder_mer':mer['finder_mer']['mer'] if mer else 'NA',
                'timing_mer':mer['timing_mer']['mer'] if mer else 'NA','alignment_mer':mer['alignment_mer']['mer'] if mer else 'NA',
                'fixed_pattern_mer':mer['fixed_pattern_mer']['mer'] if mer else 'NA','fixed_pattern_errors':mer['fixed_pattern_mer']['errors'] if mer else 'NA',
                'fixed_pattern_modules':mer['fixed_pattern_mer']['modules'] if mer else 'NA','module_pitch_px':diag.get('estimated_pitch_px'),
                'pitch_confidence':diag.get('pitch_confidence'),'pitch_fallback':diag.get('pitch_fallback'),'finder_quad_detected':diag.get('finder_quad_detected'),
                'preprocessing_or_decode_error':err,'checkpoint_threshold':diag.get('threshold')}
            output.append(row)
        if idx%100==0:print(f"Evaluated {idx}/{len(records)} source images × {len(ALL)} methods",flush=True)
    return output,intermediates_saved

def bootstrap_summary(rows,B=5000,seed=20261125):
    rng=np.random.default_rng(seed);outs=[]; paired=[]
    for domain in sorted(set(r['domain'] for r in rows)):
        dom=[r for r in rows if r['domain']==domain and r['method'] in MAIN]
        conditions=CONDITIONS
        for cond in conditions+['impaired']:
            cr=[r for r in dom if (r['condition']==cond if cond!='impaired' else r['condition']!='clean')]
            ids=sorted({r['identity'] for r in cr}); by={i:[r for r in cr if r['identity']==i] for i in ids}
            for method in MAIN:
                vals=np.array([float(r['exact_decode']) for r in cr if r['method']==method]); method_rows=[r for r in cr if r['method']==method]
                if not len(vals):continue
                means=[]
                for _ in range(B):
                    draw=rng.choice(ids,len(ids),replace=True);means.append(np.mean([float(r['exact_decode']) for i in draw for r in by[i] if r['method']==method]))
                outs.append({'domain':domain,'condition':cond,'method':method,'successes':int(vals.sum()),'n':len(vals),'decode_rate':float(vals.mean()),
                    'bootstrap_95ci_low':float(np.percentile(means,2.5)),'bootstrap_95ci_high':float(np.percentile(means,97.5)),'bootstrap_unit':'identity'})
            if cond=='impaired':compare=MAIN[1:]
            else:compare=MAIN[1:]
            for method in compare:
                diffs=[]
                for i in ids:
                    group=by[i]; a=[float(r['exact_decode']) for r in group if r['method']==method];b=[float(r['exact_decode']) for r in group if r['method']=='RAW']
                    if a and b:diffs.append(float(np.mean(a)-np.mean(b)))
                if not diffs:continue
                obs=float(np.mean(diffs));boot=[]
                ar=np.asarray(diffs)
                for _ in range(B):boot.append(float(np.mean(rng.choice(ar,len(ar),replace=True))))
                paired.append({'domain':domain,'condition':cond,'method':method,'reference':'RAW','paired_rate_difference':obs,
                    'paired_difference_95ci_low':float(np.percentile(boot,2.5)),'paired_difference_95ci_high':float(np.percentile(boot,97.5)),
                    'bootstrap_unit':'identity'})
    return outs,paired

def summarize(rows):
    df=pd.DataFrame(rows); sums=[]
    for (domain,cond,method),g in df.groupby(['domain','condition','method'],sort=True):
        raw=g[g.method=='RAW'] if method=='RAW' else df[(df.domain==domain)&(df.condition==cond)&(df.method=='RAW')].set_index('identity')
        if method=='RAW':raw_fail=sum(not int(x) for x in g.exact_decode); raw_success=int(g.exact_decode.astype(int).sum());recover=regress=0
        else:
            paired=g.set_index('identity').join(raw[['exact_decode']].rename(columns={'exact_decode':'raw_exact'}),how='left')
            rf=paired.raw_exact.astype(int)==0;rs=paired.raw_exact.astype(int)==1
            recover=int(((paired.exact_decode.astype(int)==1)&rf).sum()); regress=int(((paired.exact_decode.astype(int)==0)&rs).sum());raw_fail=int(rf.sum());raw_success=int(rs.sum())
        sums.append({'domain':domain,'condition':cond,'method':method,'exact_decodes':int(g.exact_decode.astype(int).sum()),'n':len(g),
            'decode_rate':float(g.exact_decode.astype(int).mean()),'false_decodes':int(g.false_decode.astype(int).sum()),'false_decode_rate':float(g.false_decode.astype(int).mean()),
            'raw_failures_n':raw_fail,'recoveries':recover,'conditional_recovery_rate':recover/raw_fail if raw_fail else None,
            'raw_successes_n':raw_success,'regressions':regress,'conditional_regression_rate':regress/raw_success if raw_success else None,
            'mean_restoration_ms':float(g.restoration_ms.mean()),'mean_decoder_ms':float(g.decoder_ms.mean()),'mean_total_ms':float(g.total_ms.mean()),
            'mean_psnr_db':float(g.psnr_db.mean()),'mean_ssim':float(g.ssim.mean()),
            'mean_MER':float(pd.to_numeric(g.overall_mer,errors='coerce').mean()) if pd.to_numeric(g.overall_mer,errors='coerce').notna().any() else 'NA_no_original_matrix',
            'mean_finder_MER':float(pd.to_numeric(g.finder_mer,errors='coerce').mean()) if pd.to_numeric(g.finder_mer,errors='coerce').notna().any() else 'NA_no_original_matrix',
            'mean_timing_MER':float(pd.to_numeric(g.timing_mer,errors='coerce').mean()) if pd.to_numeric(g.timing_mer,errors='coerce').notna().any() else 'NA_no_original_matrix',
            'mean_alignment_MER':float(pd.to_numeric(g.alignment_mer,errors='coerce').mean()) if pd.to_numeric(g.alignment_mer,errors='coerce').notna().any() else 'NA_no_original_matrix',
            'mean_fixed_pattern_MER':float(pd.to_numeric(g.fixed_pattern_mer,errors='coerce').mean()) if pd.to_numeric(g.fixed_pattern_mer,errors='coerce').notna().any() else 'NA_no_original_matrix'})
    return sums

def make_figures(summaries,rows):
    import matplotlib.pyplot as plt
    df=pd.DataFrame([r for r in summaries if r['method'] in MAIN and r['domain']=='synthetic_test'])
    fig,ax=plt.subplots(figsize=(10,5.5)); x=np.arange(5);width=.115
    for i,m in enumerate(MAIN):
        d=df[df.method==m].set_index('condition').reindex(CONDITIONS);ax.bar(x+(i-3)*width,d.decode_rate,width,label=m)
    ax.set_xticks(x,['Clean','S','DS','SG','DSG']);ax.set_ylim(0,1.05);ax.set_ylabel('Exact decode rate');ax.set_title('Frozen methods on independent synthetic test identities');ax.grid(axis='y',alpha=.25);ax.legend(ncol=3,fontsize=8);fig.tight_layout()
    (ROOT/'figures').mkdir(exist_ok=True);fig.savefig(ROOT/'figures/final_test_decode_rates.png',dpi=180);plt.close(fig)
    # All primary methods × all conditions visual example sheets, selected by a deterministic outcome rule.
    per=pd.DataFrame(rows); g=per[(per.domain=='synthetic_test')&(per.method.isin(MAIN))]
    pairs=g.pivot_table(index=['identity','condition'],columns='method',values='exact_decode',aggfunc='first').reset_index()
    examples={}
    for category,pred in [('recovery',lambda x:(x.RAW==0 and x.drop(['RAW','identity','condition']).max()==1)),
        ('regression',lambda x:(x.RAW==1 and x.drop(['RAW','identity','condition']).min()==0)),
        ('unchanged',lambda x:(x.RAW==1 and x.drop(['RAW','identity','condition']).min()==1)),
        ('failed',lambda x:(x.RAW==0 and x.drop(['RAW','identity','condition']).max()==0))]:
        found=next((r for _,r in pairs.sort_values(['condition','identity']).iterrows() if pred(r)),None)
        if found is not None:examples[category]={'identity':found.identity,'condition':found.condition}
    # If no case defeats every method, preserve a transparent per-method failure example.
    # This avoids claiming a universal failure while still showing a real failed output.
    if 'failed' not in examples:
        found=next((r for _,r in pairs.sort_values(['condition','identity']).iterrows()
                    if r.RAW==0 and r['U-NET_SINGLE']==0),None)
        if found is not None:examples['failed']={'identity':found.identity,'condition':found.condition,'failure_scope':'RAW and U-NET_SINGLE fail; other methods may recover'}
    for category,info in examples.items():
        ident,cond=info['identity'],info['condition']; base=ROOT/'datasets/synthetic/test'; target=cv2.imread(str(base/'clean'/f'{ident}.png'),0)
        panels=[('Clean',target)]
        for method in MAIN:
            p=ROOT/'restored_images'/'synthetic_test'/method/cond/(ident+'.png');panels.append((method,cv2.imread(str(p),0)))
        canv=Image.new('RGB',(190*len(panels),290),'white');draw=ImageDraw.Draw(canv)
        for i,(label,img) in enumerate(panels):
            im=Image.fromarray(img).convert('RGB').resize((180,180));canv.paste(im,(190*i+5,35));draw.text((190*i+5,8),label,fill='black')
        (ROOT/'figures').mkdir(exist_ok=True);canv.save(ROOT/'figures'/f'case_{category}_{cond}_{ident}.png')
    (ROOT/'results'/'qualitative_case_selection.json').write_text(json.dumps(examples,indent=2),encoding='utf8')

def main():
    configs=json.loads((ROOT/'configs'/'selected_classical_parameters.json').read_text());models,model_cfgs=load_models()
    records=synthetic_records()+exploratory_records();rows,inter_count=evaluate(records,configs,models,model_cfgs)
    pd.DataFrame(rows).to_csv(ROOT/'results'/'per_image_metrics.csv',index=False)
    summaries=summarize(rows);pd.DataFrame(summaries).to_csv(ROOT/'results'/'per_condition_metrics.csv',index=False)
    main_rows=[r for r in rows if r['method'] in MAIN];ci,paired=bootstrap_summary(main_rows)
    pd.DataFrame(ci).to_csv(ROOT/'results'/'bootstrap_intervals.csv',index=False);pd.DataFrame(paired).to_csv(ROOT/'results'/'paired_method_differences.csv',index=False)
    abls=[r for r in summaries if r['method'] in EXTRA];pd.DataFrame(abls).to_csv(ROOT/'results'/'ablation_results.csv',index=False)
    make_figures(summaries,rows)
    result={'source_images':len(records),'method_count':len(ALL),'main_method_count':len(MAIN),'per_image_rows':len(rows),'intermediate_images_saved':inter_count,
        'test_domain':'200 identities, 1,000 images; exact QR matrices and registered geometry','exploratory_domain':'20 existing V2 identities, 100 images; MER unavailable',
        'device':str(DEVICE),'decoder':'ZXing-C++ QR only','identity_bootstrap_replicates':5000,'figures_written':True}
    (ROOT/'logs'/'final_evaluation_summary.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
