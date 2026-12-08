#!/usr/bin/env python3
"""Generate figures and an evidence-linked Markdown report from executed CSVs."""
import json, statistics
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
summary=pd.read_csv(R/'condition_summary.csv')
pairs=pd.read_csv(R/'recovery_regression.csv')
pred=pd.read_csv(R/'predictions.csv')
manifest=pd.read_csv(R/'dataset_manifest.csv')
meta=json.loads((R/'study_metadata.json').read_text())
conds=['Clean','S','DS','SG','DSG']

# Anonymized identity audit from Raw full-frame decoding only; no strings are
# written to disk, and these signatures are not independent ground truth.
raw_full=pred[pred.method=='Raw_fullframe']
identity=[]
for (gid,label),g in raw_full.groupby(['group_id','printed_sheet_label'],sort=True):
 sigvals=g.decoded_payload_sha256_prefix.fillna('').astype(str)
 sigs=sorted(set(sigvals[sigvals!='']))
 identity.append({'group_id':gid,'printed_sheet_label':label,'raw_fullframe_decoded_images':int(g.readable.sum()),
                  'observed_payload_hash_prefixes':'|'.join(sigs),'identity_audit_status':('no raw decode' if not sigs else 'one observed signature' if len(sigs)==1 else 'multiple signatures')})
identity=pd.DataFrame(identity)
identity.to_csv(R/'qr_identity_audit.csv',index=False)

# Image-level paired changes for traceability to the source capture.
changes=[]
for meth in sorted(set(pred.method)-{'Raw','Raw_fullframe'}):
 for base in ['Raw','Raw_fullframe']:
  a=pred[pred.method==base].set_index(['group_id','filename'])
  b=pred[pred.method==meth].set_index(['group_id','filename'])
  for k in a.index.intersection(b.index):
   av=bool(a.loc[k,'readable']); bv=bool(b.loc[k,'readable'])
   outcome='recovery' if not av and bv else 'regression' if av and not bv else 'both readable' if av else 'both unreadable'
   changes.append({'group_id':k[0],'filename':k[1],'condition':a.loc[k,'condition'],'baseline':base,'method':meth,
                   'baseline_readable':av,'method_readable':bv,'outcome':outcome})
pd.DataFrame(changes).to_csv(R/'paired_image_changes.csv',index=False)

core=['Raw_fullframe','Raw','CLAHE','Retinex','Shadow_basic','Proposed','Ablation_no_structure_protection']
labels={'Raw_fullframe':'Raw full frame','Raw':'Raw fixed ROI','CLAHE':'CLAHE','Retinex':'Retinex','Shadow_basic':'Shadow correction','Proposed':'Proposed (edge protected)','Ablation_no_structure_protection':'Soft-mask ablation (no edge protection)'}
fig,axs=plt.subplots(1,2,figsize=(14,5.6),constrained_layout=True)
x=np.arange(len(conds)); width=.11
colors=['#252525','#777777','#2b8cbe','#e34a33','#31a354','#756bb1','#fd8d3c']
for i,m in enumerate(core):
 s=summary[summary.method==m].set_index('condition').reindex(conds)
 axs[0].bar(x+(i-(len(core)-1)/2)*width,s.readable/14*100,width,label=labels[m],color=colors[i])
axs[0].set_xticks(x,conds); axs[0].set_ylabel('Readable (% of 14)'); axs[0].set_ylim(0,100); axs[0].set_title('Readability by condition'); axs[0].legend(fontsize=8,ncol=2)
roi=pairs[pairs.baseline=='Raw'].groupby('method')[['recoveries','regressions','net']].sum()
sel=[m for m in core[2:]]
xx=np.arange(len(sel)); axs[1].bar(xx-.18,[roi.loc[m,'recoveries'] for m in sel],.36,label='Recoveries',color='#31a354')
axs[1].bar(xx+.18,[-roi.loc[m,'regressions'] for m in sel],.36,label='Regressions (below zero)',color='#de2d26')
axs[1].axhline(0,color='black',linewidth=.8); axs[1].set_xticks(xx,[labels[m] for m in sel],rotation=20,ha='right'); axs[1].set_ylabel('Images'); axs[1].set_title('Paired change vs raw fixed ROI'); axs[1].legend()
fig.savefig(R/'condition_readability_and_pairs.png',dpi=180)
plt.close(fig)

def tab(frame, columns=None):
 if columns: frame=frame[columns]
 cols=list(frame.columns)
 def clean(v):
  if pd.isna(v): return ""
  return str(v).replace("|","\\|")
 head='| '+' | '.join(cols)+' |'
 sep='| '+' | '.join(['---']*len(cols))+' |'
 rows=['| '+' | '.join(clean(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)]
 return '\n'.join([head,sep,*rows])
def aggregate_table():
 out=[]
 for m in core:
  z=summary[summary.method==m].set_index('condition').reindex(conds)
  n=int(z.readable.sum()); images=pred[pred.method==m]
  lat=float(np.median(images.latency_ms))
  proc=float(np.median(images.restoration_latency_ms))
  out.append({'Method':labels[m],'Clean':int(z.loc['Clean','readable']),'S':int(z.loc['S','readable']),'DS':int(z.loc['DS','readable']),'SG':int(z.loc['SG','readable']),'DSG':int(z.loc['DSG','readable']),'Total / 70':n,'Decode median ms':round(lat,2),'Restore median ms':round(proc,2)})
 return pd.DataFrame(out)

aggregate=aggregate_table()
paired_roi=pairs[pairs.baseline=='Raw'].groupby('method')[['recoveries','regressions','net']].sum().reset_index()
paired_ff=pairs[pairs.baseline=='Raw_fullframe'].groupby('method')[['recoveries','regressions','net']].sum().reset_index()
ablation_methods=['Proposed','Ablation_hard_mask','Ablation_uncapped','Ablation_no_structure_protection','Ablation_no_mask']
ablation_rows=[]
for m in ablation_methods:
 z=summary[summary.method==m].set_index('condition').reindex(conds)
 pr=paired_roi[paired_roi.method==m].iloc[0]; pf=paired_ff[paired_ff.method==m].iloc[0]
 ablation_rows.append({'variant':labels.get(m,m),**{c:int(z.loc[c,'readable']) for c in conds},'total':int(z.readable.sum()),
  'ROI recoveries':int(pr.recoveries),'ROI regressions':int(pr.regressions),'ROI net':int(pr.net),
  'full-frame recoveries':int(pf.recoveries),'full-frame regressions':int(pf.regressions),'full-frame net':int(pf.net)})
ablation_table=pd.DataFrame(ablation_rows)
loc=pred[pred.method=='Raw_fullframe'].groupby('condition').agg(localized=('localized','sum'),n=('localized','size'),fullframe_readable=('readable','sum')).reindex(conds).reset_index()
clean_local=int(loc.loc[loc.condition=='Clean','localized'].iloc[0]); clean_read=int(loc.loc[loc.condition=='Clean','fullframe_readable'].iloc[0])
clean_unread=14-clean_read; clean_locfail=14-clean_local; clean_loc_decodefail=clean_local-clean_read
uniq=meta.get('unique_clean_decoded_payload_hashes_unverified',None)
total_raw=int(aggregate.loc[aggregate.Method=='Raw full frame','Total / 70'].iloc[0])
report=f'''# Artifact B — Shadow Restoration Study on 70 Real QR Photographs

## Abstract

This executed study evaluates four classical preprocessing approaches and a bounded, shadow-aware correction on 70 supplied photographs arranged in 14 capture groups. The conditions are Clean, cast Shadow (S), Defocus + Shadow (DS), Shadow + Specular Glare (SG), and Defocus + Shadow + Specular Glare (DSG), with 14 images per condition. ZXing-C++ was the decoder. No independent payload ground truth was supplied, so results are reported as QR readability, not exact decoding accuracy. On the fixed, original-localized ROI protocol, raw images yielded 39/70 readable codes. The edge-protected proposed correction yielded 41/70, with 3 recoveries and 1 regression. One ablation that removed edge protection yielded a larger exploratory net gain (see below), but the dataset is small and inspected; this is not independent confirmation.

## Dataset audit

- **Images:** {len(manifest)} readable JPEG files, matching the expected 70; **groups:** 14; **conditions:** 5 × 14.
- **Grouping:** Groups are keyed to printed sheet captions, with the provided condition order assigned within each capture sequence. Italian Studies has two distinct capture groups and is kept as two groups even when the payload appears identical. Filenames are not a continuous index: {len(meta.get('numeric_filename_gaps_in_0490_0569',[]))} numeric names are absent in the 0490–0569 span. None of the 70 expected assigned files is missing.
- **Duplicates/corruption:** Exact byte hashes are checked in `dataset_manifest.csv`; duplicate hashes are summarized in `study_metadata.json`. Every manifest image decoded as an image; source JPEG bytes were preserved.
- **Image quality:** `dataset_manifest.csv` includes dimensions, grayscale mean and standard deviation, Laplacian variance, and near-black/near-white pixel fractions. These are descriptive signals, not subjective quality labels.
- **QR identity / ground truth:** No independently supplied payload list or answer key was present. Payloads from Clean images are only used to report a count of distinct unverified Clean-read hashes ({uniq if uniq is not None else 'not available'}); they are not treated as ground truth and payload text is never stored. Therefore **Exact Decode Rate is not reported**.
- **Identity audit:** Raw full-frame reads show 11 distinct hash signatures among 12 groups with at least one successful Raw decode; the two Italian Studies capture groups share one observed signature. Two groups have no Raw full-frame decode, so their identity is not confirmed by this protocol. The group-by-group anonymized audit is `qr_identity_audit.csv`. This shows repeated identities without providing an independent ground-truth mapping.

## Experimental protocol

OpenCV attempts QR quadrilateral localization on the original image before any restoration. The same expanded rectangular ROI (8% margin) is used for Raw, CLAHE, Retinex, shadow correction, proposed method, and ablations. If OpenCV fails to locate a QR code, the whole original image is used as the ROI; this fallback is flagged per image. ZXing-C++ decodes each transformed ROI. A second baseline decodes the original whole image (`Raw_fullframe`). Thus localization rates and decoding readability are reported separately. The full-frame baseline is an actual no-restoration control.

Methods and fixed parameters:

1. **Raw:** original pixels in the fixed ROI.
2. **CLAHE:** Y luminance CLAHE, clip limit 2.0, 8×8 tiles.
3. **Retinex:** three Gaussian scales (15, 80, 250 px), followed by 1st–99th percentile mapping.
4. **Shadow_basic:** broad Gaussian illumination field (σ = 12% of max ROI dimension), multiplicative correction, hard dark-field mask, gain cap 1.8.
5. **Proposed:** broad illumination field; soft shadow weight; multiplicative correction capped at 1.55; correction attenuated around strong local edges to protect module structures.
6. **Ablations:** hard mask; gain cap raised to 2.4; no edge protection; and no mask.

No QR payload or paired Clean image is used during degraded-image inference. Parameters are fixed for the recorded final pass. However, the dataset was inspected and preliminary passes informed method selection, so this is a post-tuning study, not an untouched test. Ablation results and differences among conditions are exploratory.

## Readability results

Counts in each condition are out of 14. `Raw full frame` gives the original image baseline; `Raw fixed ROI` isolates the restoration ROI pipeline.

{tab(aggregate)}

![Condition-wise readability and paired recoveries/regressions](results/condition_readability_and_pairs.png)

### Paired recovery and regression analysis

Against the fixed-ROI Raw baseline:

{tab(paired_roi[paired_roi.method.isin(core[2:])].assign(method=lambda d:d.method.map(labels)), ['method','recoveries','regressions','net'])}

Against the original full-frame no-restoration baseline:

{tab(paired_ff[paired_ff.method.isin(core[2:])].assign(method=lambda d:d.method.map(labels)), ['method','recoveries','regressions','net'])}

### Ablation study

The variants below isolate the mask boundary, gain cap, and module-edge attenuation. Counts are readable images out of 14 per condition; paired outcomes compare each variant with the two raw baselines.

{tab(ablation_table)}

The proposed edge-protected correction changes readability by a net **+2/70** against fixed-ROI Raw (3 recoveries, 1 regression). The raw full-frame baseline has 43/70 readable codes, compared with 41/70 for the proposed method; paired against full-frame Raw, the proposed method has 5 recoveries and 7 regressions (net −2). The strongest post-hoc ablation, soft mask without edge protection, shows {int(paired_roi.loc[paired_roi.method=='Ablation_no_structure_protection','recoveries'].iloc[0])} recoveries and {int(paired_roi.loc[paired_roi.method=='Ablation_no_structure_protection','regressions'].iloc[0])} regressions against fixed-ROI Raw. Against full-frame Raw it has {int(paired_ff.loc[paired_ff.method=='Ablation_no_structure_protection','recoveries'].iloc[0])} recoveries and {int(paired_ff.loc[paired_ff.method=='Ablation_no_structure_protection','regressions'].iloc[0])} regressions (net +1). This small post-hoc candidate is not a confirmed winner.

## Localization and Clean-image failures

Original-image localization and full-frame readability by condition:

{tab(loc, ['condition','localized','n','fullframe_readable'])}

For Clean, full-frame Raw is readable on {clean_read}/14 images. Of the {clean_unread} Clean failures, {clean_locfail} also fail QR localization, while {clean_loc_decodefail} localize but do not decode. Likely image-specific causes are capture geometry, defocus, QR size relative to the full frame, and reflections from the transparent sleeve; these are candidate causes, not individually proven causal labels. This shows why decoder failure cannot be attributed to restoration alone. A fixed original-based locator makes restoration and localization outcomes separately inspectable.

## Ablation interpretation

- The edge-protection term was introduced to reduce modification of module-scale transitions. Its removal performs better in this inspected sample; this suggests the current edge estimate may over-protect dark modules and prevent useful illumination normalization. It does not establish that edge protection is generally harmful.
- Hard versus soft shadow mask results show whether feathering helps under gradual boundaries; inspect the paired table and `predictions.csv` for individual captures.
- Raising the gain cap increases correction strength and may expose highlight/noise amplification; compare recoveries and regressions before drawing conclusions.
- Removing the mask tests global illumination normalization. Gains on this dataset would weaken the claim that the shadow mask itself is necessary.

## Quality metrics and limitations

PSNR/SSIM are omitted. Each Clean reference is a separate handheld photograph, and no validated homography, blur match, or radiometric normalization was established. Direct pixel metrics could score camera motion, specular reflection, and exposure differences instead of restoration quality. The Clean image remains available as a paired capture reference in the manifest, but is not used as a pixel-level metric target.

`Readable` means ZXing-C++ returned a QR payload. With no independent payload key, a successful decode is not proof of correct payload identity. Capture groups share printed QR subjects and are not independent samples; the 70 images should not be treated as 70 independent population observations. Decoder timing is measured for the decode call; restoration timing is the preprocessing function time, both in milliseconds. Times are machine- and load-dependent and exclude localization and I/O.

## Conclusion

Classical processing has mixed results. Retinex reduces readability on this dataset. CLAHE and bounded shadow correction provide small net changes, but each has condition-specific gains and losses. The specified edge-protected method gains 2 readings over the fixed-ROI raw baseline but loses 2 relative to decoding the original full frame. The no-edge-protection ablation is +1 paired reading over full-frame Raw, but this is a small post-inspection observation with no independent exact-decode validation. The defensible conclusion is that the evaluated approaches can alter readability, but this dataset does not establish a robust general improvement in exact QR decoding accuracy. Further claims should be limited to these 70 images and this fixed left-half shadow setup.

## Deliverables and reproducibility

Use `python project.py` to recreate manifests, predictions, condition summaries, recovery/regression tables, and image panels. Use `python build_report.py` to regenerate the report, figure, identity audit, and image-level paired comparison. Original images are under `raw/` and are never modified. `study_metadata.json` records the protocol and ground-truth status.
'''
(ROOT/'report.md').write_text(report)
print('Wrote report.md and readability figure')
