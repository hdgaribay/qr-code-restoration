#!/usr/bin/env python3
"""Frozen-method external evaluation using official QR-corner annotations.

The BoofCV sidecars contain quadrilateral locations but no payload labels. We
therefore report spatially matched decoder outputs, not exact-payload accuracy.
"""
from __future__ import annotations
import json,sys,time
from pathlib import Path
import cv2,numpy as np,pandas as pd,zxingcpp,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.evaluate_frozen_methods import MAIN,load_models,restore

def parse_annotation(path):
    lines=path.read_text().splitlines();sets=[];flat=[];started=False
    for line in lines:
        t=line.strip()
        if not t or t.startswith('#'):continue
        if t=='SETS':started=True;continue
        vals=[float(x) for x in t.split()]
        if started and len(vals)==8:sets.append(np.array([[vals[i],vals[i+1]] for i in range(0,8,2)],np.float32))
        elif not started:flat.extend(vals)
    if not started:
        if len(flat)%8:raise ValueError('Malformed '+str(path))
        sets=[np.array([[flat[i],flat[i+1]] for i in range(j,j+8,2)],np.float32) for j in range(0,len(flat),8)]
    return sets

def center_of(position):
    try:
        ps=[position.top_left,position.top_right,position.bottom_right,position.bottom_left]
        return np.mean([[float(p.x),float(p.y)] for p in ps],axis=0)
    except Exception:return None

def match_decodes(results,polygons):
    matched=set(); rows=[]; extras=0
    for r in results:
        center=center_of(r.position); candidates=[]
        if center is not None:
            for i,p in enumerate(polygons):
                inside=cv2.pointPolygonTest(p,tuple(float(x) for x in center),False)>=0
                if inside:candidates.append(i)
        if candidates:
            i=candidates[0]; matched.add(i); rows.append({'decoded_text':r.text,'matched_annotation_index':i,'center':center.tolist()})
        else:
            extras+=1; rows.append({'decoded_text':r.text,'matched_annotation_index':None,'center':center.tolist() if center is not None else None})
    return matched,extras,rows

def main():
    torch.set_num_threads(min(6,torch.get_num_threads())); configs=json.loads((ROOT/'configs'/'selected_classical_parameters.json').read_text());models,mcfg=load_models()
    manifest=pd.read_csv(ROOT/'datasets/external/boofcv_shadows/manifest.csv'); records=[]
    for item in manifest.to_dict('records'):
        p=ROOT/item['image']; ann=ROOT/item['annotation']; gray=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE); polys=parse_annotation(ann)
        if gray is None:raise IOError(p)
        h,w=gray.shape
        for method in MAIN:
            t=time.perf_counter();restored,diag=restore(method,gray,configs,models,mcfg);restore_ms=(time.perf_counter()-t)*1000
            t=time.perf_counter();decoded=zxingcpp.read_barcodes(restored,formats=zxingcpp.BarcodeFormat.QRCode);decoder_ms=(time.perf_counter()-t)*1000
            matched,extras,detail=match_decodes(decoded,polys)
            dest=ROOT/'restored_images'/'boofcv_shadows'/method/item['filename'];dest.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(dest),restored)
            records.append({'dataset':'BoofCV QR Images V2 — shadows','filename':item['filename'],'method':method,'width':w,'height':h,
                'annotated_qr_count':len(polys),'decoder_outputs':len(decoded),'spatially_matched_decodes':len(matched),
                'unmatched_annotated_qr':len(polys)-len(matched),'unmatched_decoder_outputs':extras,
                'annotation_recall':len(matched)/len(polys) if polys else None,'payload_labels_available':False,
                'exact_payload_accuracy':'NA_no_expected_payload','MER':'NA_no_original_matrix_or_registration','PSNR':'NA_no_clean_reference','SSIM':'NA_no_clean_reference',
                'restoration_ms':restore_ms,'decoder_ms':decoder_ms,'total_ms':restore_ms+decoder_ms,'decoded_texts':json.dumps([r.text for r in decoded]),
                'spatial_match_details':json.dumps(detail),'module_pitch_px':diag.get('estimated_pitch_px')})
        print(f"BoofCV shadows: {item['filename']} ({len(polys)} annotations) done",flush=True)
    pd.DataFrame(records).to_csv(ROOT/'results'/'boofcv_shadow_per_image.csv',index=False)
    df=pd.DataFrame(records);summary=[]
    for method,g in df.groupby('method'):
        total=int(g.annotated_qr_count.sum()); matched=int(g.spatially_matched_decodes.sum())
        summary.append({'method':method,'images':len(g),'annotated_qr':total,'spatially_matched_decodes':matched,
            'annotation_matched_recall':matched/total if total else None,'unmatched_annotations':int(g.unmatched_annotated_qr.sum()),
            'unmatched_decoder_outputs':int(g.unmatched_decoder_outputs.sum()),'mean_restore_ms_per_image':float(g.restoration_ms.mean()),
            'mean_total_ms_per_image':float(g.total_ms.mean()),'exact_payload_accuracy':'NA_no_payload_labels'})
    pd.DataFrame(summary).to_csv(ROOT/'results'/'boofcv_shadow_summary.csv',index=False)
    audit=json.loads((ROOT/'datasets/external/boofcv_shadows/audit.json').read_text());audit['frozen_evaluation_methods']=MAIN;audit['spatial_matching_summary']=summary
    audit['claim_limit']='Spatial annotation recall only. Exact decoded payload correctness cannot be computed from this dataset because sidecars contain polygons, not expected text.'
    (ROOT/'logs'/'boofcv_external_evaluation.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
