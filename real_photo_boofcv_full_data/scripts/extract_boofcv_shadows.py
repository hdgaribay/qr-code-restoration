#!/usr/bin/env python3
"""Extract official BoofCV QR benchmark shadow images and polygon annotations."""
import csv, hashlib, json, zipfile
from pathlib import Path
import cv2
ROOT=Path(__file__).resolve().parents[1]; archive=ROOT/'datasets/external/qrcodes_v2.zip'; out=ROOT/'datasets/external/boofcv_shadows'
def sha(b):return hashlib.sha256(b).hexdigest()
def parse(txt):
    points=[]; started=False; flat=[]
    for line in txt.splitlines():
        t=line.strip()
        if not t or t.startswith('#'):continue
        if t=='SETS':started=True; continue
        if not started: flat.extend([float(x) for x in t.split()]); continue
        vals=[float(x) for x in t.split()]
        if len(vals)==8: points.append([[vals[i],vals[i+1]] for i in range(0,8,2)])
    if not started and len(flat)>=8:
        if len(flat)%8: raise ValueError('Malformed corner annotation')
        for i in range(0,len(flat),8):points.append([[flat[j],flat[j+1]] for j in range(i,i+8,2)])
    return points
rows=[]; ziphash=hashlib.sha256(archive.read_bytes()).hexdigest()
with zipfile.ZipFile(archive) as z:
    names=set(z.namelist())
    imgs=sorted(n for n in names if n.startswith('qrcodes/detection/shadows/') and n.lower().endswith('.jpg'))
    for name in imgs:
        stem=Path(name).stem; ann='qrcodes/detection/shadows/'+stem+'.txt'
        if ann not in names:raise RuntimeError('Missing official annotation: '+ann)
        image_bytes=z.read(name); ann_text=z.read(ann).decode('utf8'); corners=parse(ann_text)
        path=out/'images'/(stem+'.jpg'); path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(image_bytes)
        ap=out/'annotations'/(stem+'.txt'); ap.parent.mkdir(parents=True,exist_ok=True); ap.write_text(ann_text,encoding='utf8')
        im=cv2.imread(str(path));
        if im is None:raise RuntimeError('Unreadable image '+name)
        rows.append({'image':str(path.relative_to(ROOT)),'annotation':str(ap.relative_to(ROOT)),'filename':stem+'.jpg','width':im.shape[1],'height':im.shape[0],
            'sha256_image':sha(image_bytes),'sha256_annotation':sha(ann_text.encode()),'annotated_qr_count':len(corners),
            'payload_labels_present':False,'annotation_type':'four image-coordinate corners per QR code'})
with (out/'manifest.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary={'source':'BoofCV official QR Images V2','official_page':'https://boofcv.org/index.php?title=Performance:QrCode','source_archive':'qrcodes_v2.zip','source_archive_sha256':ziphash,
 'shadow_images':len(rows),'annotation_files':len(rows),'annotated_qr_total':sum(r['annotated_qr_count'] for r in rows),'payload_labels_available':False,
 'corners_available':all(r['annotated_qr_count']>0 for r in rows),'integrity_verified':True,
 'limitations':'Official sidecar annotations provide QR quadrilaterals but not expected payload strings or clean references; external exact-payload error and pixel MER/PSNR/SSIM cannot be verified.'}
(out/'audit.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(json.dumps(summary,indent=2))
