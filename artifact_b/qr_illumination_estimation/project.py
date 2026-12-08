#!/usr/bin/env python3
"""Reproducible QR readability study for the 70-image cast-shadow dataset."""
from __future__ import annotations
import argparse, csv, hashlib, json, re, statistics, time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
import zxingcpp

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "Exe253 partb "
OUT = ROOT / "results"
CONDITIONS = ["Clean", "S", "DS", "SG", "DSG"]
GROUPS = [
 ("G01", "Anthropology", [490,491,492,493,494]),
 ("G02", "Cognitive Science", [495,496,497,498,499]),
 ("G03", "Economics", [500,501,502,503,504]),
 ("G04", "Global Health Program", [505,506,507,508,509]),
 ("G05", "Literature", [510,511,512,513,514]),
 ("G06", "NanoEngineering", [515,516,517,518,519]),
 ("G07", "Psychology", [520,521,522,523,524]),
 ("G08", "Visual Arts", [529,530,533,534,535]),
 ("G09", "School of Global Policy and Strategy", [537,538,539,540,541]),
 ("G10", "School of Physical Sciences", [542,543,544,545,546]),
 ("G11", "Asian American and Pacific Islander Studies", [547,548,549,550,551]),
 ("G12", "Cinematic Arts and Film Studies", [552,553,556,557,558]),
 ("G13", "Italian Studies (capture 1)", [559,561,562,563,564]),
 ("G14", "Italian Studies (capture 2)", [565,566,567,568,569]),
]

def fname(n): return f"IMG_{n:04d}.jpg"
def sha256(path):
 h=hashlib.sha256()
 with open(path,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""): h.update(b)
 return h.hexdigest()
def gray(bgr): return cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)

def locate(img):
 """Return QR quadrilateral from raw image using OpenCV; decoded ZXing geometry is fallback."""
 det=cv2.QRCodeDetector()
 try:
  ok, pts=det.detect(img)
  if ok and pts is not None:
   p=np.asarray(pts,dtype=np.float32).reshape(-1,2)
   if len(p)==4: return p,"opencv_detect"
 except Exception: pass
 try:
  rs=zxingcpp.read_barcodes(img,formats=zxingcpp.BarcodeFormat.QRCode)
  if rs:
   q=rs[0].position
   p=np.array([[q.top_left.x,q.top_left.y],[q.top_right.x,q.top_right.y],[q.bottom_right.x,q.bottom_right.y],[q.bottom_left.x,q.bottom_left.y]],np.float32)
   return p,"zxing_decode_geometry"
 except Exception: pass
 return None,"localization_failure"

def crop_from_quad(img,quad,margin=.08):
 h,w=img.shape[:2]
 x0,y0=np.min(quad,axis=0); x1,y1=np.max(quad,axis=0)
 dx=max(3,(x1-x0)*margin); dy=max(3,(y1-y0)*margin)
 a=max(0,int(x0-dx)); b=max(0,int(y0-dy)); c=min(w,int(x1+dx)); d=min(h,int(y1+dy))
 return img[b:d,a:c],(a,b,c,d)

def retinex(img):
 x=img.astype(np.float32)+1
 logs=[]
 for sigma in (15,80,250):
  blur=cv2.GaussianBlur(x,(0,0),sigma)
  logs.append(np.log(x)-np.log(blur+1))
 r=np.mean(logs,axis=0)
 lo,hi=np.percentile(r,[1,99])
 return np.uint8(np.clip((r-lo)*255/(hi-lo+1e-6),0,255))

def illumination(img, mode="basic", soft=True, cap=1.6, structure=True):
 """Low-frequency shadow correction on luminance; parameters fixed a priori."""
 ycc=cv2.cvtColor(img,cv2.COLOR_BGR2YCrCb)
 y=ycc[:,:,0].astype(np.float32)
 h,w=y.shape; s=max(h,w)
 sigma=max(8,s*.12)
 illum=cv2.GaussianBlur(y,(0,0),sigma)
 ref=float(np.percentile(illum,85))
 rel=illum/(ref+1e-6)
 # suppress module-scale structure from the illumination field; smooth field already does this
 ratio=np.clip(ref/(illum+1e-3),1.0,cap)
 darkness=np.clip((.94-rel)/.34,0,1)
 mask=cv2.GaussianBlur(darkness,(0,0),max(3,s*.035)) if soft else (darkness>.35).astype(np.float32)
 if mode=="basic":
  applied=np.maximum(0,ratio-1)*mask
  out=y*(1+applied)
 else:
  # proposed: feathered, bounded correction, attenuated near strong QR module edges
  # Edge attenuation is evaluated at original spatial scale and only moderates the correction.
  edge=cv2.Laplacian(y,cv2.CV_32F,ksize=3)
  if structure:
   edge_strength=cv2.GaussianBlur(np.abs(edge),(0,0),max(1,s*.004))
   protect=np.clip(1-edge_strength/45,.35,1)
  else: protect=np.ones_like(y)
  applied=np.maximum(0,ratio-1)*mask*protect
  out=y*(1+applied)
 ycc[:,:,0]=np.uint8(np.clip(out,0,255))
 return cv2.cvtColor(ycc,cv2.COLOR_YCrCb2BGR),mask,illum

def methods(roi):
 t=time.perf_counter(); ycc=cv2.cvtColor(roi,cv2.COLOR_BGR2YCrCb); ycc[:,:,0]=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(ycc[:,:,0])
 clahe=cv2.cvtColor(ycc,cv2.COLOR_YCrCb2BGR); costs={"CLAHE":(time.perf_counter()-t)*1000}
 t=time.perf_counter(); ret=retinex(roi); costs["Retinex"]=(time.perf_counter()-t)*1000
 t=time.perf_counter(); basic,bmask,billum=illumination(roi,"basic",soft=False,cap=1.8); costs["Shadow_basic"]=(time.perf_counter()-t)*1000
 t=time.perf_counter(); proposed,pmask,pillum=illumination(roi,"proposed",soft=True,cap=1.55,structure=True); costs["Proposed"]=(time.perf_counter()-t)*1000
 ablations={}
 for name,kwargs in [("Ablation_hard_mask",dict(soft=False,cap=1.55,structure=True)),
                     ("Ablation_uncapped",dict(soft=True,cap=2.4,structure=True)),
                     ("Ablation_no_structure_protection",dict(soft=True,cap=1.55,structure=False))]:
  t=time.perf_counter(); ablations[name]=illumination(roi,"proposed",**kwargs)[0]; costs[name]=(time.perf_counter()-t)*1000
 # Ablation_no_mask applies smooth, bounded correction everywhere in shadow probability range.
 # Keep same routine except explicitly use unit mask for the matched no-mask control.
 def no_mask():
  ycc0=cv2.cvtColor(roi,cv2.COLOR_BGR2YCrCb); y=ycc0[:,:,0].astype(np.float32); il=cv2.GaussianBlur(y,(0,0),max(8,max(y.shape)*.12)); ref=np.percentile(il,85); r=np.clip(ref/(il+1e-3),1,1.55); edge=cv2.GaussianBlur(np.abs(cv2.Laplacian(y,cv2.CV_32F,ksize=3)),(0,0),max(1,max(y.shape)*.004)); prot=np.clip(1-edge/45,.35,1); ycc0[:,:,0]=np.uint8(np.clip(y*(1+(r-1)*prot),0,255)); return cv2.cvtColor(ycc0,cv2.COLOR_YCrCb2BGR)
 t=time.perf_counter(); ablations["Ablation_no_mask"]=no_mask(); costs["Ablation_no_mask"]=(time.perf_counter()-t)*1000
 return {"Raw":roi,"CLAHE":clahe,"Retinex":ret,"Shadow_basic":basic,"Proposed":proposed,**ablations},pmask,costs

def decode(img):
 try:
  rs=zxingcpp.read_barcodes(img,formats=zxingcpp.BarcodeFormat.QRCode)
  if not rs: return False,None,None
  text=rs[0].text
  return True,hashlib.sha256(text.encode()).hexdigest()[:16],len(text)
 except Exception: return False,None,None

def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--input",default=str(RAW)); ap.add_argument("--out",default=str(OUT)); args=ap.parse_args()
 indir=Path(args.input); out=Path(args.out); (out/"panels").mkdir(parents=True,exist_ok=True); (out/"roi_images").mkdir(exist_ok=True)
 records=[]; manifest=[]; missing=[]
 assigned={n:(gid,label,cond) for gid,label,nums in GROUPS for n,cond in zip(nums,CONDITIONS)}
 allfiles=list(indir.glob("*.jpg"))
 nums={int(re.search(r"(\d+)",p.name).group(1)):p for p in allfiles}
 for gid,label,seq in GROUPS:
  for n,cond in zip(seq,CONDITIONS):
   p=nums.get(n)
   if p is None: missing.append(fname(n)); continue
   with Image.open(p) as im:
    orient=im.getexif().get(274,1); img=cv2.imread(str(p),cv2.IMREAD_COLOR)
   if img is None: raise RuntimeError(f"Unreadable image file: {p}")
   loc0=time.perf_counter(); quad,how=locate(img); loc_ms=(time.perf_counter()-loc0)*1000
   im_h,im_w=img.shape[:2]
   if quad is None:
    roi=img; box=(0,0,im_w,im_h); fallback=True
   else:
    roi,box=crop_from_quad(img,quad); fallback=False
   # store standardized raw ROI for every method; source file stays byte-identical.
   named,mask,costs=methods(roi)
   for m,arr in named.items():
    t=time.perf_counter(); ok,ph,plen=decode(arr); latency=(time.perf_counter()-t)*1000
    records.append(dict(group_id=gid,printed_sheet_label=label,filename=p.name,condition=cond,method=m,
      localized=quad is not None,localizer=how,roi_fallback_full_image=fallback,
      readable=ok,decoded_payload_sha256_prefix=ph or "",decoded_text_length=plen if plen is not None else "",
      latency_ms=round(latency,3),restoration_latency_ms=round(costs.get(m,0),3),localization_latency_ms=round(loc_ms,3),roi_x0=box[0],roi_y0=box[1],roi_x1=box[2],roi_y1=box[3]))
   # Whole-frame, unmodified control. Its decode result complements the fixed raw ROI baseline.
   t=time.perf_counter(); ok,ph,plen=decode(img); lat=(time.perf_counter()-t)*1000
   records.append(dict(group_id=gid,printed_sheet_label=label,filename=p.name,condition=cond,method="Raw_fullframe",
      localized=quad is not None,localizer=how,roi_fallback_full_image=fallback,readable=ok,
      decoded_payload_sha256_prefix=ph or "",decoded_text_length=plen if plen is not None else "",latency_ms=round(lat,3),
      restoration_latency_ms=0,localization_latency_ms=round(loc_ms,3),roi_x0=box[0],roi_y0=box[1],roi_x1=box[2],roi_y1=box[3]))
   base=Path(p.name).stem
   cv2.imwrite(str(out/"roi_images"/(base+"_raw.png")),roi)
   proposed=named["Proposed"]
   # per-group Original / shadow probability mask / restored image panel
   mask3=cv2.applyColorMap(np.uint8(np.clip(mask*255,0,255)),cv2.COLORMAP_INFERNO)
   thumbs=[cv2.resize(x,(320,320)) for x in (roi,mask3,proposed)]
   panel=cv2.vconcat([cv2.hconcat(thumbs),np.full((32,960,3),255,np.uint8)])
   for j,labeltxt in enumerate(("Original ROI","Estimated shadow mask","Proposed restored ROI")):
    cv2.putText(panel,labeltxt,(j*320+8,342),cv2.FONT_HERSHEY_SIMPLEX,.48,(20,20,20),1,cv2.LINE_AA)
   cv2.imwrite(str(out/"panels"/(base+"_panel.png")),panel)
   g=gray(img)
   manifest.append(dict(group_id=gid,printed_sheet_label=label,condition=cond,filename=p.name,
       source_path=str(Path("raw")/"Exe253 partb "/p.name),size_bytes=p.stat().st_size,sha256=sha256(p),
       width=im_w,height=im_h,exif_orientation=orient,localized=quad is not None,localizer=how,
       gray_mean=round(float(np.mean(g)),3),gray_std=round(float(np.std(g)),3),laplacian_variance=round(float(cv2.Laplacian(g,cv2.CV_64F).var()),3),
       clipped_low_pct=round(float(np.mean(g<=5)*100),3),clipped_high_pct=round(float(np.mean(g>=250)*100),3),
       roi_x0=box[0],roi_y0=box[1],roi_x1=box[2],roi_y1=box[3],file_integrity="source preserved"))
   if cond=="Clean":
    ok,ph,plen=decode(img)
    # This is a visible-payload hash from a Clean photo, not independent ground truth.
    manifest[-1]["clean_fullframe_readable"]=ok; manifest[-1]["clean_payload_hash_unverified"]=ph or ""
 with open(out/"dataset_manifest.csv","w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)
 with open(out/"predictions.csv","w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
 summary=[]
 methods_list=list(dict.fromkeys(r["method"] for r in records))
 for cond in CONDITIONS:
  for meth in methods_list:
   z=[r for r in records if r["condition"]==cond and r["method"]==meth]
   summary.append(dict(condition=cond,method=meth,n=len(z),readable=sum(r["readable"] for r in z),readability_pct=round(100*sum(r["readable"] for r in z)/len(z),1) if z else "",localized=sum(r["localized"] for r in z),median_decode_latency_ms=round(statistics.median(r["latency_ms"] for r in z),3) if z else "",median_restoration_latency_ms=round(statistics.median(r["restoration_latency_ms"] for r in z),3) if z else ""))
 with open(out/"condition_summary.csv","w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
 # paired recovery/regression by same original image and localization-conditioned ROI protocol
 paired=[]
 for meth in methods_list:
  if meth in ("Raw","Raw_fullframe"): continue
  for baseline in ("Raw","Raw_fullframe"):
   for cond in CONDITIONS:
    a={(r['group_id'],r['filename']):r['readable'] for r in records if r['method']==baseline and r['condition']==cond}
    b={(r['group_id'],r['filename']):r['readable'] for r in records if r['method']==meth and r['condition']==cond}
    pairs=list(a.keys() & b.keys()); rec=sum(not a[k] and b[k] for k in pairs); reg=sum(a[k] and not b[k] for k in pairs)
    paired.append(dict(baseline=baseline,condition=cond,method=meth,n=len(pairs),recoveries=rec,regressions=reg,net=rec-reg,baseline_readable=sum(a[k] for k in pairs),method_readable=sum(b[k] for k in pairs)))
 with open(out/"recovery_regression.csv","w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(paired[0])); w.writeheader(); w.writerows(paired)
 payloads=sorted(set(m["clean_payload_hash_unverified"] for m in manifest if m.get("clean_payload_hash_unverified")))
 present_nums=set(nums); filename_gaps=[fname(n) for n in range(490,570) if n not in present_nums]
 report={"images_in_manifest":len(manifest),"expected_images":70,"groups":len(GROUPS),"conditions":CONDITIONS,"missing_expected_files":missing,"numeric_filename_gaps_in_0490_0569":filename_gaps,
  "duplicate_file_hashes":{h:[m["filename"] for m in manifest if m["sha256"]==h] for h in set(m["sha256"] for m in manifest) if sum(x["sha256"]==h for x in manifest)>1},
  "unique_clean_decoded_payload_hashes_unverified":len(payloads),"ground_truth_status":"No independently supplied payload list. Payload hashes read from Clean photographs are exploratory identity clues only; Exact Decode Rate is not claimed.",
  "groups_defined_by":"printed sheet labels in source photographs plus user-provided five-condition order; duplicate visible QR identities are permitted.","missing_files":missing,
  "quality_metric_policy":"PSNR/SSIM omitted because separate handheld photographs are not geometrically registered and no validity-checked pixel reference is available.",
  "post_tuning_status":"No data-driven parameter tuning; all parameters fixed before scoring. Dataset is small and inspected; this is not an untouched test set.","localization_method":"OpenCV QR quadrilateral detect on original; ZXing decoded geometry fallback; full-image decoding fallback when no quadrilateral is found.","decode_engine":"ZXing-C++ (zxing-cpp)","parameter_summary":{"CLAHE":"clipLimit=2, grid 8x8","Retinex":"MSR sigma 15/80/250 px","basic shadow":"Gaussian illumination sigma=12% max ROI dimension, hard shadow threshold, gain cap 1.8","proposed":"Gaussian illumination field; soft shadow weight; cap 1.55; edge-protection; fixed constants"}}
 (out/"study_metadata.json").write_text(json.dumps(report,indent=2))
 print(json.dumps({"images":len(manifest),"groups":len(GROUPS),"missing":missing,"summary":[x for x in summary if x['method'] in ('Raw','CLAHE','Retinex','Shadow_basic','Proposed')]},indent=2))
if __name__=="__main__": main()
