"""Exact decode, module-error, paired recovery, and image-quality metrics."""
from __future__ import annotations
import cv2, numpy as np
from skimage.metrics import structural_similarity

def module_error_metrics(restored,matrix_json):
    d=matrix_json; mat=np.asarray(d['matrix'],dtype=np.uint8); mask=np.asarray(d['structural_mask_matrix'],dtype=np.uint8)
    geom=d['geometry']; side=mat.shape[0]; size=restored.shape[0]
    pred=np.zeros_like(mat,dtype=np.uint8)
    # Match OpenCV INTER_NEAREST generation mapping exactly; no alignment search is performed.
    for r in range(side):
        y0=int(np.ceil(r*size/side)); y1=int(np.ceil((r+1)*size/side))
        for c in range(side):
            x0=int(np.ceil(c*size/side)); x1=int(np.ceil((c+1)*size/side))
            region=restored[y0:y1,x0:x1]
            pred[r,c]=int(float(region.mean())<127.5) if region.size else 0
    errors=(pred!=mat).astype(np.uint8); border=int(geom['quiet_zone_modules']); n=int(geom['symbol_modules'])
    symbol=np.zeros_like(mat,dtype=bool); symbol[border:border+n,border:border+n]=True
    finder=np.zeros_like(mat,dtype=bool)
    for y,x,h,w in geom['finder_regions_matrix_coords']:finder[y:y+h,x:x+w]=True
    timing=np.zeros_like(mat,dtype=bool); off=border
    timing[off+6,off+8:off+n-8]=True; timing[off+8:off+n-8,off+6]=True
    alignment=np.zeros_like(mat,dtype=bool)
    for y,x in geom['alignment_centers_matrix_coords']:alignment[y-2:y+3,x-2:x+3]=True
    fixed=(finder|timing|alignment)&symbol
    def rate(region):
        den=int(region.sum()); return {'errors':int((errors*region).sum()),'modules':den,'mer':float((errors*region).sum()/den) if den else None}
    return {'mer':rate(symbol),'finder_mer':rate(finder&symbol),'timing_mer':rate(timing&symbol),'alignment_mer':rate(alignment&symbol),'fixed_pattern_mer':rate(fixed)}

def image_quality(restored,reference):
    a=restored.astype(np.float64);b=reference.astype(np.float64)
    mse=float(np.mean((a-b)**2)); psnr=float('inf') if mse==0 else float(10*np.log10((255.**2)/mse))
    ssim=float(structural_similarity(restored,reference,data_range=255,channel_axis=None))
    return psnr,ssim

def decode_all(gray):
    import zxingcpp
    try:
        rs=zxingcpp.read_barcodes(gray,formats=zxingcpp.BarcodeFormat.QRCode)
        return rs,[r.text for r in rs],''
    except Exception as e:return [],[],type(e).__name__+':'+str(e)[:200]
