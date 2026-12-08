"""Proposal-compliant, deterministic classical restoration methods."""
from __future__ import annotations
import cv2, numpy as np

def _odd(x):
    n=max(3,int(round(x))); return n if n%2 else n+1

def sauvola(gray,window,k=.2,R=128):
    win=_odd(window); x=gray.astype(np.float32)/255
    m=cv2.boxFilter(x,-1,(win,win),normalize=True,borderType=cv2.BORDER_REFLECT)
    m2=cv2.boxFilter(x*x,-1,(win,win),normalize=True,borderType=cv2.BORDER_REFLECT)
    sd=np.sqrt(np.maximum(m2-m*m,0)); t=m*(1+k*(sd/(R/255)-1))
    return np.where(x>t,255,0).astype(np.uint8)

def estimate_quad(gray):
    try:
        ok,points=cv2.QRCodeDetector().detect(gray)
        if ok and points is not None: return points.reshape(-1,2).astype(np.float32)
    except cv2.error: pass
    return None

def _runs(bits):
    if not len(bits): return [],[]
    colors=[]; counts=[]; prev=int(bits[0]); count=1
    for z in bits[1:]:
        z=int(z)
        if z==prev: count+=1
        else: colors.append(prev); counts.append(count); prev=z; count=1
    colors.append(prev); counts.append(count); return colors,counts

def estimate_module_pitch(gray, fallback_px=6.0):
    """Finder 1:1:3:1:1 run estimator with horizontal/vertical cross-check."""
    h,w=gray.shape; L=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41)))
    norm=np.clip(gray.astype(np.float32)*180/(L.astype(np.float32)+1),0,255).astype(np.uint8)
    bw=cv2.adaptiveThreshold(norm,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,31,3)
    binary=bw==0; found=[]
    # scan rows and cols, collect patterns close to 1:1:3:1:1; cross-check orthogonally
    for axis in (0,1):
        arr=binary if axis==0 else binary.T
        H,W=arr.shape
        for y in range(2,H-2,2):
            colors,counts=_runs(arr[y])
            for i in range(max(0,len(counts)-4)):
                if colors[i:i+5] != [1,0,1,0,1]: continue
                rr=np.asarray(counts[i:i+5],float); unit=rr.sum()/7
                if unit<1.5 or unit>32: continue
                expected=np.array([1,1,3,1,1])*unit
                err=float(np.mean(np.abs(rr-expected)/(expected+1e-6)))
                if err>.40: continue
                center=int(sum(counts[:i+2])+counts[i+2]//2)
                # Cross-check around the central black run on the perpendicular scan.
                col=arr[:,center]; c2,n2=_runs(col)
                for j in range(max(0,len(n2)-4)):
                    if c2[j:j+5]!=[1,0,1,0,1]:continue
                    r2=np.asarray(n2[j:j+5],float); u2=r2.sum()/7
                    e2=float(np.mean(np.abs(r2-np.array([1,1,3,1,1])*u2)/(np.array([1,1,3,1,1])*u2+1e-6)))
                    if e2<.35 and abs(u2-unit)/max(u2,unit)<.35:
                        found.append((float((unit+u2)/2),float((err+e2)/2))); break
    if len(found)<3:
        return {'pitch_px':float(fallback_px),'confidence':0.0,'candidate_count':len(found),'relative_mad':None,'used_fallback':True}
    vals=np.asarray([x[0] for x in found]); med=float(np.median(vals)); mad=float(np.median(np.abs(vals-med))/(med+1e-6)); quality=float(np.median([x[1] for x in found]))
    conf=float(np.clip((len(found)/12)*np.exp(-5*mad-3*quality),0,1))
    if conf<.20 or mad>.25:
        return {'pitch_px':float(fallback_px),'confidence':conf,'candidate_count':len(found),'relative_mad':mad,'used_fallback':True}
    return {'pitch_px':med,'confidence':conf,'candidate_count':len(found),'relative_mad':mad,'used_fallback':False}

def guided_filter(guide,src,radius,eps=1e-3):
    I=guide.astype(np.float32)/255; p=src.astype(np.float32)/255; r=max(2,int(radius)); k=(2*r+1,2*r+1)
    meanI=cv2.boxFilter(I,-1,k,normalize=True,borderType=cv2.BORDER_REFLECT); meanp=cv2.boxFilter(p,-1,k,normalize=True,borderType=cv2.BORDER_REFLECT)
    corrI=cv2.boxFilter(I*I,-1,k,normalize=True,borderType=cv2.BORDER_REFLECT); corrIp=cv2.boxFilter(I*p,-1,k,normalize=True,borderType=cv2.BORDER_REFLECT)
    a=(corrIp-meanI*meanp)/(corrI-meanI*meanI+eps); b=meanp-a*meanI
    q=cv2.boxFilter(a,-1,k,normalize=True,borderType=cv2.BORDER_REFLECT)*I+cv2.boxFilter(b,-1,k,normalize=True,borderType=cv2.BORDER_REFLECT)
    return np.clip(q*255,1,255).astype(np.uint8)

def fit_quadratic_surface(gray,quad,pitch):
    h,w=gray.shape; yy,xx=np.mgrid[:h,:w].astype(np.float32)
    if quad is not None:
        x0,y0=quad.min(axis=0); x1,y1=quad.max(axis=0); pad=4*pitch
        candidate=(xx>=max(0,x0-pad))&(xx<=min(w-1,x1+pad))&(yy>=max(0,y0-pad))&(yy<=min(h-1,y1+pad))
        inside=(xx>=x0)&(xx<=x1)&(yy>=y0)&(yy<=y1); anchors=candidate&~inside
    else:
        pad=int(max(8,4*pitch)); anchors=np.zeros((h,w),bool); anchors[:pad,:]=True; anchors[-pad:,:]=True; anchors[:,:pad]=True; anchors[:,-pad:]=True
    if anchors.sum()<64:
        pad=int(max(8,4*pitch)); anchors=np.zeros((h,w),bool); anchors[:pad,:]=True; anchors[-pad:,:]=True; anchors[:,:pad]=True; anchors[:,-pad:]=True
    # Anchor patches must be consistent with a white quiet zone; remove darkest candidates.
    vals=gray[anchors]; anchors &= gray>=np.percentile(vals,45)
    xn=(xx-w/2)/w; yn=(yy-h/2)/h
    A=np.stack([np.ones(h*w),xn.ravel(),yn.ravel(),(xn*xn).ravel(),(xn*yn).ravel(),(yn*yn).ravel()],axis=1)
    sel=anchors.ravel(); As=A[sel]; z=gray.ravel()[sel].astype(float)
    if len(z)<30:return np.full_like(gray,np.median(gray)),anchors,'constant_fallback'
    weights=np.ones(len(z)); coef=np.zeros(6)
    for _ in range(6):
        sw=np.sqrt(weights); coef=np.linalg.lstsq(As*sw[:,None],z*sw,rcond=None)[0]; residual=z-As@coef
        scale=np.median(np.abs(residual-np.median(residual)))+1e-6; weights=np.minimum(1,1.5*scale/np.maximum(np.abs(residual),1e-6))
    surf=np.clip((A@coef).reshape(h,w),1,255).astype(np.uint8)
    return surf,anchors,'quiet_zone_quad' if quad is not None else 'border_fallback'

def basic(gray,config):
    if config['clahe']:
        x=cv2.createCLAHE(clipLimit=float(config['clip_limit']),tileGridSize=(8,8)).apply(gray)
    else:x=gray
    mode=cv2.ADAPTIVE_THRESH_GAUSSIAN_C if config['method']=='gaussian' else cv2.ADAPTIVE_THRESH_MEAN_C
    out=cv2.adaptiveThreshold(x,255,mode,cv2.THRESH_BINARY,int(config['window']),float(config['C']))
    if config.get('invert',False):out=255-out
    return out

def classical_original(gray,config,intermediates=None):
    k=_odd(config['kernel_px']); window=_odd(config['sauvola_window_px'])
    L=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    sigma=float(config['gaussian_sigma']); L=cv2.GaussianBlur(L,(0,0),sigma)
    N=np.clip(gray.astype(np.float32)*180/(L.astype(np.float32)+1),0,255).astype(np.uint8)
    out=sauvola(N,window,float(config['k']))
    if intermediates is not None: intermediates.update(morphological_illumination=L,normalized=N,final_binary=out)
    return out

def qr_aware(gray,config,intermediates=None,pitch_fallback=6.0,geometry=None):
    if geometry is None: pitch=estimate_module_pitch(gray,pitch_fallback); quad=estimate_quad(gray)
    else: pitch=geometry['pitch']; quad=geometry['quad']
    w=pitch['pitch_px']
    ker=_odd(config['closing_multiplier']*w) if config.get('closing_multiplier') is not None else _odd(config['closing_kernel_px'])
    win=_odd(config['window_multiplier']*w) if config.get('window_multiplier') is not None else _odd(config['sauvola_window_px'])
    morph=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(ker,ker)))
    if config.get('use_anchors',True): surf,anchors,anchor_mode=fit_quadratic_surface(gray,quad,w)
    else: surf=morph.copy(); anchors=np.zeros_like(gray,dtype=bool); anchor_mode='anchors_disabled_ablation'
    blend=cv2.addWeighted(morph,.5,surf,.5,0)
    if config.get('use_guided_filter',True): L=guided_filter(gray,blend,max(2,int(config['guided_radius_multiplier']*w)),float(config['guided_eps']))
    else: L=cv2.GaussianBlur(blend,(0,0),max(1,w*1.2))
    N=np.clip(gray.astype(np.float32)*180/(L.astype(np.float32)+1),0,255).astype(np.uint8)
    out=sauvola(N,win,float(config['k']))
    diagnostics={'estimated_pitch_px':w,'pitch_confidence':pitch['confidence'],'pitch_candidates':pitch['candidate_count'],'pitch_relative_mad':pitch['relative_mad'],
        'pitch_fallback':pitch['used_fallback'],'finder_quad_detected':quad is not None,'closing_kernel_px':ker,'sauvola_window_px':win,'anchor_mode':anchor_mode}
    if intermediates is not None:
        overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR); overlay[anchors]=(0,0,255)
        if quad is not None: cv2.polylines(overlay,[np.round(quad).astype(np.int32)],True,(0,255,0),1)
        intermediates.update(original=gray,morphological_illumination=morph,quiet_zone_anchors=overlay,fitted_illumination_surface=surf,
            guided_illumination=L,normalized=N,final_binary=out)
    return out,diagnostics
