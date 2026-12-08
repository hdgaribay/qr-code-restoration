#!/usr/bin/env python3
"""Reduced-budget CPU training and validation selection for all neural branches."""
from __future__ import annotations
import csv, json, os, random, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, zxingcpp
from torch import nn
from torch.utils.data import Dataset,DataLoader
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.unet import CompactUNet,proposal_qr_loss,model_parameter_count

DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
THREADS=min(6,os.cpu_count() or 1); torch.set_num_threads(THREADS)
torch.backends.mkldnn.enabled=True
DATA=ROOT/'datasets/synthetic'
CONDITIONS=['S','DS','SG','DSG']
SEED=25320261125
PARAMS={'epochs':1,'identities_per_epoch':2000,'batch_size':32,'learning_rate':2e-4,'weight_decay':1e-5,'gradient_clip_norm':1.0,
    'cpu_threads':THREADS,'num_workers':0,'device':str(DEVICE),'memory_format':'channels_last','validation_thresholds':[.4,.5,.6],
    'cpu_reduced_budget':DEVICE.type=='cpu','training_budget_note':'One full pass over all 2,000 training identities per model/variant; validation set has 200 separate identities and five conditions.'}

class QRDataset(Dataset):
    def __init__(self,rows): self.rows=rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; base=DATA
        x=cv2.imread(str(base/r['path']),cv2.IMREAD_GRAYSCALE)
        target=cv2.imread(str(base/r['target_path']),cv2.IMREAD_GRAYSCALE)
        mask=cv2.imread(str(base/r['mask_path']),cv2.IMREAD_GRAYSCALE)
        if x is None or target is None or mask is None:raise IOError(r)
        return (torch.from_numpy(x.copy()).float()[None]/255.,torch.from_numpy(target.copy()).float()[None]/255.,torch.from_numpy((mask>0).astype(np.float32))[None])

def rows_for_training(model_type,epoch=0):
    df=pd.read_csv(DATA/'manifests'/'train_manifest.csv'); clean={r.identity:r for r in df[df.condition=='clean'].itertuples()}
    impaired=df[df.condition!='clean']; ids=sorted(clean); rows=[]
    for i,ident in enumerate(ids):
        if model_type=='single':cond='S'
        else:cond=CONDITIONS[(i+epoch)%len(CONDITIONS)]
        r=impaired[(impaired.identity==ident)&(impaired.condition==cond)].iloc[0]; c=clean[ident]
        rows.append({'identity':ident,'condition':cond,'path':r.path,'target_path':c.path,'mask_path':c.mask_path,'payload':r.payload})
    return rows

def validation_rows():
    df=pd.read_csv(DATA/'manifests'/'validation_manifest.csv'); clean={r.identity:r for r in df[df.condition=='clean'].itertuples()}; rows=[]
    for r in df.to_dict('records'):
        c=clean[r['identity']]
        rows.append({'identity':r['identity'],'condition':r['condition'],'path':r['path'],'target_path':c.path,'mask_path':c.mask_path,'payload':r['payload']})
    return rows

def macro_rate(records):
    return float(np.mean([np.mean([r['success'] for r in records if r['condition']==c]) for c in ['clean']+CONDITIONS]))

def predict_val(model,rows):
    model.eval(); out=[]; loader=DataLoader(QRDataset(rows),batch_size=32,shuffle=False,num_workers=0)
    with torch.no_grad():
        for batch,(x,y,m) in enumerate(loader):
            x=x.to(DEVICE,memory_format=torch.channels_last); prob=model(x).float().cpu().numpy()[:,0]
            for j in range(len(prob)):
                k=batch*32+j; out.append((prob[j],rows[k]))
    return out

def threshold_validation(preds,thresholds):
    results=[]
    for th in thresholds:
        rows=[]
        for prob,r in preds:
            binary=np.where(prob>=th,255,0).astype(np.uint8)
            try:
                dec=zxingcpp.read_barcodes(binary,formats=zxingcpp.BarcodeFormat.QRCode); text=dec[0].text if dec else ''
            except Exception:text=''
            rows.append({'identity':r['identity'],'condition':r['condition'],'success':int(text==r['payload']),'decoded':text,'threshold':th})
        by={c:np.mean([x['success'] for x in rows if x['condition']==c]) for c in ['clean']+CONDITIONS}
        results.append({'threshold':th,'macro_decode_rate':float(np.mean(list(by.values()))),'condition_rates':by,'records':rows})
    results.sort(key=lambda r:(r['macro_decode_rate'],r['condition_rates']['clean'],-abs(r['threshold']-.5)),reverse=True)
    return results

def val_bce(model,rows):
    model.eval(); losses=[]; loader=DataLoader(QRDataset(rows),batch_size=16,shuffle=False,num_workers=0)
    with torch.no_grad():
        for x,y,_ in loader:
            x=x.to(DEVICE,memory_format=torch.channels_last); y=y.to(DEVICE,memory_format=torch.channels_last)
            losses.append(float(nn.functional.binary_cross_entropy(model(x),y).cpu()))
    return float(np.mean(losses))

def save_checkpoint(path,model,config,epoch,train_loss,val_loss):
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'config':config,'epoch':epoch,
        'train_loss':train_loss,'validation_bce':val_loss,'parameter_count':model_parameter_count(model),'seed':SEED},path)

def train_variant(name,train_type,loss_kind,alpha=0.,lam=0.,save=True):
    seed=SEED; random.seed(seed); np.random.seed(seed%(2**32)); torch.manual_seed(seed)
    model=CompactUNet().to(DEVICE,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=PARAMS['learning_rate'],weight_decay=PARAMS['weight_decay'])
    vrows=validation_rows(); train_rows=rows_for_training(train_type,0)
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(QRDataset(train_rows),batch_size=PARAMS['batch_size'],shuffle=True,num_workers=0,generator=generator,drop_last=False)
    start=time.perf_counter(); losses=[]; model.train()
    for step,(x,y,m) in enumerate(loader,1):
        x=x.to(DEVICE,memory_format=torch.channels_last); y=y.to(DEVICE,memory_format=torch.channels_last); m=m.to(DEVICE,memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True); logits=model.forward_logits(x)
        if loss_kind=='bce':loss=nn.functional.binary_cross_entropy_with_logits(logits,y)
        elif loss_kind=='qr':loss,_=proposal_qr_loss(logits,y,m,alpha,lam)
        elif loss_kind=='structure':loss,_=proposal_qr_loss(logits,y,m,alpha,0.)
        elif loss_kind=='gradient':loss,_=proposal_qr_loss(logits,y,m,0.,lam)
        else:raise ValueError(loss_kind)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),PARAMS['gradient_clip_norm']); opt.step(); losses.append(float(loss.detach().cpu()))
        if step%25==0:print(f'{name}: step {step}/{len(loader)} loss={np.mean(losses[-25:]):.5f}',flush=True)
    train_loss=float(np.mean(losses)); val_loss=val_bce(model,vrows); elapsed=time.perf_counter()-start
    preds=predict_val(model,vrows); thres=threshold_validation(preds,PARAMS['validation_thresholds']); best=thres[0]
    config={'model':name,'input':'256x256 grayscale','widths':[16,32,64,128],'loss':loss_kind,'alpha':alpha,'lambda':lam,
        'training_condition_distribution':'S only' if train_type=='single' else 'balanced S,DS,SG,DSG; rotating condition per identity across epochs',**PARAMS,
        'selected_threshold':best['threshold'],'validation_macro_decode_rate':best['macro_decode_rate'],'validation_bce':val_loss}
    output=ROOT/'checkpoints'/f'{name}.pt'; save_checkpoint(output,model,config,1,train_loss,val_loss)
    log={'model':name,'train_loss':train_loss,'validation_bce':val_loss,'runtime_seconds':elapsed,'steps':len(loader),'samples':len(train_rows),
        'parameter_count':model_parameter_count(model),'validation_threshold':best['threshold'],'validation_macro_decode_rate':best['macro_decode_rate'],
        'validation_condition_rates':best['condition_rates'],'alpha':alpha,'lambda':lam,'loss_kind':loss_kind,'epoch':1}
    (ROOT/'logs'/f'{name}_training.json').write_text(json.dumps(log,indent=2),encoding='utf8')
    pd.DataFrame([{'epoch':1,'train_loss':train_loss,'validation_bce':val_loss,'runtime_seconds':elapsed}]).to_csv(ROOT/'logs'/f'{name}_learning_curve.csv',index=False)
    # Validation prediction records are stored for audit/checkpoint selection.
    for row in best['records']:row['model']=name
    pd.DataFrame(best['records']).to_csv(ROOT/'results'/f'{name}_validation_decodes.csv',index=False)
    del model,opt,preds
    return log,thres

def main():
    ROOT.joinpath('checkpoints').mkdir(exist_ok=True); ROOT.joinpath('logs').mkdir(exist_ok=True); ROOT.joinpath('results').mkdir(exist_ok=True)
    results=[]
    print('Training U-NET SINGLE (full 2,000-identity S-only pass)',flush=True)
    l,_=train_variant('unet_single','single','bce');results.append(l)
    print('Training U-NET ALL (full 2,000-identity balanced mixed pass)',flush=True)
    l,_=train_variant('unet_all','all','bce');results.append(l)
    # Small validation-only grid for structure-loss weights. Both candidates have the same one-pass budget.
    candidates=[]
    for alpha,lam in [(2.0,.05),(4.0,.1)]:
        name=f'qr_loss_candidate_a{int(alpha)}_l{str(lam).replace(".","p")}'
        print(f'Training validation-only QR loss candidate alpha={alpha}, lambda={lam}',flush=True)
        l,ths=train_variant(name,'all','qr',alpha,lam);results.append(l)
        candidates.append((l,ths,alpha,lam,name))
    chosen=max(candidates,key=lambda x:(x[0]['validation_macro_decode_rate'],x[0]['validation_condition_rates'].get('clean',0)))
    _,_,alpha,lam,candname=chosen
    # Candidate checkpoint itself is retained as the trained QR-loss model: same one-pass budget as the other main branches.
    selected=torch.load(ROOT/'checkpoints'/f'{candname}.pt',map_location='cpu',weights_only=False)
    selected['config']['model']='unet_qr_loss'; selected['config']['selected_from_validation_grid']=True
    torch.save(selected,ROOT/'checkpoints'/'unet_qr_loss.pt')
    qlog=json.loads((ROOT/'logs'/f'{candname}_training.json').read_text()); qlog['model']='unet_qr_loss';qlog['selected_from_validation_grid']=True;qlog['candidate_models']=[x[4] for x in candidates]
    (ROOT/'logs'/'unet_qr_loss_training.json').write_text(json.dumps(qlog,indent=2),encoding='utf8')
    pd.read_csv(ROOT/'results'/f'{candname}_validation_decodes.csv').assign(model='unet_qr_loss').to_csv(ROOT/'results'/'unet_qr_loss_validation_decodes.csv',index=False)
    qlog['checkpoint_config']=json.loads((ROOT/'logs'/f'{candname}_training.json').read_text())
    (ROOT/'configs'/'selected_neural_parameters.json').write_text(json.dumps({'selected_alpha':alpha,'selected_lambda':lam,'selected_model':candname,
        'selection_data':'200 independent validation identities; no existing V2 identities','candidate_summary':[x[0] for x in candidates]},indent=2),encoding='utf8')
    results.append(qlog)
    # Loss-component ablations: one CPU pass each, same architecture and training identity count.
    for name,kind,a,lmb in [('unet_qr_structure_only','structure',alpha,0.),('unet_qr_gradient_only','gradient',0.,lam)]:
        print(f'Training loss-component ablation {name}',flush=True); l,_=train_variant(name,'all',kind,a,lmb); results.append(l)
    pd.DataFrame(results).to_csv(ROOT/'results'/'training_summary.csv',index=False)
    summary={'main_models':['unet_single','unet_all','unet_qr_loss'],'loss_ablation_models':['unet_qr_structure_only','unet_qr_gradient_only'],
        'candidate_models':[x[4] for x in candidates],'device':str(DEVICE),'threads':THREADS,'epochs_per_checkpoint':1,'training_samples_per_model':2000,
        'architecture_parameter_count':model_parameter_count(CompactUNet()),'train_validation_test_identity_overlap':0,'run_summary':'All saved models completed one full pass over 2,000 training identities; main budgets are comparable.'}
    (ROOT/'logs'/'training_run_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
