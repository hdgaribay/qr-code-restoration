"""Compact four-scale grayscale U-Net required by the ECE253 proposal."""
import torch
from torch import nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block=nn.Sequential(
            nn.Conv2d(cin,cout,3,padding=1,bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout,cout,3,padding=1,bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
    def forward(self,x): return self.block(x)

class CompactUNet(nn.Module):
    def __init__(self, widths=(16,32,64,128)):
        super().__init__()
        self.enc1=ConvBlock(1,widths[0]); self.enc2=ConvBlock(widths[0],widths[1]); self.enc3=ConvBlock(widths[1],widths[2]); self.enc4=ConvBlock(widths[2],widths[3])
        self.pool=nn.MaxPool2d(2)
        self.up3=nn.ConvTranspose2d(widths[3],widths[2],2,2); self.dec3=ConvBlock(widths[2]*2,widths[2])
        self.up2=nn.ConvTranspose2d(widths[2],widths[1],2,2); self.dec2=ConvBlock(widths[1]*2,widths[1])
        self.up1=nn.ConvTranspose2d(widths[1],widths[0],2,2); self.dec1=ConvBlock(widths[0]*2,widths[0])
        self.out=nn.Conv2d(widths[0],1,1)
    def forward_logits(self,x):
        e1=self.enc1(x); e2=self.enc2(self.pool(e1)); e3=self.enc3(self.pool(e2)); e4=self.enc4(self.pool(e3))
        d3=self.dec3(torch.cat([self.up3(e4),e3],dim=1)); d2=self.dec2(torch.cat([self.up2(d3),e2],dim=1)); d1=self.dec1(torch.cat([self.up1(d2),e1],dim=1))
        return self.out(d1)
    def forward(self,x): return torch.sigmoid(self.forward_logits(x))

def proposal_qr_loss(logits,target,mask,alpha=4.0,lam=0.1):
    """Equation (3): weighted BCE plus horizontal/vertical gradient L1."""
    bce=F.binary_cross_entropy_with_logits(logits,target,reduction='none')
    weighted=((1.0+alpha*mask)*bce).mean()
    prob=torch.sigmoid(logits)
    gx=(prob[:,:,:,1:]-prob[:,:,:,:-1])-(target[:,:,:,1:]-target[:,:,:,:-1])
    gy=(prob[:,:,1:,:]-prob[:,:,:-1,:])-(target[:,:,1:,:]-target[:,:,:-1,:])
    grad=(gx.abs().mean()+gy.abs().mean())/2.0
    return weighted+lam*grad, {'weighted_bce':weighted.detach(),'gradient_l1':grad.detach()}

def model_parameter_count(model): return sum(p.numel() for p in model.parameters())
