"""Original Pin2 training augmentation and objective. See README for tensor layouts."""
import torch
import torch.nn.functional as F


def draw(batch,points):
 n,h,w,_=batch.shape
 dev=batch.device
 f=lambda *s:torch.rand(*s,device=dev)
 angle=.64*(f(n)-.5)
 cs,sn=angle.cos(),angle.sin()
 s=.79+.4*f(n)
 flip=torch.where(f(n)<.5,-1.,1.)
 a=torch.stack((cs*s*flip,-sn*s*flip,sn*s,cs*s),-1).reshape(-1,2,2)
 shift=torch.stack([(f(n)-.5)*w*.35,(f(n)-.5)*h*.44],1)
 center=batch.new_tensor([w*.5,h*.5],dtype=torch.float32)
 y,x=torch.meshgrid(torch.arange(h,device=dev),torch.arange(w,device=dev),indexing='ij')
 grid=torch.stack([x,y],2).float().reshape(1,-1,2)+.5-center
 inverse=(a.transpose(1,2)/s[:,None,None].square())
 g=((grid-shift[:,None])@inverse.transpose(1,2)/center).reshape(n,h,w,2)
 inp=F.grid_sample(batch.permute(0,3,1,2).float()/255,g,padding_mode='border',align_corners=False)
 inp=(inp-(.35+.3*f(n,1,1,1)))*(.7+.65*f(n,1,1,1))+.5
 inp=(inp+(.5-f(n,3,1,1))*.15).clamp(0,1)
 pt=(points/640*w-center)@a.transpose(1,2)+center+shift[:,None]
 vis=(points[:,:,0]>=0)&((pt>6)&(pt<2*center-6)).all(-1)
 allowed=(points[:,:,0]!=-2)&(vis|((pt< -12)|(pt>2*center+12)).any(-1))
 return inp*2-1,pt,vis,allowed
def loss_fn(logits,pt,vis,allowed):
 z=logits.float()
 y,x=torch.meshgrid(torch.arange(z.shape[2],device=z.device),torch.arange(z.shape[3],device=z.device),indexing='ij')
 d=(torch.stack((x,y),-1).float()[None,None]+.5-pt[:,:,None,None]/4).square().sum(-1)
 s=z.new_tensor([1.15,1.5])[None,:,None,None]
 t=torch.exp(-d/(2*s.square()))*vis[:,:,None,None]
 # Varifocal-like soft target logistic loss plus conditional distribution over centres.
 v=allowed[:,:,None,None].float()
 q=torch.sigmoid(z)
 ce=F.binary_cross_entropy_with_logits(z,t,reduction='none')
 loss=(ce*((q-t).abs().pow(1.5)+t*.22)*v).sum()/vis.sum().clamp_min(1)
 lmap=F.log_softmax(z.flatten(2),-1)
 tgt=F.softmax(-d.flatten(2)/2,-1)
 kl=((tgt*(torch.log(tgt.clamp_min(1e-8))-lmap)).sum(-1)*vis).sum()/vis.sum().clamp_min(1)
 return loss+kl
