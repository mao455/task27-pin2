"""Full-image centre localization. Coordinates throughout are edge-based (pixel centres are .5,1.5,...)."""
import torch
from torch import nn
import torch.nn.functional as F
def block(inp,out,k=3,s=1):
 return nn.Sequential(nn.Conv2d(inp,out,k,stride=s,padding=k//2,bias=False),nn.BatchNorm2d(out),nn.SiLU(inplace=True))
class Skip(nn.Module):
 def __init__(self,d):
  super().__init__()
  self.conv=nn.Sequential(block(d,d),nn.Conv2d(d,d,3,padding=1,bias=False),nn.BatchNorm2d(d))
 def forward(self,x):return F.silu(x+self.conv(x))
class Pin(nn.Module):
 def __init__(self,channels=16):
  super().__init__()
  b=channels
  self.b1=nn.Sequential(block(3,b,5,2),block(b,b),block(b,2*b,3,2),Skip(2*b))
  self.b2=nn.Sequential(block(2*b,3*b,3,2),Skip(3*b),Skip(3*b))
  self.b3=nn.Sequential(block(3*b,5*b,3,2),Skip(5*b),Skip(5*b))
  self.f2=nn.Sequential(block(8*b,3*b),Skip(3*b))
  self.f1=nn.Sequential(block(5*b,2*b),block(2*b,b),nn.Conv2d(b,2,1))
  nn.init.constant_(self.f1[-1].bias,-3.)
 def forward(self,x):
  a=self.b1(x)
  b=self.b2(a)
  c=self.b3(b)
  e=self.f2(torch.cat([b,F.interpolate(c,size=b.shape[-2:],mode='nearest')],1))
  return self.f1(torch.cat([a,F.interpolate(e,size=a.shape[-2:],mode='nearest')],1))
def decode(z):
 # Local soft argmax, independent per heatmap, with actual peak logit (not probability).
 b,k,h,w=z.shape
 a=z.float().reshape(b,k,h*w);m,i=a.max(-1)
 y,x=torch.meshgrid(torch.arange(h,device=z.device),torch.arange(w,device=z.device),indexing='ij')
 grid=torch.stack([x.flatten(),y.flatten()],-1).float()
 peak=torch.stack([i%w,torch.div(i,w,rounding_mode='floor')],-1).float()
 d=(grid[None,None,:,:]-peak[:,:,None,:]).square().sum(3)
 prob=torch.softmax(a.masked_fill(d>9.,-100.),-1)
 xy=(prob@grid+.5)*(640./w)
 second=a.masked_fill(d<36.,-100.).amax(-1)
 return torch.cat([xy,m.unsqueeze(-1),(m-second).unsqueeze(-1)],-1)
