"""CPU reference for the local sidecar's vision weights, independent of the converted tensor names."""
import argparse
import json
from pathlib import Path
import struct
import sys
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gguf_reader import GGUFFile
from model_sections import _dequantize

ap=argparse.ArgumentParser()
ap.add_argument('--sidecar',type=Path,required=True)
ap.add_argument('--out',type=Path,required=True)
a=ap.parse_args()
a.out.mkdir(exist_ok=True,parents=True)
torch.set_num_threads(8)
g=GGUFFile(a.sidecar)
lookup={t.name:t for t in g.tensors}
def weight(name,bf=False):
    t=lookup[name]
    raw=np.memmap(a.sidecar,dtype=np.uint8,mode='r',offset=g.data_start+t.offset,shape=(t.expected_bytes(),))
    values=_dequantize(raw,t.type_name).reshape(tuple(reversed(t.shape))).copy()
    v=torch.from_numpy(values)
    return v.bfloat16().float() if bf else v

def rounded(x): return x.bfloat16().float()
def norm(x,w): return rounded(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)*w)

# Aligned 56x42 raster exercises padding of the 3x3 merger while avoiding image-resize differences.
im=Image.new('RGB',(56,42),(235,235,235))
draw=ImageDraw.Draw(im)
draw.rectangle((0,0,27,41),fill=(210,30,20))
draw.rectangle((28,0,55,41),fill=(10,70,220))
im.save(a.out/'reference-small.png')
arr=np.array(im).transpose(2,0,1).reshape(3,3,14,4,14).transpose(1,3,0,2,4).reshape(12,588)
x=rounded(torch.from_numpy(arr.astype(np.float32))/127.5-1)
with torch.inference_mode():
    x=F.linear(x,weight('vision.patch_embed.proj.weight'),weight('vision.patch_embed.proj.bias'))
    gx,gy=4,3
    positions=torch.arange(gx*gy)
    exponent=torch.arange(16)/16
    freq=torch.pow(torch.tensor(10000.),-exponent)
    theta=torch.cat(((positions//gx)[:,None]*freq,(positions%gx)[:,None]*freq),dim=1)
    sin,cos=theta.sin()[:,None,:],theta.cos()[:,None,:]
    for l in range(32):
        p=f'vision.blocks.{l}.'
        qkv=F.linear(norm(x,weight(p+'norm1.weight')),weight(p+'attn.wqkv.weight',True),weight(p+'attn.wqkv.bias'))
        q,k,v=qkv.view(-1,3,16,64).unbind(1)
        def rotate(z): return torch.cat((z[:,:,:32]*cos-z[:,:,32:]*sin,z[:,:,:32]*sin+z[:,:,32:]*cos),dim=-1)
        q,k=rotate(q),rotate(k)
        attn=torch.softmax(torch.einsum('ihd,jhd->hij',q,k)/8,dim=-1)
        output=torch.einsum('hij,jhd->ihd',attn,v).reshape(-1,1024)
        x=x+F.linear(rounded(output),weight(p+'attn.wo.weight',True),weight(p+'attn.wo.bias'))
        gu=F.linear(norm(x,weight(p+'norm2.weight')),weight(p+'mlp.w1.weight',True))
        gate,up=gu.chunk(2,dim=-1)
        x=x+F.linear(rounded(F.silu(gate)*up),weight(p+'mlp.w2.weight',True))
    # The final vision norm remains FP32 until the spatial merger rounds it.
    x=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)*weight('vision.norm.weight')
    grid=F.pad(x.view(gy,gx,1024),(0,0,0,2,0,0))
    merged=rounded(grid.view(1,3,2,3,1024).permute(0,2,4,1,3).reshape(2,9216))
    h=F.linear(merged,weight('aligner.w1.weight',True),weight('aligner.w1.bias'))
    y=F.linear(rounded(F.gelu(h,approximate='none')),weight('aligner.w2.weight',True),weight('aligner.w2.bias'))
    span=torch.cat((weight('image_start')[None,:],y,weight('image_newline')[None,:],weight('image_end')[None,:]))
    with (a.out/'vision-reference.bin').open('wb') as f:
        f.write(struct.pack('<ii',len(span),5120))
        span.numpy().astype('<f4').tofile(f)
    print(f'CPU vision reference: {len(span)} x 5120, all finite={bool(torch.isfinite(span).all())}',flush=True)
# A readable image for the subsequent actual image request.
im=Image.new('RGB',(560,420),'white');draw=ImageDraw.Draw(im)
draw.rectangle((40,100,245,330),fill=(220,30,20))
draw.ellipse((315,120,515,320),fill=(20,60,230))
draw.text((60,35),'RED SQUARE      BLUE CIRCLE',fill='black',font_size=28)
im.save(a.out/'shapes.png')
