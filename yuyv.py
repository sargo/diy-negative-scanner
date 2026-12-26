"""Reading raw YUYV 4:2:2 frames from a UVC camera (v4l2-ctl --stream-to) and conversion to RGB (no clipping)."""
import numpy as np
def frames(path,w,h):
    n=w*h*2; a=np.memmap(path,dtype=np.uint8,mode='r')
    k=len(a)//n
    return a[:k*n].reshape(k,h,w*2)
def planes(f):
    """f: (h, 2w) uint8 -> Y (h,w), U,V (h,w/2) as float32"""
    Y=f[:,0::2].astype(np.float32); U=f[:,1::4].astype(np.float32); V=f[:,3::4].astype(np.float32)
    return Y,U,V
def upsample_chroma(C):
    """chroma sampled at even pixels -> full width (linear interpolation, centred on the even pixel)"""
    h,w2=C.shape; out=np.empty((h,w2*2),np.float32); out[:,0::2]=C
    out[:,1:-1:2]=(C[:,:-1]+C[:,1:])/2; out[:,-1]=C[:,-1]; return out
def to_rgb(Y,U,V,full_range=True):
    """BT.601; result on a 0..255 scale (float, out-of-range values kept)"""
    if U.shape[1]*2==Y.shape[1]: U=upsample_chroma(U); V=upsample_chroma(V)    # 4:2:2 chroma -> full width
    U=U-128; V=V-128
    if full_range: y=Y; ku=1.0
    else: y=(Y-16)*255/219; ku=255/224
    R=y+1.402*ku*V; G=y-0.344136*ku*U-0.714136*ku*V; B=y+1.772*ku*U
    return np.stack([R,G,B],-1)
