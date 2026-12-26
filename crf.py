"""Camera response function (CRF) from an exposure-time series of a static scene (Debevec-Malik method).
Input: values of averaged frames; result: g(z) = ln(relative exposure)."""
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr
def block_means(Y,b=16):
    h,w=Y.shape; h-=h%b; w-=w%b; return Y[:h,:w].reshape(h//b,b,w//b,b).mean((1,3))
def solve(Z,t,lam=30.0,zmin=16,zmax=235,nodes=None):
    """Z: (blocks, exposures) float values; t: exposure times. Returns nodes z, g(z) (with g(128)=0) and ln E of each block."""
    nodes=np.arange(zmin,zmax+1,1.0) if nodes is None else nodes; K=len(nodes); n,m=Z.shape
    w=lambda z:np.clip(np.minimum(z-zmin,zmax-z)/((zmax-zmin)/2),0,1)
    A=lil_matrix((n*m+K+1,K+n)); b=np.zeros(n*m+K+1); r=0       # sparse least-squares system
    for i in range(n):
        for j in range(m):
            z=Z[i,j]
            if not (zmin+1<z<zmax-1): continue
            wt=w(z); k=np.searchsorted(nodes,z)-1; k=min(max(k,0),K-2); a=(z-nodes[k])/(nodes[k+1]-nodes[k])
            A[r,k]=wt*(1-a); A[r,k+1]=wt*a; A[r,K+i]=-wt; b[r]=wt*np.log(t[j]); r+=1
    k0=np.searchsorted(nodes,128); A[r,k0]=1; r+=1
    for k in range(1,K-1):
        A[r,k-1]=lam; A[r,k]=-2*lam; A[r,k+1]=lam; r+=1
    A=A[:r].tocsr(); b=b[:r]
    x=lsqr(A,b,atol=1e-10,btol=1e-10,iter_lim=20000)[0]
    return nodes,x[:K],x[K:]
