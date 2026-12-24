"""Lowest eigenvalue of M_p on functions with other symmetries in the 2 transverse variables, at the birth of the crystal"""
from birth import *
def basis(n,N,L,odd):
    if not odd: return cosines(n,N,L)
    j=np.arange(1,N+1)[:,None]; s=np.sin(np.pi*j*(np.arange(n)+.5)/N)*np.sqrt(2/N); s[-1]/=np.sqrt(2); return s,np.pi*j[:,0]/(L*N/n)
def lowest(g,p,odd):
    N,L=g.N,g.L; r=[basis(N[i],N[i],L[i],odd[i]) for i in (0,1)]; C=np.kron(r[0][0],r[1][0]); K=[z.ravel() for z in np.meshgrid(r[0][1],r[1][1],indexing='ij')]; T=(C.T*((K[0]**2+K[1]**2)/2))@C
    r=[basis(N[i],2*N[i],L[i],odd[i]) for i in (0,1)]; A,B=[np.einsum('ai,aj->aij',c,c).reshape(len(c),-1) for c,_ in r]; K=np.meshgrid(r[0][1],r[1][1],indexing='ij'); k=4*np.pi*(g.a+g.add*(3*K[1]**2/(p*p+K[0]**2+K[1]**2)-1))
    U=(A.T@k@B).reshape(N[0],N[0],N[1],N[1]).transpose(0,2,1,3).reshape(N[0]*N[1],-1); L0=g.L0-g.T+T+p*p/2*np.eye(len(g.u))
    return eigh(L0+2*g.u[:,None]*U*g.u+np.diag(3*g.gam*g.u**3),eigvals_only=True,subset_by_index=[0,0])[0]
if __name__=='__main__':
    for n,a,k in ((1000,88.173,1.3203),(1500,90.857,1.3696),(2500,92.323,1.4277),(3500,92.225,1.464),(4400,91.658,1.487)):
        g,k=critical(n/micron,a,k,N=(20,30))
        print(n,'k0 %.4f'%k,*['odd in %s: min %.4f'%(t,min(lowest(g,p,o) for p in np.r_[np.arange(.1,3.2,.1),k])) for t,o in (('y1',(1,0)),('y2',(0,1)),('both',(1,1)))],'even, min of lambda for |p-k0|>.3: %.4f'%min(g.lam(p) for p in np.arange(.1,3.2,.1) if abs(p-k)>.3),'even, second eigenvalue at k0: %.4f'%eigh(g.Mp(k),eigvals_only=True,subset_by_index=[0,1])[1],'even at 2k0: %.4f'%g.lam(2*k),flush=True)
