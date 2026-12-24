"""Uniform dipolar gas in a tube: Gross-Pitaevskii equation with the term of quantum fluctuations.
Units hbar=m=omega=1, where omega is the transverse frequency. The dipoles point along the second transverse axis.
Functions which are even in the 2 transverse variables, on a grid of midpoints, with the cosine transform as basis."""
import numpy as np
from scipy.linalg import eigh, solve, inv
from scipy.special import j1
hbar,u0,a0=1.054571817e-34,1.66053906660e-27,5.29177210903e-11
m164=163.929181*u0; omega=2*np.pi*150; length=np.sqrt(hbar/m164/omega); micron=1e-6/length; bohr=a0/length; speed=length*omega*1e3   # mm/s
def cosines(n,N,L):          # N cosines on [0,L N/n], orthonormal on N midpoints, at the first n midpoints
    j=np.arange(N)[:,None]; c=np.cos(np.pi*j*(np.arange(n)+.5)/N)*np.sqrt(2/N); c[0]/=np.sqrt(2); return c,np.pi*np.arange(N)/(L*N/n)
def gamma(a,add):            # the coefficient of the quantum fluctuations; the integrand is 0 or imaginary before t0
    e=add/a; t0=np.sqrt(max(0,(1-1/e)/3)); x,w=np.polynomial.legendre.leggauss(200); y=(x+1)/2; y,w=y**2,w*y      # t=t0+(1-t0)y^2
    t=t0+(1-t0)*y; return 128*np.sqrt(np.pi)/3*a**2.5*(1-t0)*(w*np.maximum(1+e*(3*t*t-1),0)**2.5).sum()
class Gas:
    def __init__(s,n,a,add=130.8,N=(24,36),L=(6.,10.),fluct=1.,u=None):
        s.n,s.a,s.add,s.N,s.L=n,a*bohr,add*bohr,N,L; s.fluct=fluct
        s.gam=fluct*gamma(s.a,s.add)
        h=[L[i]/N[i] for i in (0,1)]; s.dV=4*h[0]*h[1]          # the 4 quadrants
        y=[(np.arange(N[i])+.5)*h[i] for i in (0,1)]; s.Y=np.meshgrid(*y,indexing='ij')
        (c1,k1),(c2,k2)=[cosines(N[i],N[i],L[i]) for i in (0,1)]; s.C=np.kron(c1,c2); s.K=[z.ravel() for z in np.meshgrid(k1,k2,indexing='ij')]
        s.R=1.05*2*np.hypot(*L)*.72; s.A,s.B,s.K0=s.pad(2)
        s.T=(s.C.T*((s.K[0]**2+s.K[1]**2)/2))@s.C; s.V=((s.Y[0]**2+s.Y[1]**2)/2).ravel(); s.conv={}
        s.solve(u)
    def pad(s,P):            # products of cosines on a box P times as large
        r=[cosines(s.N[i],P*s.N[i],s.L[i]) for i in (0,1)]; return [np.einsum('ai,aj->aij',c,c).reshape(len(c),-1) for c,_ in r]+[np.meshgrid(r[0][1],r[1][1],indexing='ij')]
    def U(s,p):              # matrix of the interaction at the wave number p along the tube
        if p not in s.conv:
            A,B,K0=s.A,s.B,s.K0; N1,N2=s.N
            if p==0:         # quadrupole kernel cut at the distance R
                r=K0[0]**2+K0[1]**2; r[0,0]=1; q=np.sqrt(r)*s.R; k=.5+1.5*(K0[1]**2-K0[0]**2)/r*(1-2*j1(q)/q); k[0,0]=.5
            else:            # for long waves the box must be larger than 1/p
                if p*s.L[0]<6: A,B,K0=s.pad(int(np.ceil(14/p/s.L[0])))
                k=3*K0[1]**2/(p*p+K0[0]**2+K0[1]**2)-1
            U=(A.T@(4*np.pi*(s.a+s.add*k))@B).reshape(N1,N1,N2,N2).transpose(0,2,1,3).reshape(N1*N2,N1*N2); s.conv[p]=(U+U.T)/2
        return s.conv[p]
    def solve(s,u):
        if u is None: u=np.exp(-s.Y[0]**2/6-s.Y[1]**2/14).ravel()
        u=u*np.sqrt(s.n/(u@u*s.dV)); U0=s.U(0); mu=None
        P=inv(np.eye(len(u))+.012*(s.T+np.diag(s.V)))
        for it in range(5000):         # gradient flow, then Newton's method with the constraint
            f=U0@(u*u)+s.gam*np.abs(u)**3; Hu=s.T@u+(s.V+f)*u; mu=Hu@u/(u@u); r=Hu-mu*u; err=np.abs(r).max()/np.abs(u).max()
            if err<1e-10: break
            if err>.05: u=P@(u-.012*(f-mu)*u); u*=np.sqrt(s.n/(u@u*s.dV)); continue
            H=s.T+np.diag(s.V+f)
            J=H-mu*np.eye(len(u))+2*u[:,None]*U0*u+np.diag(3*s.gam*np.abs(u)**3); A=np.block([[J,-u[:,None]],[-u[None],np.zeros((1,1))]])
            d=solve(A,np.r_[-r,0]); u=u+d[:-1]; u*=np.sqrt(s.n/(u@u*s.dV))
        s.u,s.mu,s.err=u,mu,err; s.L0=s.T+np.diag(s.V+U0@(u*u)+s.gam*u**3-mu); s.L0=(s.L0+s.L0.T)/2
    def Lp(s,p): return s.L0+p*p/2*np.eye(len(s.u))
    def Mp(s,p): return s.Lp(p)+2*s.u[:,None]*s.U(p)*s.u+np.diag(3*s.gam*s.u**3)
    def lam(s,p,vec=False):
        e,v=eigh(s.Mp(p),subset_by_index=[0,0]); v=v[:,0]*np.sign(v[:,0].sum())*np.sqrt(s.n/s.dV); return (e[0],v) if vec else e[0]
    def dot(s,f,g): return f@g*s.dV
    def sound(s): return np.sqrt(s.n/(2*s.dot(s.u,solve(s.Mp(0),s.u))))
    def omega(s,p):          # lowest Bogoliubov frequency
        L=s.Lp(p); e,v=eigh(L); h=(v*np.sqrt(np.maximum(e,0)))@v.T; return np.sqrt(eigh(h@s.Mp(p)@h,eigvals_only=True,subset_by_index=[0,0])[0])
if __name__=='__main__':
    import time
    t=time.time(); g=Gas(2500/micron,92.32); print('length %.4f micron, unit of speed %.4f mm/s'%(1/micron,speed)); print('mu',g.mu,'err',g.err,time.time()-t)
    r=lambda f:(np.sqrt((g.Y[0].ravel()**2*f).sum()/f.sum()),np.sqrt((g.Y[1].ravel()**2*f).sum()/f.sum())); print('widths',r(g.u**2),'edge',g.u.reshape(g.N)[-1].max()/g.u.max(),g.u.reshape(g.N)[:,-1].max()/g.u.max())
    print('sound',g.sound()*speed,'mm/s')
    for p in np.arange(1.,2.4,.1): print('%.2f %.5f'%(p,g.lam(p)))
