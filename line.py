"""Crystals of a gas on a line, hbar=m=1. The interaction is given by its Fourier transform U(p) and 2 derivatives, and the local term by F(n)=(2/5) gam n^(5/2).
The state is R(x)=rho(k x) with period 2 pi/k and mean of R^2 equal to n."""
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import eigh
J=12; M=64; th=2*np.pi*np.arange(M)/M; j=np.arange(-J,J+1); E=np.exp(1j*np.outer(th,j))       # Fourier modes -J..J
class Soft:                       # the interaction used in the pictures: U(p)=s(1-b t e^(1-t)), with t=p^2/4
    def __init__(s,st,b=1.5): s.s,s.b=st,b
    def __call__(s,p,d=0):
        t=p*p/4; e=np.exp(1-t)
        if d==0: return s.s*(1-s.b*t*e)
        if d==1: return -s.s*s.b*(p/2)*(1-t)*e
        return -s.s*s.b*e*((1-t)/2-(p*p/4)*(2-t))
class Rational:                   # an interaction with G(p)=(p^2-1)^2/(2(p^2+2)) (1+10p^2/(1+p^2)^2)+a for n=1: the birth is continuous for a crystal of fixed density, but c_+^2<0
    def __init__(s,a): s.s,P=a,np.polynomial.Polynomial; x=P([0,0,1]); N,D=(x-1)**2*((1+x)**2+10*x)-x*(x+2)*(1+x)**2,2*(x+2)*(1+x)**2; s.r=[(N,D)]; [s.r.append((n.deriv()*d-n*d.deriv(),d*d)) for n,d in (s.r[0],)]; n,d=s.r[1]; s.r.append((n.deriv()*d-n*d.deriv(),d*d))
    def __call__(s,p,d=0): n,m=s.r[d]; return n(p)/m(p)/2+(s.s/2 if d==0 else 0)
class Crystal:
    def __init__(s,n,k,U,gam=0,z0=None,amp=.3):
        s.n,s.k,s.U,s.gam=n,k,U,gam; f=np.arange(J+1); w=np.r_[1,np.full(J,.5)]; C=np.cos(np.outer(th,f)); u=U(f*k)
        p=np.r_[np.sqrt(n),amp*np.sqrt(n),np.zeros(J-1)] if z0 is None else z0*np.sqrt(n/(w@z0**2)); mu=n*u[0]+gam*n**1.5
        proj=lambda g:(C.T@g)/M/w
        for it in range(60):
            R=C@p; W=C@(u*proj(R*R))+gam*np.abs(R)**3; r=np.r_[.5*(f*k)**2*p+proj((W-mu)*R),(w@p**2-n)/2]
            Jm=np.zeros((J+2,J+2)); Jm[:-1,:-1]=np.diag(.5*(f*k)**2)+np.array([proj((W-mu)*C[:,i]+R*(C@(u*proj(2*R*C[:,i])))+3*gam*np.abs(R)**3*C[:,i]) for i in f]).T
            if np.abs(r).max()<1e-13: break
            Jm[:-1,-1]=-p; Jm[-1,:-1]=w*p; d=np.linalg.solve(Jm,-r); st=min(1,.5*np.sqrt(n)/np.abs(d[:-1]).max()); p=p+st*d[:-1]; mu+=st*d[-1]
        s.p,s.mu,s.res=p,mu,np.abs(r).max(); s.R=C@p; s.d=proj(s.R**2)*w; s.f=f; s.w=w; s.C=C; s.proj=proj; s.W=C@(u*proj(s.R**2))+gam*np.abs(s.R)**3
        s.eta=abs(p[1])/2/np.sqrt(n); s.Jm=Jm[:-1,:-1]
        s.e=(w*.5*(f*k)**2*p**2).sum()+.5*(u*s.d**2/w).sum()+.4*gam*np.mean(np.abs(s.R)**5)
        s.ek=(w*f*f*k*p**2).sum()+.5*(f*U(f*k,1)*s.d**2/w).sum()
    def numbers(s):               # A, B, D, the normal density and the 2 speeds
        f,w,k,U=s.f,s.w,s.k,s.U; ip=lambda a,b:(w*a*b).sum()
        Nk=k*f*f*s.p+s.proj(s.R*(s.C@(f*U(f*k,1)*s.d/w))); x=np.linalg.solve(s.Jm,np.c_[s.p,Nk])
        nmu=2*ip(s.p,x[:,0]); nk=-2*ip(s.p,x[:,1]); okk=(w*f*f*s.p**2).sum()+.5*(f*f*U(f*k,2)*s.d**2/w).sum()-2*ip(Nk,x[:,1])
        s.A=1/nmu; s.B=k*nk/nmu; s.D=k*k*(okk+nk*nk/nmu); s.f_s=1/np.mean(s.R**2)/np.mean(1/s.R**2); s.nn=s.n*(1-s.f_s)
        t=s.n*s.A-2*s.B+s.D/s.nn; q=s.f_s/(1-s.f_s)*(s.A*s.D-s.B**2); r=np.sqrt(t*t/4-q); s.c1,s.c2,s.ck=[np.sign(z)*np.sqrt(abs(z)) for z in (t/2+r,t/2-r,s.n*(s.A-s.B**2/s.D))]; return s
    def bands(s,q,m=4):           # the lowest Bogoliubov frequencies at the wave number q
        four=lambda g:(E.conj().T@(g[:,None]*E))/M; R=four(s.R); L=np.diag(.5*(j*s.k+q)**2)+four(s.W-s.mu); Q=L+2*R@np.diag(s.U(np.abs(j*s.k+q)))@R.conj().T+3*s.gam*four(np.abs(s.R)**3)
        e,v=eigh((L+L.conj().T)/2); h=(v*np.sqrt(np.maximum(e,0)))@v.conj().T; X=h@Q@h; return np.sqrt(np.maximum(eigh((X+X.conj().T)/2,eigvals_only=True)[:m],0))
def best(n,U,gam=0,k=1.7,z0=None,amp=.3):     # the crystal with the best period
    g=lambda k:Crystal(n,k,U,gam,z0,amp).ek; h=.02
    while g(k-h)*g(k+h)>0 and h<.5: h*=1.5
    k=brentq(g,k-h,k+h,xtol=1e-13); return Crystal(n,k,U,gam,z0,amp).numbers()
def G(p,n,U,gam=0): return p*p/2+2*n*(U(p)+1.5*gam*np.sqrt(n))
def roton(n,U,gam=0,k=1.7):
    from scipy.optimize import minimize_scalar
    return minimize_scalar(lambda p:G(p,n,U,gam),bounds=(k-.6,k+.6),method='bounded',options=dict(xatol=1e-12)).x
def onset(n,b=1.5,gam=0):         # critical strength, k0, V, c0, c+, beta
    s=brentq(lambda s:G(roton(n,Soft(s,b),gam),n,Soft(s,b),gam),.05/n,60/n,xtol=1e-15); U=Soft(s,b); k=roton(n,U,gam); g2=G(2*k,n,U,gam); phi=2*.75*gam*n**1.5
    w=k*k+g2/2+2*phi-(g2-3*k*k+2*phi)**2/2/g2*1.0 if gam==0 else k*k+g2/2+3*gam*n**1.5-3*gam*n**1.5*.5-(g2-3*k*k+3*gam*n**1.5)**2/2/g2
    V=k/2*np.sqrt(1+2*n*U(k,2)); c0=np.sqrt(n*(U(0.)+1.5*gam*np.sqrt(n))); Gn=2*(U(k)+1.5*gam*np.sqrt(n))+1.5*gam*np.sqrt(n); jump=2*n*n*Gn**2/w; return s,k,V,c0,np.sqrt(c0**2-jump),w
if __name__=='__main__':
    s,k,V,c0,cp,w=onset(1.); print('s_c=%.6f k0=%.6f V=%.6f c0=%.6f c+=%.6f beta=%.6f'%(s,k,V,c0,cp,w)); g2=G(2*k,1,Soft(s)); print('formula for F=0: beta=%.6f, c+=%.6f'%(k*k*(4-9*k*k/2/g2),np.sqrt(c0**2-k*k*g2/(8*g2-9*k*k))))
    z=None; kk=k+.02
    for x in (.3,.2,.1,.05,.02,.01,.005,.002,.001):
        c=best(1.,Soft(s*(1+x)),k=kk,z0=z); z,kk=c.p,c.k; q=1e-3; b=c.bands(q)
        print('x=%.3f k=%.5f eta=%.5f 1-f=%.5f c1=%.5f c2=%.5f ck=%.5f | bands/q at q=.001: %.5f %.5f gap %.5f, gap/eta %.5f'%(x,c.k,c.eta,1-c.f_s,c.c1,c.c2,c.ck,b[0]/q,b[1]/q,b[2],b[2]/c.eta))
    print('limit of gap/eta: k0 sqrt(beta) = %.5f'%(k*np.sqrt(w)))
    print('with the local term: gamma, s_c, k0, beta, c0, V, c+ | the 2 speeds of the crystals with s/s_c=1.002 and 1.004, extrapolated to s=s_c')
    for gam in (0.,.3,1.,2.):
        s,k,V,c0,cp,w=onset(1.,1.5,gam); c,d=best(1.,Soft(s*1.002),gam,k=k,amp=.05),best(1.,Soft(s*1.004),gam,k=k,amp=.07)
        print('%.1f %.5f %.5f %.4f %.5f %.5f %.5f | %.5f %.5f'%(gam,s,k,w,c0,V,cp,2*c.c1-d.c1,2*c.c2-d.c2))
    x=brentq(lambda x:3*x-onset(1.,1.5,x)[1]**2,.5,3.); print('no jump at gamma=%.5f'%x)
    U=Rational(0.); g2=G(2.,1.,U); w=4-4.5/g2; print('the second interaction: G(0)=%.4f G(1)=%.1e G(2)=%.4f beta=%.5f c_+^2=%.5f'%(G(0.,1.,U),G(1.,1.,U),g2,w,.125-.5/w))
    for x in (.004,.002,.001):
        c=best(1.,Rational(-x),k=1.,amp=2*np.sqrt(x/w)); z=c.n*(c.A-c.B**2/c.D); print('a=-%.3f k=%.5f eta=%.5f, squared speed given by the compressibility: %.5f'%(x,c.k,c.eta,z))
