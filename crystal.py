"""Crystals of a dipolar gas in a tube: ground state with period 2 pi/k, its stiffnesses A, B, D, its superfluid fraction f, and the 2 speeds of sound"""
from birth import *
class Crystal:
    def __init__(s,g,k,J=6,p=None,eta=.1,w=None,tol=1e-9):      # g is a uniform gas, used for the grid, the kernels and the first guess
        s.g,s.k,s.J=g,k,J; m=len(g.u); s.m=m; T=4*J+4; th=2*np.pi*(np.arange(T)+.5)/T; s.E=np.r_[[np.ones(T)],np.sqrt(2)*np.cos(np.outer(np.arange(1,J+1),th))]
        s.F=np.sqrt(2)*np.sin(np.outer(np.arange(1,J+1),th)); s.e2=np.r_[[np.ones(T)],np.sqrt(2)*np.cos(np.outer(np.arange(1,2*J+1),th))]; s.Tn=T; s.l=range(2*J+1)
        if p is None: p=np.zeros((J+1,m)); p[0]=g.u; p[1]=np.sqrt(2)*eta*w
        mu=g.mu; I=np.arange((J+1)*m); H0=g.T+np.diag(g.V); s.H0=H0
        for it in range(60):
            p*=np.sqrt(g.n/(np.sum(p*p)*g.dV)); R=s.E.T@p; d=s.e2@(R*R)/T; Ud=np.array([g.U(l*k)@d[l] for l in s.l]); W=s.e2.T@Ud+g.gam*np.abs(R)**3; s.R,s.d,s.W=R,d,W
            Hp=s.E@(W*R)/T+p@H0+.5*(np.arange(J+1)[:,None]*k)**2*p; mu=np.sum(Hp*p)/np.sum(p*p); r=(Hp-mu*p).ravel(); s.err=np.abs(r).max()/np.abs(p).max()
            if s.err<tol: break
            Mx=s.block(s.E,mu)+s.exchange(s.E); q=p.ravel(); x=solve(Mx,np.c_[-r,q],assume_a='sym'); dl=x[:,0]-x[:,1]*(q@x[:,0])/(q@x[:,1]); st=min(1,.6*np.abs(p[0]).max()/np.abs(dl).max()); p=p+st*dl.reshape(p.shape)
        s.p,s.mu=p,mu; j=np.arange(J+1)[:,None]; s.ek=k*np.sum((j*p)**2)*g.dV+.5*sum(l*d[l]@(s.dU(l,1)@d[l]) for l in s.l if l)*g.dV
        s.eta=np.sqrt(np.sum(p[1]**2)*g.dV/2/g.n); c=d.sum(1)*g.dV*np.r_[1.,np.full(2*J,np.sqrt(2))]; h=np.polynomial.Chebyshev(c); r=h.deriv().roots(); r=np.r_[-1.,r.real[(np.abs(r.imag)<1e-9)&(np.abs(r.real)<1)],1.]; s.contrast=(h(r).max()-h(r).min())/(h(r).max()+h(r).min())   # extrema of the density along the tube
    def dU(s,l,o):               # derivatives of the kernel in p, at p=l k
        g=s.g; p=l*s.k; r=p*p+g.K0[0]**2+g.K0[1]**2; q=3*g.K0[1]**2; k=-2*p*q/r**2 if o==1 else q*(8*p*p/r**3-2/r**2); N1,N2=g.N
        return 4*np.pi*g.add*(g.A.T@k@g.B).reshape(N1,N1,N2,N2).transpose(0,2,1,3).reshape(N1*N2,N1*N2)
    def block(s,E,mu):           # the operator L on the functions sum_i f_i(y) E_i(x)
        n,m=len(E),s.m; sh=1 if n==s.J else 0; X=np.zeros((n*m,n*m)); W=s.W
        for a in range(n):
            for b in range(a,n):
                D=np.diag((E[a]*E[b])@W/s.Tn)
                if a==b: D=D+s.H0+np.eye(m)*(.5*((a+sh)*s.k)**2-mu)
                X[a*m:(a+1)*m,b*m:(b+1)*m]=D
                if a!=b: X[b*m:(b+1)*m,a*m:(a+1)*m]=D.T
        return X
    def exchange(s,E):           # the rest of the operator M
        n,m=len(E),s.m; X=np.zeros((n*m,n*m)); c=np.einsum('at,lt,ty->aly',E,s.e2,s.R)/s.Tn; r3=3*s.g.gam*np.abs(s.R)**3
        for l in s.l:
            U=s.g.U(l*s.k)
            for a in range(n):
                if np.abs(c[a,l]).max()<1e-14: continue
                for b in range(n): X[a*m:(a+1)*m,b*m:(b+1)*m]+=2*c[a,l][:,None]*U*c[b,l]
        for a in range(n):
            for b in range(n): X[np.arange(a*m,(a+1)*m),np.arange(b*m,(b+1)*m)]+=(E[a]*E[b])@r3/s.Tn
        return X
    def numbers(s):
        g,k,J=s.g,s.k,s.J; j=np.arange(J+1)[:,None]; p=s.p; D1=np.array([l*(s.dU(l,1)@s.d[l]) if l else 0*g.u for l in s.l])
        Nk=k*j**2*p+s.E@(s.R*(s.e2.T@D1))/s.Tn; M=s.block(s.E,s.mu)+s.exchange(s.E); x=solve(M,np.c_[p.ravel(),Nk.ravel()],assume_a='sym'); v=g.dV
        nmu=2*p.ravel()@x[:,0]*v; nk=-2*p.ravel()@x[:,1]*v; okk=np.sum((j*p)**2)*v+.5*sum(l*l*s.d[l]@(s.dU(l,2)@s.d[l]) for l in s.l if l)*v-2*Nk.ravel()@x[:,1]*v
        s.A,s.B,s.D=1/nmu,k*nk/nmu,k*k*(okk+nk*nk/nmu); q=(np.arange(1,J+1)[:,None]*k*p[1:]).ravel(); s.nn=2*q@solve(s.block(s.F,s.mu),q,assume_a='sym')*v; s.f=1-s.nn/g.n
        t=g.n*s.A-2*s.B+s.D/s.nn; d=s.f/(1-s.f)*(s.A*s.D-s.B**2); r=np.sqrt(t*t/4-d); s.z1,s.z2,s.zk=t/2+r,t/2-r,g.n*(s.A-s.B**2/s.D); s.c1,s.c2,s.ck=[np.sign(z)*np.sqrt(abs(z)) for z in (s.z1,s.z2,s.zk)]; return s      # a negative number is an unstable mode
def best(g,k,**kw):              # the best period, by the secant method for e_k=0
    c=Crystal(g,k,**kw); kw['p']=c.p; k1,e1=k,c.ek; k=k*1.002
    for _ in range(12):
        g.conv={}; c=Crystal(g,k,**kw); kw['p']=c.p; k2=k-c.ek*(k-k1)/(c.ek-e1); k1,e1=k,c.ek
        if abs(k2-k)<1e-7: break
        k=k2
    return c.numbers()
def follow(n,a,k,steps,**kw):    # the crystals at the distances steps from the critical scattering length
    b=birth(n,a,k,**kw); g0,k=b['g'],b['k']; w=g0.lam(k,True)[1]; p=None; J=np.arange(20)
    print('density %d: a_c=%.4f, period %.4f micron, V=%.4f, c0=%.4f, c+=%.4f mm/s'%(n,b['a'],2*np.pi/k/micron,b['V']*speed,b['c0']*speed,b['cp']*speed),flush=True); out=[]
    for i,da in enumerate(steps):
        eta=np.sqrt(b['la']*da/b['w4'])
        if i: p=p*np.sqrt(da/steps[i-1])**J[:len(p),None]
        g=Gas(g0.n,b['a']-da,u=g0.u,**kw); c=best(g,k,p=p,eta=eta,w=w,J=6 if da<2 else 8) if i==0 or da<2 or len(p)==9 else best(g,k,p=np.r_[p,np.zeros((2,len(w)))],J=8); p,k=c.p.copy(),c.k
        print('a=%.4f period %.4f eta=%.4f f=%.4f contrast=%.4f c1=%.4f c2=%.4f c_kappa=%.4f lattice=%.4f'%(b['a']-da,2*np.pi/k/micron,c.eta,c.f,c.contrast,c.c1*speed,c.c2*speed,c.ck*speed,np.sqrt(c.D/c.nn)*speed),flush=True)
        out.append([b['a']-da,2*np.pi/k/micron,c.eta,c.f,c.contrast]+[x*speed for x in (c.c1,c.c2,c.ck,np.sqrt(c.D/c.nn))])
    return b,out
if __name__=='__main__':
    import sys,json
    n=int(sys.argv[1]) if len(sys.argv)>1 else 2500; a,k={970:(87.911,1.3064),2500:(92.323,1.4277),1500:(90.857,1.3696),1150:(89.264,1.3377),3500:(92.225,1.464)}[n]
    b,out=follow(n,a,k,[.01,.04,.1,.2,.35,.5,.75,1.,1.35,1.7,2.,2.5,3.,3.5,4.],N=(16,24),L=(5.5,9.)); json.dump(out,open('data/speeds%d.json'%n,'w'))
