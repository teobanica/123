"""Birth of the crystal in a tube: the roton point (a_c,k_0), and the constants tau, beta, V, c_0, c_+. All derivatives in n and a are exact derivatives of the discrete equations."""
from transverse import *
def jet(g,p,h=.004):             # lambda and its first 2 derivatives in p, with 5 points
    l=np.array([g.lam(p+j*h) for j in (-2,-1,0,1,2)]); return l[2],l@np.array([1,-8,0,8,-1])/12/h,l@np.array([-1,16,-30,16,-1])/12/h/h
def slopes(g,k,w):               # derivatives of lambda at fixed k, in the density and in the scattering length (oscillator units)
    u,gam=g.u,g.gam; M0=g.Mp(0); x=solve(M0,u); A0=1/(2*g.dot(u,x)); e=1e-4*g.a; dg=(gamma(g.a+e,g.add)-gamma(g.a-e,g.add))/2/e*g.fluct; U0,Uk=g.U(0),g.U(k)
    def dl(v,dmu,da):            # u changes by v, mu by dmu, a by da
        dW=2*U0@(u*v)+3*gam*u*u*v-dmu+da*(4*np.pi*u*u+dg*u**3); q=2*g.dot(w*w,dW)/2+4*g.dot(v*w,Uk@(u*w))+9*gam*g.dot(u*u*v,w*w)+da*(8*np.pi*g.dot(u*w,u*w)+3*dg*g.dot(u**3,w*w)); return q/g.n
    r=(4*np.pi*u*u+dg*u**3)*u; y=solve(M0,r); mua=g.dot(u,y)/g.dot(u,x); return dl(A0*x,A0,0.),dl(mua*x-y,mua,1.)
def critical(n,a,p,tol=1e-10,**kw):          # Newton's method for lambda=lambda'=0
    u=None
    for it in range(15):
        g=Gas(n,a,u=u,**kw); u=g.u; l,d1,d2=jet(g,p); s=-d1/d2; p+=np.clip(s,-.1,.1)
        if abs(s)<1e-7 and abs(l)<tol: break
        _,w=g.lam(p,True); a-=(l-d1*d1/2/d2)/slopes(g,p,w)[1]/bohr
    return g,p
def constants(g,k):
    w=g.lam(k,True)[1]; u=g.u; gam=g.gam; L=g.Lp(k); tau=k*k/2*g.dot(w,solve(L,w))/g.n; d2=jet(g,k,.02)[2]; V=k*np.sqrt(d2/4/tau)
    F2,F3u,F4u3=1.5*gam*u,.75*gam,-.375*gam      # F'', u F''', u^3 F''''
    W=lambda p,f:g.U(p)@f+F2*f
    s1=4*w*W(k,u*w)+4*F3u*u*u*w*w; h0=2*u*W(0,w*w)+s1; h2=2*u*W(2*k,w*w)+s1
    M0=g.Mp(0); x=solve(M0,np.c_[h0,u]); kap=(g.n-g.dot(u,x[:,0]))/g.dot(u,x[:,1]); z=-(x[:,0]+kap*x[:,1])
    w4=2*g.dot(w*w,W(0,w*w))+g.dot(w*w,W(2*k,w*w))+12*g.dot(F3u*u,w**4)+4*g.dot(F4u3*u,w**4)+g.dot(z,M0@z)+2*g.dot(h0,z)-.5*g.dot(h2,solve(g.Mp(2*k),h2))
    c0=np.sqrt(g.n/(2*g.dot(u,x[:,1]))); ln,la=slopes(g,k,w); return dict(tau=tau,V=V,w4=w4/g.n,c0=c0,lkk=d2,ln=ln,la=la*bohr)
def birth(n,a,p,**kw):           # n in atoms per micron, a in Bohr radii; w4 is beta, cp2 is c_+^2
    g,k=critical(n/micron,a,p,**kw); c=constants(g,k); N=g.n
    c.update(g=g,n=n,a=g.a/bohr,k=k,ac1=-c['ln']/c['la']/micron,jump=2*N*N*c['ln']**2/c['w4']); c['cp2']=c['c0']**2-c['jump']; c['cp']=np.sqrt(max(c['cp2'],0)); return c
if __name__=='__main__':         # convergence with the grid
    print('     n   grid      a_c      k0(1/mu)  tau     beta      V      c0   c_+^2 (mm/s, squared)   da_c/dn')
    for n,a,p in ((900,87.2274,1.3068),(1500,90.857,1.3696),(2500,92.323,1.4277),(4490,91.5867,1.4885)):
        for N in ((16,24),(24,36),(28,42),(32,48),(36,54)):
            c=birth(n,a,p,N=N,L=(5.5,9.) if N==(16,24) else (6.,10.)); print('%6d %8s %9.5f %8.5f %7.5f %8.5f %7.5f %7.5f %9.5f %10.3e'%(n,N,c['a'],c['k']*micron,c['tau'],c['w4'],c['V']*speed,c['c0']*speed,c['cp2']*speed**2,c['ac1']),flush=True)
