"""The first variation of the 2 squared speeds when a decreases below a_c, from 2 weak crystals and from the formula of Section 6, and the density where the slow sound changes its direction"""
from crystal import *
def slope(n,a,k,h=.004,**kw):    # derivatives of c_1^2 and c_2^2 with respect to a_c-a, in (mm/s)^2 per Bohr radius
    b=birth(n,a,k,**kw); g0=b['g']; w=g0.lam(b['k'],True)[1]; p=None; y=[]
    for d in (h,2*h):
        if p is not None: p=p*np.sqrt(2)**np.arange(len(p))[:,None]
        c=best(Gas(g0.n,b['a']-d,u=g0.u,**kw),b['k'],p=p,eta=np.sqrt(b['la']*d/b['w4']),w=w,J=4); p=c.p.copy(); y.append((c.z1,c.z2,c.zk,c.f*c.D/c.nn,1-g0.n*c.B/c.D))
    y=np.array(y); x,v=b['cp2'],b['V']**2; y0=np.r_[max(x,v),min(x,v),x,v,2*y[0][4]-y[1][4]]; s=(4*(y[0]-y0)-(y[1]-y0))/(2*h); m,M=min(x,v),max(x,v)
    s=np.r_[s[:2],s[2 if x<v else 3]-m/(M-m)*8*b['tau']*b['la']/b['w4']*y0[4]**2*v]*speed**2
    print('n=%8.2f a_c=%8.4f V=%.4f c_+=%.4f nu=%7.4f | derivatives of c_1^2 and c_2^2: %9.3f %9.3f, formula for c_2^2 %9.3f'%(n,b['a'],b['V']*speed,b['cp']*speed,y0[4],*s),flush=True); return b,s
if __name__=='__main__':
    kw=dict(N=(16,24),L=(5.5,9.)); a,k=87.911,1.3064
    for n in (970,985,1000,1010,1020,1035,1100,1300,1500):
        b,s=slope(n,a,k,**kw); a,k=b['a'],b['k']
    n1,n2=1000.,1005.; a,k=88.173,1.3201; f1=slope(n1,a,k,**kw)[1][1]
    for _ in range(4):
        f2=slope(n2,a,k,**kw)[1][1]; n1,f1,n2=n2,f2,n2-f2*(n2-n1)/(f2-f1)
        if abs(n2-n1)<.05: break
    print('the slow sound changes its direction at n=%.2f'%n2)
