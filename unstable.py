"""Crystals which are born unstable: the squared speeds near the 2 ends of the interval where beta>0, and a direct computation of the unstable modes from the Bloch spectrum (argument: the density, 900 or 4490)"""
from branches import *
if __name__=='__main__':
    import sys
    n=int(sys.argv[1]) if len(sys.argv)>1 else 900
    a,k,steps,kw={900:(87.2274,1.3068,(.01,.03,.06,.1,.15,.2,.25,.3,.4),dict(N=(16,24),L=(5.5,9.))),4490:(91.586,1.4885,(.0002,.0003,.0005,.001),dict(N=(24,36),L=(6.,10.)))}[n]
    b=birth(n,a,k,**kw); g0=b['g']; w=g0.lam(b['k'],True)[1]; p=None; print('n=%d a_c=%.5f beta=%.4f, limits V^2=%.4f and c_+^2=%.4f (mm/s)^2'%(n,b['a'],b['w4'],(b['V']*speed)**2,b['cp2']*speed**2),flush=True)
    for da in steps:
        if p is not None: p=p*np.sqrt(da/o)**np.arange(len(p))[:,None]
        c=best(Gas(g0.n,b['a']-da,u=g0.u,**kw),b['k'],p=p,eta=np.sqrt(b['la']*da/b['w4']),w=w,J=5 if n<1000 else 4); p,o=c.p.copy(),da; assert c.eta>1e-3
        print('a_c-a=%.5f eta=%.4f f=%.4f, squared speeds: compressibility %.4f, sounds %.4f %.4f'%(da,c.eta,c.f,c.zk*speed**2,c.z1*speed**2,c.z2*speed**2),flush=True)
        if da in (.1,.4):
            for q in (.015,.02,.03,.05,.08,.12,.2,.3): x=bloch(c,q,J=5,m=2); print('    q=%.3f, omega^2/q^2 from the spectrum:'%q,np.round(np.sign(x)*x*x/q/q*speed**2,4),flush=True)
