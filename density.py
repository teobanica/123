"""The special densities of the critical curve: zeros of beta, of c_+^2, of da_c/dn, and of c_+ - V"""
from birth import *
def root(f,n1,n2,a,k):           # secant method along the critical curve
    def val(n,a,k): c=birth(n,a,k,N=(28,42),L=(6.,10.)); return c,f(c)
    c1,f1=val(n1,a,k); c2,f2=val(n2,c1['a']+c1['ac1']*(n2-n1),c1['k'])
    for _ in range(9):
        n=n2-f2*(n2-n1)/(f2-f1); c1,f1,n1=c2,f2,n2; c2,f2=val(n,c1['a']+c1['ac1']*(n-n1),c1['k']); n2=n
        if abs(n2-n1)<.005: break
    return c2
def show(t,c): print('%-12s n=%8.2f a_c=%8.4f period=%7.4f tau=%.4f beta=%8.4f V=%.4f c0=%.4f beta c+^2=%8.4f'%(t,c['n'],c['a'],2*np.pi/c['k']/micron,c['tau'],c['w4'],c['V']*speed,c['c0']*speed,c['w4']*c['cp2']*speed**2),flush=True)
if __name__=='__main__':
    show('top',root(lambda c:c['ac1'],2800,2850,92.384,1.44))
    show('beta=0 low',root(lambda c:c['w4'],820,810,86.3,1.295))
    show('c+=0 low',root(lambda c:c['w4']*c['cp2'],950,940,87.7,1.313))
    show('c+=V low',root(lambda c:c['w4']*(c['cp2']-c['V']**2),1100,1080,88.9,1.332))
    show('beta=0 high',root(lambda c:c['w4'],4500,4515,91.578,1.489))
    show('c+=0 high',root(lambda c:c['w4']*c['cp2'],4460,4480,91.6,1.488))
    show('c+=V high',root(lambda c:c['w4']*(c['cp2']-c['V']**2),4400,4420,91.65,1.487))
