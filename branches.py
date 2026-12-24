"""The 3 lowest branches of the Bogoliubov spectrum of a weak crystal in the tube, against the law of 3 branches"""
from crystal import *
def law(q,V,c0,cp,D):            # frequencies: the crystal sound V q, and the 2 roots of the coupled equation
    s=(c0**2+V**2)*q*q+D*D; p=c0**2*q*q*(V*V*q*q+D*D)-D*D*(c0**2-cp**2)*q*q; r=np.sqrt(s*s/4-p); return np.array([V*q,np.sqrt(s/2-r),np.sqrt(s/2+r)])
def bloch(c,q,J=3,m=3):
    g,k=c.g,c.k; n=c.m; th=2*np.pi*(np.arange(c.Tn)+.5)/c.Tn; f=lambda F,l:np.cos(l*th)@F/c.Tn; j=np.arange(-J,J+1); N=len(j)
    W=[f(c.W,l) for l in range(2*J+1)]; R=[f(c.R,l) for l in range(2*J+1)]; r3=[3*g.gam*f(np.abs(c.R)**3,l) for l in range(2*J+1)]
    L=np.zeros((N*n,N*n)); X=np.zeros((N*n,N*n)); sl=lambda i:slice(i*n,(i+1)*n); U=[g.U(abs(l*k+q)) for l in j]
    for a in range(N):
        for b in range(N):
            l=abs(a-b); L[sl(a),sl(b)]=np.diag(W[l]); X[sl(a),sl(b)]=np.diag(r3[l])+2*sum(R[abs(a-i)][:,None]*U[i]*R[abs(b-i)] for i in range(N) if max(abs(a-i),abs(b-i))<=J+1)
        L[sl(a),sl(a)]+=c.H0+np.eye(n)*((j[a]*k+q)**2/2-c.mu)
    e,v=eigh(L); h=(v*np.sqrt(np.maximum(e,0)))@v.T; z=eigh(h@(L+X)@h,eigvals_only=True,subset_by_index=[0,m-1]); return np.sign(z)*np.sqrt(np.abs(z))      # a negative number is an unstable mode
if __name__=='__main__':
    import sys,json,time
    n,a,k=1500,90.857,1.3696; da=float(sys.argv[1]) if len(sys.argv)>1 else .02; kw=dict(N=(14,20),L=(5.,8.5)); b=birth(n,a,k,**kw); g0=b['g']; w=g0.lam(b['k'],True)[1]
    c=best(Gas(g0.n,b['a']-da,u=g0.u,**kw),b['k'],eta=np.sqrt(b['la']*da/b['w4']),w=w,J=4); D=b['k']*np.sqrt(b['w4']/b['tau'])*c.eta
    print('a_c-a=%.3f eta=%.4f gap from the law %.5f, V=%.4f c0=%.4f c+=%.4f mm/s, c1=%.4f c2=%.4f'%(da,c.eta,D,b['V']*speed,b['c0']*speed,b['cp']*speed,c.c1*speed,c.c2*speed),flush=True); out=[]
    for q in [x*D/np.sqrt(abs(b['c0']**2-b['V']**2)) for x in (.26,.4,.6,.8,1.,1.2,1.4,1.6,1.8)]:       # near the crossing of the branches
        x=bloch(c,q,J=4); y=np.sort(law(q,b['V'],b['c0'],b['cp'],D)); print('q=%.4f'%q,'spectrum',np.round(x,5),'law',np.round(y,5),'slopes mm/s',np.round(x[:2]/q*speed,4),flush=True); out.append([q]+list(map(float,x))+list(map(float,y)))
    json.dump(dict(out=out,D=float(D),V=float(b['V']),c0=float(b['c0']),cp=float(b['cp']),eta=float(c.eta)),open('data/branches.json','w'))
