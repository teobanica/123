"""Coordinates of the pictures, from the files written by the other programs"""
import json
from branches import *
P=lambda L:' '.join('(%.4f,%.4f)'%tuple(x) for x in L); D={}; rd=lambda f:json.load(open('data/'+f))
s=rd('spectrum.json'); k0=s['k0']
for d in ('3','0.6','0'):
    c=[x for x in s['w'+d] if x[0]<3.2]
    if d=='0': c=[x for x in c if abs(x[0]-k0)>.03]; i=sum(x[0]<k0 for x in c); c=c[:i]+[[k0,0]]+c[i:]
    D['spec'+d]=P([[0,0]]+c)
t=rd('speeds1500.json'); D['c0']=P(s['c0']); D['one']=P([[90.8571,.9773]]+[[x[0],x[5]] for x in t]); D['two']=P([[90.8571,.6744]]+[[x[0],x[6]] for x in t])
t=[x for x in rd('speeds2500.json') if x[0]>88.2]
D['oc1'],D['oc2'],D['ock'],D['ocf']=P([[92.3232,1.2031]]+[[x[0],x[5]] for x in t]),P([[92.3232,.7183]]+[[x[0],x[6]] for x in t]),P([[92.3232,1.2031]]+[[x[0],x[7]] for x in t]),P([[92.3232,.7183]]+[[x[0],np.sqrt(x[3])*x[8]] for x in t])
t=[x for x in rd('speeds970.json') if x[0]>85.8]; D['none']=P([[87.911,.6350]]+[[x[0],x[5]] for x in t]); D['ntwo']=P([[87.911,.1518]]+[[x[0],x[6]] for x in t]); D['nck']=P([[87.911,.1518]]+[[x[0],x[7]] for x in t])
t=rd('table.json'); D['ac']=P([[.966,87.876]]+[[x[0]/1000,x[1]] for x in t if 966<x[0]<4478]+[[4.478,91.596]]); D['acA']=P([[x[0]/1000,x[1]] for x in t if x[0]<=800]+[[.809,86.162]]); D['acB']=P([[.809,86.162]]+[[x[0]/1000,x[1]] for x in t if 800<x[0]<966]+[[.966,87.876]]); D['acC']=P([[4.478,91.596],[4.5,91.578],[4.517,91.564]]); D['acD']=P([[4.517,91.564]]+[[x[0]/1000,x[1]] for x in t if x[0]>4517])
D['V']=P([x[0]/1000,x[5]] for x in t if 966<x[0]<4478); D['bc0']=P([x[0]/1000,x[6]] for x in t if 966<x[0]<4478); D['cp']=P([[.966,0]]+[[x[0]/1000,np.sqrt(x[7])] for x in t if 966<x[0]<4478]+[[4.478,0]])
b=rd('branches.json'); q=np.linspace(0,.11,45); y=np.array([law(x,b['V'],b['c0'],b['cp'],b['D']) for x in q]); h=lambda x:x*150
for i,n in enumerate(('law1','law2','law3')): D[n]=P(zip(q*micron,h(y[:,i])))
D['dots']=' '.join('(%.4f,%.3f)'%(x[0]*micron,h(z)) for x in b['out'] for z in x[1:4]); D['line0']=P([[0,0],[.11*micron,h(.11*b['c0'])]])
kw=dict(N=(16,24),L=(5.5,9.)); b=birth(1500,90.857,1.3696,**kw); g0,k=b['g'],b['k']; w=g0.lam(k,True)[1]; p=None; x=np.linspace(-1.5,1.5,121); o=0
for da in (.1,.4,1.,2.,4.):
    if p is not None: p=p*np.sqrt(da/o)**np.arange(len(p))[:,None]
    c=best(Gas(g0.n,b['a']-da,u=g0.u,**kw),k,p=p,eta=np.sqrt(b['la']*da/b['w4']),w=w,J=8); p,k,o=c.p.copy(),c.k,da; m=c.d.sum(1)*g0.dV/g0.n; m[1:]*=np.sqrt(2)
    if da in (.1,1.,4.): D['prof%g'%da]=P(zip(x,sum(m[j]*np.cos(2*np.pi*j*x) for j in range(len(m)))))
json.dump(D,open('data/figures.json','w')); print({k:len(v) for k,v in D.items()})
