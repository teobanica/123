"""Bogoliubov spectrum of the uniform gas in the tube when the scattering length decreases to a_c, and the sound speed c_0 above a_c"""
from birth import *
import json
n=1500; g,k=critical(n/micron,90.857,1.3696); ac=g.a/bohr; out={'ac':ac,'k0':k*micron}
P=np.r_[np.linspace(.05,1.1,8),np.linspace(1.16,1.6,23),np.linspace(1.67,2.2,8)]
for d in (3.,.6,0.):
    h=Gas(n/micron,ac+d,u=g.u); out['w%g'%d]=[]
    for p in P:
        h.conv={}; e=h.lam(p); out['w%g'%d].append([p*micron,h.omega(p)*150 if abs(p-k)>1e-3 else 0.])
    print(d,[round(x[1],1) for x in out['w%g'%d]],flush=True)
out['c0']=[]
for d in (0,.25,.5,.75,1.,1.5,2.): h=Gas(n/micron,ac+d,u=g.u); out['c0'].append([ac+d,h.sound()*speed])
print(out['c0']); json.dump(out,open('data/spectrum.json','w'))
