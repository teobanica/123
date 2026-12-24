"""The table of Section 10 and the coordinates of the pictures with the density as variable"""
from birth import *
import json
def scan(ns,a,k):
    out=[]; o=None
    for n in ns:
        if o: a=o['a']+o['ac1']*(n-o['n'])
        c=birth(n,a,k,N=(28,42),L=(6.,10.)); k=c['k']; o=c; out.append([n,c['a'],2*np.pi/k/micron,c['tau'],c['w4'],c['V']*speed,c['c0']*speed,c['cp2']*speed**2,8*c['tau']*c['la']/c['w4'],c['k']*np.sqrt(c['la']/c['tau'])*150])
        print('%5d a_c=%8.4f l=%.4f tau=%.4f beta=%8.4f V=%.4f c0=%.4f c+^2=%8.4f  loss of f per Bohr radius %.4f, gap %.2f Hz at 1 Bohr radius'%(tuple(out[-1][:7])+(out[-1][7],)+tuple(out[-1][8:])),flush=True)
    return out
if __name__=='__main__':
    up=scan([2500,2600,2700,2846,3000,3200,3500,3700,3850,4000,4100,4200,4300,4400,4450,4470,4500,4600,4800],92.323,1.4277)
    dn=scan([2500,2400,2250,2100,2000,1900,1750,1600,1500,1400,1300,1200,1100,1050,1000,980,970,950,900,850,800,750,700],92.323,1.4277); json.dump(dn[::-1]+up[1:],open('data/table.json','w'))
