"""The equation of the 2 sounds in the form c^4-(ck^2+(f+(1-f)nu^2)cl^2)c^2+f ck^2 cl^2=0, where nu=d log(n l)/d log n, tested on the line"""
from line import *
s,k,V,c0,cp,w=onset(1.); print('   s/s_c   c2       sqrt(f)cl  c_kappa  c1       cl       f        nu    errors: equation, period')
z=None; kk=k
for x in (.01,.03,.1,.2,.3,.45,.6,.8,1.):
    U=Soft(s*(1+x)); c=best(1.,U,k=kk,z0=z); z,kk=c.p,c.k; h=1e-4; l=[2*np.pi/best(1+i*h,U,k=kk,z0=z).k for i in (-1,1)]; nu=1+(np.log(l[1])-np.log(l[0]))/(2*h); nu2=1-c.n*c.B/c.D; cl=np.sqrt(c.D/c.nn)
    e=[y**4-(c.ck**2+(c.f_s+(1-c.f_s)*nu2**2)*cl**2)*y**2+c.f_s*c.ck**2*cl**2 for y in (c.c1,c.c2)]
    print('%7.3f %8.5f %8.5f %8.5f %8.5f %8.5f %8.5f %8.5f %9.1e %9.1e'%(1+x,c.c2,np.sqrt(c.f_s)*cl,c.ck,c.c1,cl,c.f_s,nu2,max(map(abs,e)),nu-nu2))
