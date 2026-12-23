"""The tip ends of the junction leads in the boundary-element charge of the one-neighbour cell: their share of the edge strength and of the loss.

Reads data/systems/bem_charge_g1_100.npz; output in tip_ends.txt.  One core, seconds.
Result: the facing tip ends carry about 9 % of the integral of kappa^2 (Palace: 12 %),
and about 7 % of the metal-substrate loss; holding the junction gap omits that, which on these cells roughly cancels what one R overcounts.
"""
import numpy as np, json
from pathlib import Path; P=str(Path(__file__).resolve().parents[1] / 'data' / 'systems') + '/'
d=np.load(P+'bem_charge_g1_100.npz',allow_pickle=True)
x0,x1,y0,y1=[d[k] for k in ('x0','x1','y0','y1')]; reg=d['region']; s=d['density']; Cq=float(d['Cq_fF'])
dx=x1-x0; dy=y1-y0; A=dx*dy; xc=(x0+x1)/2; yc=(y0+y1)/2
e0=8.854e-3; es=11.45*e0; V=1/Cq; r0=0.0128; h=0.1
L=reg=='leads'
# print the tip rows: density along x at the tip (right lead), for each y row
c=np.where(L&(xc>0)&(xc<8))[0]
print('right tip: rows y-centre, columns x-cells', sorted(set(np.round(x0[c],3))))
for yy in sorted(set(np.round(yc[c],3))):
    r=c[np.round(yc[c],3)==yy]; r=r[np.argsort(xc[r])]
    print(f'y={yy:+.3f} dy={dy[r[0]]:.3f}', ' '.join(f'{v:9.5f}' for v in s[r]))
ex=np.isclose(dx,h); ey=np.isclose(dy,h)
# edge-law fit check on the tip end: k from cell 1 and cell 2 (in x), middle rows
print('\nk from 1st and 2nd x-cell at right tip end, by row:')
ktip=[]
for yy in sorted(set(np.round(yc[c],3))):
    r=c[np.round(yc[c],3)==yy]; r=r[np.argsort(xc[r])]
    k1=s[r[0]]*np.sqrt(h)/2; a,b=x0[r[1]]-3,x1[r[1]]-3; k2=s[r[1]]*(b-a)/(2*(np.sqrt(b)-np.sqrt(a)))
    a,b=x0[r[2]]-3,x1[r[2]]-3; k3=s[r[2]]*(b-a)/(2*(np.sqrt(b)-np.sqrt(a)))
    print(f'y={yy:+.3f}  k1={k1:.5f} k2={k2:.5f} k3={k3:.5f}'); ktip.append((dy[r[0]],k1,k2))
ktip=np.array(ktip)
def Xof(k2ds,C=Cq+2.0): return np.pi*k2ds/((e0+es)*V**2*C)
for name,col in (('1st cell',1),('2nd cell',2)):
    I=2*(ktip[:,col]**2*ktip[:,0]).sum()   # two tips (assume mirror)
    print(f'tip ends, kappa from {name}: X_tip = {100*Xof(I):.4f} %/um')
# both tips explicitly from first cells
tipcells=L&ex&(np.isclose(np.abs(x0),3)|np.isclose(np.abs(x1),3))
I=((s[tipcells]*np.sqrt(h)/2)**2*dy[tipcells]).sum(); Xtip=Xof(I); print('both tips, first cells: X_tip %.4f %%/um, n cells %d'%(100*Xtip,tipcells.sum()))
# all edges from first cells (0.1 wide in one direction); corner cells counted once with the longer side rule skipped
kx=(s*np.sqrt(h)/2)**2*dy; ky=(s*np.sqrt(h)/2)**2*dx
allI=kx[ex&~ey].sum()+ky[ey&~ex].sum()
print('all edges from first cells: X = %.4f %%/um  (BEM own X by moving edges, tips moving: 2.0987; Palace all 2.2112, held 1.9417)'%(100*Xof(allI)))
for r_ in np.unique(reg):
    m=reg==r_; print('   ',r_, '%.4f'%(100*Xof(kx[m&ex&~ey].sum()+ky[m&ey&~ex].sum())))
side=L&ey&~ex; print('lead sides X %.4f, tip ends %.4f'%(100*Xof(ky[side].sum()),100*Xtip))
g=json.load(open(P+'../fem/generic_results.json'))['fixed_tip_gap']['g1_100']
print('Palace (X_all-X_held)/X_all = %.3f ; kappa^2 share of tip ends = %.3f of BEM first-cell total, %.3f of BEM own X'%(-g['change'],Xtip/Xof(allI),Xtip/0.020987))
# (1) sigma^2 shares with edge law continued to r0 in the first cells
w=s**2*A
edge1=ex^ey; w[edge1]=(s[edge1]*np.sqrt(h)/2)**2*np.log(h/r0)*np.where(ex[edge1],dy[edge1],dx[edge1])
cc=ex&ey; w[cc]=(s[cc]*np.sqrt(h)/2)**2*np.log(h/r0)*h   # corner cells, crude
tot=w.sum(); raw=(s**2*A)
for nm,m in (('tip ends, |x|<5',L&(np.abs(xc)<5)),('tip ends, |x|<4.444',L&(np.abs(xc)<4.444)),('rest of leads',L&(np.abs(xc)>=5)),('all leads',L),('pads',reg=='pads')):
    print(f'{nm:22s} share of sigma^2 (edge law to r0={r0}): {100*w[m].sum()/tot:6.2f} %   raw cell sum: {100*raw[m].sum()/raw.sum():6.2f} %')
# of the tip region, how much is from the tip-end edge cells vs the side edges there
m=L&(np.abs(xc)<5); print('within tip region: tip-end first cells %.2f %%, side first cells %.2f %%, interior %.2f %% of total'%(100*w[m&ex&~ey].sum()/tot,100*w[m&ey&~ex].sum()/tot,100*w[m&~ex&~ey].sum()/tot), ' corners %.2f'%(100*w[m&cc].sum()/tot))
# implied log for the tip ends: loss share / X share
p_tip=w[L&(np.abs(xc)<5)&ex].sum()/tot
