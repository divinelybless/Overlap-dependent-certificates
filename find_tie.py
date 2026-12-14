from decision_experiments import *
from dataclasses import replace
o=original()
best=[]
for eta,T,k,i in product(('0.008','0.016','0.03','0.05','0.08'),(1,3),(3,4),range(5)):
 for bias in range(-60,61):
  h=o.h.copy();h[i]=Fraction(bias,100)
  model=replace(o,h=h)
  feas,f,q,bits,_,cs=enumerate_candidates(model,eta,T,k)
  a=q.argmin();b=(bits@cs).argmin()
  if f[b]-f[a]<=1e-6 or f[a]-f.min()>1e-12: continue
  gap=sorted(q)[1]-q[a]
  if gap<2*abs(f-q).max(): continue
  r=bounds(model,eta,T,k,True)[1]
  if gap<1.7*float(r):continue
  row,w=certification(model,eta,T,k,'near_tie',None)
  if row['overlap']:
   best.append((row['true_gain'],eta,T,k,i,bias,gap,float(r),row['linear_regret'],label(feas[a]),label(feas[b]),row['budget_box']))
print(*sorted(best,reverse=True)[:18],sep='\n')
