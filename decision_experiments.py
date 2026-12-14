"""Additional certificate, benchmark, and MILP experiments for the second revision."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import comb, sqrt
from time import perf_counter
import csv
import json

import numpy as np
from mpmath import iv
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits

from reproduce import (HERE, OUT, Model, original, ensemble_model, karate, objective, design, incidence,
                       as_interval, interval_objective, bounds, endpoints, label, classical_baselines)

STRENGTHS = ('0.0005','0.001','0.002','0.004','0.008','0.012','0.016','0.022','0.03','0.04',
             '0.05','0.065','0.08','0.10','0.13','0.16','0.2','0.3')


def csv_save(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def interval_terms(model, eta, t):
    m=len(model.edges)
    step=as_interval(eta)
    f=lambda s:interval_objective(model,step,t,s)
    f0=f(())
    cs=[f((i,))-f0 for i in range(m)]
    ps={(i,j):f((i,j))-f0-cs[i]-cs[j] for i,j in combinations(range(m),2)}
    return f0,cs,ps


def q_interval(selection, cs, ps):
    return sum((cs[i] for i in selection),iv.mpf(0))+sum((ps[t] for t in combinations(selection,2)),iv.mpf(0))


def enumerate_candidates(model, eta,t,k):
    m=len(model.edges)
    training, feasible, train_bits,bits,pair_bits=design(m,k)
    calc=objective(model,eta,t)
    f=calc(bits);obs=calc(train_bits)
    cs=obs[1:m+1]-obs[0]
    ps=np.array([obs[l]-obs[0]-cs[i]-cs[j] for l,(i,j) in enumerate(training[m+1:],m+1)])
    q=bits@cs+pair_bits@ps+obs[0]
    return feasible,f,q,bits,pair_bits,cs


def certification(model, eta,t,k, family, base_scale=None, interval_terms_cache=None):
    feasible,f,q,bits,_,single=enumerate_candidates(model,eta,t,k)
    linear_index=int((bits@single).argmin())
    qi=int(q.argmin()); cand=feasible[qi]
    old_box=bounds(model,eta,t,k,budgeted=False)[1]
    scalar,box=bounds(model,eta,t,k,budgeted=True)
    ft,cs,ps=interval_terms_cache if interval_terms_cache is not None else interval_terms(model,eta,t)
    cq=q_interval(cand,cs,ps)
    D=box/comb(k,3)
    margins=[None]*4
    for other in feasible:
        if other==cand: continue
        gap=q_interval(other,cs,ps)-cq
        shared=len(set(other)&set(cand))
        radius=(2*(comb(k,3)-comb(shared,3))*D).b
        tests=(gap-2*scalar,gap-2*old_box,gap-2*box,gap-radius)
        margins=[val.a if before is None else min(before,val.a) for before,val in zip(margins,tests)]
    flags=[int(v>0) for v in margins]
    if any(flags): assert f[qi]-f.min()<1e-12
    baseline=float(ft.mid)
    a0=max(sum(abs(v) for v in row) for row in model.a)
    out=dict(family=family,scale=base_scale,T=t,k=k,eta=eta,a_upper=float(a0+k*Fraction(eta)),
             scalar=flags[0],old_box=flags[1],budget_box=flags[2],overlap=flags[3],
             min_scalar_margin=float(margins[0]),min_old_box_margin=float(margins[1]),
             min_box_margin=float(margins[2]),min_overlap_margin=float(margins[3]),
             scalar_radius=float(scalar),budget_box_radius=float(box),
             true_gain=baseline-f[qi],true_regret=f[qi]-f.min(),
             linear_regret=f[linear_index]-f.min(),best_set=label(cand))
    witness=dict(case=[family,base_scale,t,k,eta],selection=label(cand),min_margins=[endpoints(v) for v in margins])
    return out,witness


def strength_experiment():
    rows=[]; witnesses=[]
    base=original()
    for scale in ('0.5','1','1.5'):
        model=Model([[Fraction(scale)*v for v in r] for r in base.a],base.x,base.h,base.weights,base.edges)
        for t,eta in product((1,3,6),STRENGTHS):
            coefs=interval_terms(model,eta,t)
            for k in (3,4,5):
                row,w=certification(model,eta,t,k,'anchor',scale,coefs)
                rows.append(row);witnesses.append(w)
    for eta in ('0.001','0.05','0.3'):
        row,w=certification(karate(),eta,4,3,'karate',None)
        rows.append(row);witnesses.append(w)
    for t,k,eta in ((3,3,'0.001'),(3,3,'0.05'),(3,3,'0.3')):
        mixed=Model(base.a,base.x,base.h,base.weights,base.edges,(1,-1,1,-1,1,-1))
        row,w=certification(mixed,eta,t,k,'signed',None)
        rows.append(row);witnesses.append(w)
    csv_save(OUT/'strength_sweep.csv',rows)
    (OUT/'decision_margins.json').write_text(json.dumps(witnesses,indent=2)+'\n')


def q_local(q, feasible,bits,start,k):
    j=start
    while True:
        neighbors=np.flatnonzero(bits@bits[j]==k-1)
        best=neighbors[q[neighbors].argmin()]
        if q[best]>=q[j]-1e-14:
            return j
        j=int(best)


def wilson(hits,n):
    z=1.95996398454;p=hits/n
    c=(p+z*z/(2*n))/(1+z*z/n)
    d=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0,c-d),min(1,c+d)


def comparisons():
    generator=np.random.default_rng(20261206)
    random=np.random.default_rng(31609)
    rows=[]
    for replicate in range(24):
        network=ensemble_model(generator)
        for m,eta in product((8,12,16),('0.001','0.05','0.3')):
            k=4;t=4
            model=Model(network.a,network.x,network.h,network.weights,network.edges[:m])
            feasible,f,q,bits,pair_bits,cs=enumerate_candidates(model,eta,t,k)
            design_matrix=np.column_stack((bits,pair_bits))
            budget=2+m+comb(m,2)
            ib=int((bits@cs).argmin())
            iq=int(q.argmin())
            drawn=random.permutation(len(f))[:budget]
            randvalue=f[drawn].min()
            idx=drawn[:-1]
            x_train=design_matrix[idx]
            y=f[idx]
            centered=x_train-x_train.mean(axis=0)
            p=centered.shape[1]
            coef=np.linalg.solve(centered.T@centered+1e-6*np.eye(p),centered.T@(y-y.mean()))
            pred=int((design_matrix@coef).argmin())
            ridgevalue=min(float(f[pred]),float(y.min()))
            ic=q_local(q,feasible,bits,ib,k)
            calc=objective(model,eta,t)
            greedy,swap,gcalls,scalls=classical_baselines(calc,m,k)
            providers={'anchored':(f[iq],budget),'linear':(f[ib],m+2),
                       'random':(randvalue,budget),'regression':(ridgevalue,len(idx)+int(pred not in idx)),
                       'Q_swap':(f[ic],budget),'F_greedy':(greedy,gcalls),'F_swap':(swap,scalls)}
            for method,(value,calls) in providers.items():
                regret=float(value-f.min())
                rows.append(dict(replicate=replicate,m=m,eta=eta,method=method,budget=budget,
                                 evaluations=calls,regret=regret,hit=int(regret<1e-12)))
    csv_save(OUT/'matched_budgets.csv',rows)
    groups=defaultdict(list)
    for row in rows:groups[row['m'],row['eta'],row['method']].append(row)
    summary=[]
    for (m,eta,method),subset in groups.items():
        hits=sum(x['hit'] for x in subset);lo,hi=wilson(hits,len(subset))
        summary.append(dict(m=m,eta=eta,method=method,n=len(subset),hits=hits,wilson_low=lo,wilson_high=hi,
                            median_regret=np.median([x['regret'] for x in subset]),max_regret=max(x['regret'] for x in subset),
                            median_evaluations=np.median([x['evaluations'] for x in subset])))
    csv_save(OUT/'matched_summary.csv',summary)


def milp_surrogate(cs, ps, k, excluded=None):
    m=len(cs);pairs=list(ps);n=m+len(pairs)
    rows=[];cols=[];vals=[];lower=[];upper=[]
    def add(items,lo,hi):
        index=len(lower)
        for col,v in items:
            rows.append(index);cols.append(col);vals.append(v)
        lower.append(lo);upper.append(hi)
    add([(i,1) for i in range(m)],k,k)
    for j,(e,f) in enumerate(pairs,m):
        add([(j,1),(e,-1)],-np.inf,0)
        add([(j,1),(f,-1)],-np.inf,0)
        add([(e,1),(f,1),(j,-1)],-np.inf,1)
    if excluded is not None:
        add([(i,1) for i in excluded],-np.inf,k-1)
    cc=coo_matrix((vals,(rows,cols)),shape=(len(lower),n)).tocsc()
    costs=np.array([float(v.mid) for v in cs+list(ps.values())])
    scale=1/max(abs(costs))
    start=perf_counter()
    result=milp(costs*scale,integrality=np.r_[np.ones(m),np.zeros(n-m)],bounds=Bounds(0,1),
                constraints=LinearConstraint(cc,lower,upper),options={'time_limit':45,'mip_rel_gap':0.0})
    elapsed=perf_counter()-start
    if result.x is None: raise RuntimeError(result.message)
    chosen=tuple(int(i) for i in np.flatnonzero(result.x[:m]>.5))
    assert len(chosen)==k and chosen!=excluded
    return chosen,dict(status=result.status,seconds=elapsed,nodes=result.mip_node_count,
                         primal=result.fun/scale,dual=result.mip_dual_bound/scale,relative_gap=result.mip_gap)


def relaxed_lower(cs, ps, k, incumbent):
    """Partition competitor coverage by omitted incumbent index, allowing overlap."""
    m=len(cs);ap=[]
    for excluded in incumbent:
        allowed=[i for i in range(m) if i!=excluded]
        adjusted=[]
        for i in allowed:
            incident=sorted(min(iv.mpf(0),ps[tuple(sorted((i,j)))].a) for j in allowed if j!=i)
            adjusted.append((cs[i].a+sum(incident[:k-1])/2).a)
        ap.append(sum(sorted(adjusted)[:k]).a)
    return min(ap),ap


def large_case(eta):
    rng=np.random.default_rng(118300)
    g=16;k=8;t=3;m=48
    a=[[Fraction(0) for j in range(g)] for i in range(g)]
    for i in range(g):
        a[i][i]=Fraction(int(rng.integers(68,114)),100)
    for i,j in combinations(range(g),2):
        if (i<8)==(j<8) and rng.random()<.55:
            a[i][j]=a[j][i]=Fraction(int(rng.integers(8,27)),100)
    x=[Fraction(int(rng.integers(22,95))*(1 if i<8 else -1),100) for i in range(g)]
    h=[Fraction(int(rng.integers(-16,17)),100) for i in range(g)]
    cross=tuple(product(range(8),range(8,16)))
    edges=tuple(cross[i] for i in rng.permutation(64)[:m])
    model=Model(a,x,h,[Fraction(1,g)]*g,edges)
    tic=perf_counter();f0,cs,ps=interval_terms(model,eta,t);build=perf_counter()-tic
    candidate,first=milp_surrogate(cs,ps,k)
    rival,second=milp_surrogate(cs,ps,k,candidate)
    qhat=q_interval(candidate,cs,ps)
    competitor_upper=q_interval(rival,cs,ps).b
    tic=perf_counter()
    lb,branch_bounds=relaxed_lower(cs,ps,k,candidate)
    radius=bounds(model,eta,t,k,True)[1]
    margin=(lb-qhat.b-2*radius).a
    validation=perf_counter()-tic
    exact_gain=f0-interval_objective(model,as_interval(eta),t,candidate)
    out=dict(m=m,k=k,T=t,eta=eta,feasible=comb(m,k),model_evaluations=1+m+comb(m,2),candidate=label(candidate),
             rival=label(rival),first=first,second=second,interval_build_seconds=build,
             verifier_seconds=validation,lower_gap=float((lb-qhat.b).a),upper_gap=float((competitor_upper-qhat.a).b),
             box_radius_upper=float(radius),decision_margin_lower=float(margin),gain=float(exact_gain.mid),
             independently_certified=bool(margin>0),proof=dict(competitor_lower=endpoints(lb),candidate=endpoints(qhat),
             box=endpoints(radius),margin=endpoints(margin),branch_lowers=[endpoints(v) for v in branch_bounds]))
    (OUT/f'large_milp_{eta}.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Large-instance certificate:',out['independently_certified'],'lower margin',out['decision_margin_lower'])


def diagnostics():
    base=original()
    h=base.h.copy()
    h[0]=Fraction(-46,100)
    model=Model(base.a,base.x,h,base.weights,base.edges)
    eta='0.03';t=1;k=3
    row,witness=certification(model,eta,t,k,'near_tie')
    feasible,f,q,bits,_,single=enumerate_candidates(model,eta,t,k)
    a=feasible[q.argmin()]
    b=feasible[(bits@single).argmin()]
    f0,cs,ps=interval_terms(model,eta,t)
    auditable_linear=lambda selection:sum((cs[i] for i in selection),iv.mpf(0))
    linear_margin=min((auditable_linear(s)-auditable_linear(b)).a for s in feasible if s!=b)
    fa=interval_objective(model,as_interval(eta),t,a)
    fb=interval_objective(model,as_interval(eta),t,b)
    assert row['budget_box'] and linear_margin>0 and (fb-fa).a>0
    signed=Model(base.a,base.x,base.h,base.weights,base.edges,(1,-1,1,-1,1,-1))
    step=as_interval('0.05')
    backlash=interval_objective(signed,step,3,(1,))-interval_objective(signed,step,3,())
    assert backlash.a>0
    network=ensemble_model(np.random.default_rng(20261206))
    old=bounds(network,'0.3',4,3,budgeted=False)[1]
    new=bounds(network,'0.3',4,3,budgeted=True)[1]
    report=dict(near_tie=row,proof=witness,singleton_set=label(b),singleton_margin_lower=endpoints(linear_margin),
                singleton_loss=endpoints(fb-fa),true_gain=endpoints(f0-fa),
                backlash_candidate_2=endpoints(backlash),top_k_example=[endpoints(old),endpoints(new)])
    (OUT/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')


def plot_strength():
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    with (OUT/'strength_sweep.csv').open() as f:
        records = {(r['scale'],int(r['T']),int(r['k']),r['eta']):r
                   for r in csv.DictReader(f) if r['family']=='anchor'}
    fig, axes=plt.subplots(1,3,sharey=True,figsize=(9.6,3.6),layout='constrained')
    cmap=ListedColormap(['#eff1f3','#88b6df','#1b628d','#b54424'])
    norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4)
    y_values=list(product((1,3,6),(3,4,5)))
    strengths=np.array([float(s) for s in STRENGTHS])
    borders=np.sqrt(strengths[:-1]*strengths[1:])
    borders=np.r_[strengths[0]**2/borders[0],borders,strengths[-1]**2/borders[-1]]
    for scale,a0,ax in zip(('0.5','1','1.5'),('1.1','2.2','3.3'),axes):
        data=[]
        for t,k in y_values:
            row=[]
            for strength in STRENGTHS:
                cell=records[scale,t,k,strength]
                row.append(2 if int(cell['scalar']) else 1 if int(cell['budget_box']) else
                           3 if int(cell['overlap']) else 0)
            data.append(row)
        ax.pcolormesh(borders,np.arange(len(y_values)+1),data,cmap=cmap,norm=norm,
                      edgecolors='white',linewidth=.25,shading='flat')
        ax.set_xscale('log');ax.set_xticks([.001,.01,.1],labels=['0.001','0.01','0.1'])
        ax.tick_params(axis='x',which='minor',bottom=False)
        ax.set_yticks(np.arange(len(y_values))+.5,[f'{t}, {k}' for t,k in y_values])
        ax.set_ylim(len(y_values),0);ax.set_xlabel('Intervention strength')
        ax.set_title(r'$a_0='+a0+'$')
    axes[0].set_ylabel(r'Horizon and budget $(T,k)$')
    fig.legend(handles=[Patch(facecolor=cmap(i),label=l) for i,l in enumerate(
        ['Inconclusive','Box test','Scalar test','Overlap test only'])],
        loc='outside lower center',ncol=4,frameon=False)
    fig.savefig(HERE/'strength_grid.pdf')
    plt.close(fig)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        comparisons()
        strength_experiment()
        for eta in ('0.0002','0.0008'):
            large_case(eta)
        diagnostics()
        plot_strength()
