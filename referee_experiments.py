"""Interval tests for one-step, support-aware certification and the structured case."""
from dataclasses import replace
from itertools import combinations, product
from math import comb
import csv
import json

import numpy as np
from mpmath import iv
from threadpoolctl import threadpool_limits

from decision_experiments import (HERE, OUT, csv_save, enumerate_candidates,
                                  interval_terms, q_interval)
from reproduce import (as_interval, bounds, endpoints, ensemble_model, incidence,
                       interval_objective, interval_tanh, label, objective)

iv.dps = 50
ZERO = iv.mpf(0)


def one_step_radii(model, eta, *, allow_singleton_prefix=False):
    """Bound each third difference at the empty prefix, or also any disjoint singleton."""
    x0 = list(map(as_interval, model.x))
    weights = list(map(as_interval, model.weights))
    field = [as_interval(h)+sum(as_interval(a)*x for a, x in zip(row, x0))
             for row, h in zip(model.a, model.h)]
    changes = [{i: eta*x0[j], j: eta*x0[i]} for i, j in model.edges]
    covariance = [[(w if i == j else ZERO)-w*b for j,b in enumerate(weights)]
                  for i,w in enumerate(weights)]
    # Per row, pre-sort possible prefix shifts. The top available entry
    # outside the current triple gives the exact endpoint hull for one prefix.
    prefixes = []
    if allow_singleton_prefix:
        for i in range(len(x0)):
            entries = [(j, shift[i]) for j, shift in enumerate(changes) if i in shift]
            prefixes.append((sorted(entries, key=lambda item: item[1].a),
                             sorted(entries, key=lambda item: item[1].b, reverse=True)))
    radius = {}
    for triple in combinations(range(len(changes)),3):
        terms = [changes[j] for j in triple]
        y = []
        for i, baseline in enumerate(field):
            shift = [d[i] for d in terms if i in d]
            lo = (baseline+sum(min(ZERO,v.a) for v in shift)).a
            hi = (baseline+sum(max(ZERO,v.b) for v in shift)).b
            if allow_singleton_prefix:
                lows, highs = prefixes[i]
                prefix_lower = next((v.a for j, v in lows if j not in triple), ZERO)
                prefix_upper = next((v.b for j, v in highs if j not in triple), ZERO)
                lo = (lo + min(ZERO, prefix_lower)).a
                hi = (hi + max(ZERO, prefix_upper)).b
            y.append(interval_tanh(iv.mpf([lo,hi])))
        state = [(x+v)/2 for x,v in zip(x0,y)]
        deriv = {}
        for order in (1,2,3):
            for subset in combinations(range(3),order):
                support=set.intersection(*(set(terms[j]) for j in subset))
                result={}
                for i in sorted(support):
                    v=y[i]
                    a=1-v**2
                    activation=(a,-2*v*a,(6*v**2-2)*a)[order-1]
                    for j in subset:
                        activation *= terms[j][i]
                    result[i]=activation/2
                deriv[subset]=result
        def cov(left,right):
            return sum((a*covariance[i][j]*b for i,a in left.items() for j,b in right.items()),ZERO)
        triple_mixed=cov(dict(enumerate(state)),deriv[(0,1,2)])
        for i in range(3):
            triple_mixed += cov(deriv[(i,)],deriv[tuple(j for j in range(3) if i!=j)])
        radius[triple]=abs(2*triple_mixed).b
    return radius


def greedy_model(model, eta):
    evaluate=objective(model,eta,1)
    m=len(model.edges)
    queried=set()
    chosen=()
    for _ in range(3):
        options=sorted(tuple(sorted((*chosen,i))) for i in range(m) if i not in chosen)
        scores=evaluate(incidence(options,m))
        queried.update(options)
        chosen=options[int(scores.argmin())]
    return chosen, queried


def study():
    rng=np.random.default_rng(42026)
    trials=[]
    audits=[]
    for draw in range(32):
        model=ensemble_model(rng)
        model=replace(model,edges=model.edges[:10])
        for power in ('0.025','0.075','0.15'):
            step=as_interval(power)
            options,f,q,bits,_,cs_float=enumerate_candidates(model,power,1,3)
            quad=options[q.argmin()]
            singleton=options[(bits@cs_float).argmin()]
            greedy,greedy_queries=greedy_model(model,power)
            f0,cs,ps=interval_terms(model,power,1)
            qi={s:q_interval(s,cs,ps)+f0 for s in options}
            common=bounds(model,power,1,3,True)[1]
            radius=one_step_radii(model,step)
            assert np.all(abs(f-q) <= np.array([float(radius[s]) for s in options])+2e-12)
            uniform_margin=min((qi[s]-qi[quad]-2*common).a for s in options if s!=quad)
            specific_margin=min((qi[s]-qi[quad]-radius[s]-radius[quad]).a for s in options if s!=quad)
            measured=lambda s:interval_objective(model,step,1,s)
            lin_better_gap=ZERO
            if quad!=singleton and specific_margin>0:
                lin_better_gap=measured(singleton)-measured(quad)
            # Verification of a proposed heuristic set. Full-model scores are used
            # at the incumbent and at most four weakest competing lower bounds.
            incumbent=measured(greedy)
            rivals=sorted(((qi[s]-radius[s]).a,s) for s in options if s!=greedy)
            lower=dict((s,v) for v,s in rivals)
            before = int(min(lower.values()) > incumbent.b)
            checked=[]
            for prior,s in rivals:
                if prior>incumbent.b or len(checked)==4:
                    break
                lower[s]=max(prior,measured(s).a)
                checked.append(s)
            greedy_margin=(min(lower.values())-incumbent.b).a
            choice_value=f[options.index(quad)]
            true_regret=choice_value-f.min()
            # Full anchored degree three for an independent numerical k=4 comparison.
            residual=dict(zip(options,f-q))
            four,f4,q4,*_=enumerate_candidates(model,power,1,4)
            q3=q4+np.array([sum(residual[t] for t in combinations(s,3)) for s in four])
            measured_inputs={s for size in range(3) for s in combinations(range(10),size)}
            distinct=len(measured_inputs|greedy_queries|{greedy}|set(checked))
            trials.append(dict(graph=draw,eta=power,uniform_pass=int(uniform_margin>0),
                               triple_pass=int(specific_margin>0),differ=int(quad!=singleton),
                               certified_improvement=int(lin_better_gap.a>0),
                               true_gain=float(f0.mid)-choice_value,regret_q=true_regret,
                               greedy_before=before,greedy_pass=int(greedy_margin>0),greedy_full_regret=f[options.index(greedy)]-f.min(),
                               greedy_calls=len(greedy_queries),verified_distinct_inputs=distinct,
                               competitor_checks=len(checked),
                               cubic_q2_regret=f4[q4.argmin()]-f4.min(),cubic_q3_regret=f4[q3.argmin()]-f4.min(),
                               cubic_q2_residual=max(abs(f4-q4)),cubic_q3_residual=max(abs(f4-q3)),
                               radius_uniform=float(common),radius_triple_max=float(max(radius.values()))))
            audits.append(dict(graph=draw,eta=power,quadratic=label(quad),singleton=label(singleton),
                               greedy=label(greedy),checks=[label(s) for s in checked],
                               uniform_margin=endpoints(uniform_margin),triple_margin=endpoints(specific_margin),
                               greedy_margin=endpoints(greedy_margin),singleton_loss=endpoints(lin_better_gap)))
    csv_save(OUT/'one_step_ensemble.csv',trials)
    (OUT/'one_step_audit.json').write_text(json.dumps(audits,indent=2)+'\n')


def structured():
    """48 directed disjoint pairs. Evaluate nine exact count classes."""
    eta=as_interval('0.7'); n=96; k=8
    # Each pair has baseline terminal opinions (tanh(h),-tanh(h)).
    h_a=as_interval('-0.65'); h_b=as_interval('-0.5')
    u_a=interval_tanh(h_a);u_b=interval_tanh(h_b)
    s_a=interval_tanh(h_a+eta*as_interval('0.35'))-u_a
    s_b=interval_tanh(h_b+eta)-u_b
    def change(j):
        total=(k-j)*s_a+j*s_b
        return ((k-j)*(2*u_a*s_a+s_a**2)+j*(2*u_b*s_b+s_b**2))/n-(total/n)**2
    bounds_j=[change(j) for j in range(k+1)]
    best=bounds_j[-1]
    gap=(min(v.a for v in bounds_j[:-1])-best.b).a
    singleton_a=(2*u_a*s_a+s_a**2)/n-(s_a/n)**2
    singleton_b=(2*u_b*s_b+s_b**2)/n-(s_b/n)**2
    assert gap>0 and singleton_a.b<singleton_b.a
    result=dict(feasible=comb(48,8),all_type_b_gain=endpoints(-best),
                gap_lower=endpoints(gap),singleton_loss=endpoints(bounds_j[0]-best),
                baseline=endpoints((40*u_a**2+8*u_b**2)/48),
                count_classes=[endpoints(v) for v in bounds_j])
    (OUT/'structured_case.json').write_text(json.dumps(result,indent=2)+'\n')


def gap_plot():
    import matplotlib.pyplot as plt
    rows=[]
    from reproduce import original
    base=original()
    with (OUT/'strength_sweep.csv').open() as f:
        for saved in csv.DictReader(f):
            if saved['family']!='anchor' or saved['k']!='3' or saved['T'] not in ('1','3'):
                continue
            from fractions import Fraction
            model=replace(base,a=[[Fraction(saved['scale'])*v for v in row] for row in base.a])
            options,_,q,*_=enumerate_candidates(model,saved['eta'],int(saved['T']),3)
            idx=int(q.argmin())
            _,cs,ps=interval_terms(model,saved['eta'],int(saved['T']))
            gap=min((q_interval(s,cs,ps)-q_interval(options[idx],cs,ps)).a
                    for s in options if s!=options[idx])
            local=bounds(model,saved['eta'],int(saved['T']),3,True)[1]
            rows.append(dict(T=saved['T'],scale=saved['scale'],eta=saved['eta'],
                             gap_lower=float(gap),twice_box_upper=float((2*local).b)))
    csv_save(OUT/'gap_radius_grid.csv',rows)
    fig,axs=plt.subplots(2,3,figsize=(10,5.1),sharex=True,sharey=True,layout='constrained')
    for (i,t),(j,a) in product(enumerate(('1','3')),enumerate(('0.5','1','1.5'))):
        sub=[r for r in rows if r['T']==t and r['scale']==a]
        x=[float(r['eta']) for r in sub]
        y=np.array([r['gap_lower'] for r in sub])
        axs[i,j].loglog(x,np.where(y>0,y,np.nan),'.-',color='#136796',label='Surrogate gap lower bound')
        axs[i,j].loglog(x,[r['twice_box_upper'] for r in sub],color='#a23e32',label='Twice the box radius')
        axs[i,j].set_title(f'T = {t}, baseline norm = {2.2*float(a):g}',fontsize=9)
        if i==1: axs[i,j].set_xlabel('Intervention strength')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
    fig.savefig(HERE/'gap_radius_grid.pdf')
    plt.close(fig)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        study()
        structured()
        gap_plot()
