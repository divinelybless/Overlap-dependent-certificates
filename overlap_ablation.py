"""Paired interval ablation of individual and shared-residual bounds."""
from dataclasses import replace
from itertools import combinations
from math import comb
from pathlib import Path
from time import perf_counter
import json
import platform
import sys

import mpmath
import numpy as np
from mpmath import iv
from threadpoolctl import threadpool_limits

from decision_experiments import csv_save, interval_terms, q_interval
from hybrid_benchmark import direct, minimum_margin, STRATA
from referee_experiments import one_step_radii
from reproduce import as_interval, bounds, endpoints, ensemble_model, interval_objective, label

OUT = Path(__file__).resolve().parent / 'results'


def verify(model, eta, horizon, budget, options, method):
    started = perf_counter()
    strength = as_interval(eta)
    anchor, single, pair = interval_terms(model, eta, horizon)
    training = perf_counter() - started
    epsilon = min(bounds(model, eta, horizon, budget, budgeted=True))
    use_triples = horizon == 1 and budget <= 4 and method != 'uniform'
    triples = one_step_radii(model, strength, allow_singleton_prefix=budget == 4) if use_triples else {}
    setup = perf_counter() - started - training
    index = {s: tuple(combinations(s, 3)) for s in options} if use_triples else {}
    radii = {s: min(epsilon, sum(triples[i] for i in index[s]).b) for s in options} if use_triples else dict.fromkeys(options,epsilon)
    q = {s: anchor + q_interval(s, single, pair) for s in options}
    scored = perf_counter() - started - training - setup
    proposal = incumbent = min(options, key=lambda s:q[s].mid)
    lower = {s: (v-radii[s]).a for s,v in q.items()}
    ntri = comb(budget,3)
    gamma = (epsilon/ntri).b

    def relative(reference):
        reference_q = q[reference]
        ref = set(reference)
        for s in options:
            if s == reference:
                continue
            shared = ref.intersection(s)
            radius = min((radii[s]+radii[reference]).b,
                         (2*(ntri-comb(len(shared),3))*gamma).b)
            if use_triples and len(shared) >= 3:
                cancellation = sum(
                    triples[t] for selection in (s,reference) for t in index[selection]
                    if not shared.issuperset(t)).b
                radius = min(radius,cancellation)
            yield s, (q[s]-reference_q-radius).a

    nominal = minimum_margin(lower, proposal, (q[proposal]+radii[proposal]).b)
    if method == 'shared':
        nominal = max(nominal, min(gap for _,gap in relative(proposal)))
    evaluated = {}
    margin = nominal
    if nominal <= 0:
        def evaluate(s):
            v = interval_objective(model, strength, horizon, s)
            evaluated[s] = v
            lower[s] = max(lower[s],v.a)
            return v.b

        upper = evaluate(incumbent)
        while True:
            if method == 'shared':
                for s, gap in relative(incumbent):
                    lower[s] = max(lower[s], (evaluated[incumbent].a+gap).a)
            pending = sorted((value,s) for s,value in lower.items() if s not in evaluated)
            replaced = False
            for value,s in pending:
                if value > upper:
                    break
                rival_upper = evaluate(s)
                if rival_upper < upper:
                    incumbent,upper = s,rival_upper
                    replaced = True
                    break
            if not replaced:
                break
        margin = minimum_margin(lower,incumbent,upper)
    return dict(choice=incumbent,proposal=proposal,nominal=nominal,margin=margin,
                evaluated=list(evaluated),lower=lower,seconds=perf_counter()-started,
                training_seconds=training,setup_seconds=setup,scoring_seconds=scored)


def run():
    iv.dps = 50
    panels = [('core',53219,6,16,4,STRATA),
              ('replication',91271,4,16,4,((3,'0.025'),(3,'0.075'))),
              ('size',91271,4,12,4,((3,'0.025'),(3,'0.075'))),
              ('budget',91271,4,16,3,((3,'0.025'),(3,'0.075')))]
    rows,audits=[],[]
    for panel,seed,graphs,m,k,strata in panels:
        rng=np.random.default_rng(seed)
        options=tuple(combinations(range(m),k))
        for graph in range(graphs):
            generator=ensemble_model(rng)
            model=replace(generator,edges=generator.edges[:m])
            for j,(horizon,eta) in enumerate(strata):
                methods=['direct','uniform','triple','shared'] if horizon==1 else ['direct','uniform','shared']
                offset=(graph+j)%len(methods)
                outcomes={}
                for method in methods[offset:]+methods[:offset]:
                    if method=='direct':
                        ref,margin,dtime,scores=direct(model,as_interval(eta),horizon,options)
                    else:
                        outcomes[method]=verify(model,eta,horizon,k,options,method)
                assert margin > 0
                for method,out in outcomes.items():
                    assert all(value <= scores[s].b for s,value in out['lower'].items())
                    assert not (out['margin']>0) or out['choice']==ref
                    if out['proposal']!=ref:
                        assert (scores[out['proposal']]-scores[ref]).a>0
                    training=1+m+comb(m,2)
                    checks=len(out['evaluated'])
                    rows.append(dict(panel=panel,seed=seed,graph=graph,m=m,k=k,T=horizon,eta=eta,method=method,
                                     feasible=len(options),training=training,post_training=checks,
                                     challengers=max(0,checks-1),full_calls=training+checks,
                                     nominal=int(out['nominal']>0),certified=int(out['margin']>0),
                                     initial_correct=int(out['proposal']==ref),final_correct=int(out['choice']==ref),
                                     direct_certified=int(margin>0),seconds=out['seconds'],direct_seconds=dtime,
                                     training_seconds=out['training_seconds'],bounds_seconds=out['setup_seconds'],
                                     surrogate_scoring_seconds=out['scoring_seconds']))
                    audits.append(dict(panel=panel,seed=seed,graph=graph,m=m,k=k,T=horizon,eta=eta,method=method,
                                       proposal=label(out['proposal']),selected=label(out['choice']),direct=label(ref),
                                       nominal_margin=endpoints(out['nominal']),selected_margin=endpoints(out['margin']),
                                       direct_margin=endpoints(margin),
                                       proposal_loss=endpoints(scores[out['proposal']]-scores[ref]),
                                       evaluated=[label(s) for s in out['evaluated']]))
            print(panel,graph+1,flush=True)
            csv_save(OUT/'overlap_ablation.csv',rows)
            (OUT/'overlap_ablation_audit.json').write_text(json.dumps(audits,indent=2)+'\n')
    metadata=dict(python=sys.version.split()[0],numpy=np.__version__,mpmath=mpmath.__version__,
                  platform=platform.platform(),precision_dps=iv.dps,threadpool_limit=1,
                  panels=panels, timing_order='Rotate by graph and strength-horizon index',
                  repetitions=1)
    (OUT/'overlap_ablation_environment.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
