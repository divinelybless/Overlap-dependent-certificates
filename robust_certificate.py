"""Bound changes in intervention rankings under shared model perturbations."""

from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
from itertools import combinations
import json

import numpy as np
from mpmath import iv

from decision_experiments import csv_save, interval_terms, q_interval
from referee_experiments import one_step_radii
from reproduce import OUT, as_interval, endpoints, ensemble_model, label

iv.dps = 50
ZERO = iv.mpf(0)


def errors(a0, rho, distance, horizon, damping):
    """Return upper bounds for separate-score and mixed-difference transfer."""
    a = a0 + rho
    l2 = 4 / (3 * iv.sqrt(3))
    s, r, w = rho, ZERO, ZERO
    for _ in range(horizon):
        u = a*s + 2*rho
        v = a*r + distance
        uv = a*w + rho*r + distance*s + l2*u*v
        s, r, w = (
            (1-damping)*s + damping*u,
            (1-damping)*r + damping*v,
            (1-damping)*w + damping*uv,
        )
    return (4*s).b, (2*(w+s*r)).b


def decode(value, index=0):
    sign, n, exponent, _ = value['dyadic_endpoints'][index]
    return iv.mpf((-1)**sign * n)*iv.mpf(2)**exponent


def max_certified(groups, influence, horizon, damping, paired):
    """Find a conservative radius on a dyadic search grid in [0, 1/8]."""
    if min(groups.values()) <= 0:
        return Fraction(0)
    low, high = Fraction(0), Fraction(1,8)
    def passes(value):
        rho = as_interval(value)
        return all(gap > errors(influence, rho, as_interval(distance),
                                horizon, damping)[int(paired)]
                   for distance, gap in groups.items())
    if passes(high):
        return high
    for _ in range(42):
        mid = (low+high)/2
        if passes(mid):
            low = mid
        else:
            high = mid
    return low


def one_step():
    rng = np.random.default_rng(42026)
    sets = tuple(combinations(range(10),3))
    prior = {(r['graph'], r['eta']):r for r in json.loads((OUT/'one_step_audit.json').read_text())}
    rows, audits = [], []
    for graph in range(32):
        model = ensemble_model(rng)
        model = replace(model, edges=model.edges[:10])
        base_norm = max(sum(abs(v) for v in row) for row in model.a)
        for strength in ('0.025','0.075','0.15'):
            step = Fraction(strength)
            influence = as_interval(base_norm + 3*step)
            _, single, pair = interval_terms(model,strength,1)
            q = {s:q_interval(s,single,pair) for s in sets}
            radii = one_step_radii(model, as_interval(step))
            incumbent = min(sets, key=lambda s:q[s].mid)
            old = prior[graph,strength]
            assert label(incumbent)==old['quadratic']
            groups = defaultdict(list)
            for other in sets:
                if other == incumbent:
                    continue
                degree = [0]*len(model.x)
                for e in set(other)^set(incumbent):
                    for i in model.edges[e]:
                        degree[i] += 1
                distance = step*max(degree)
                gap = (q[other]-q[incumbent]-radii[other]-radii[incumbent]).a
                groups[distance].append(gap)
            grouped = {distance:min(gaps) for distance,gaps in groups.items()}
            nominal = min(grouped.values()) > 0
            assert nominal == (decode(old['triple_margin']) > 0)
            separate = max_certified(grouped,influence,1,iv.mpf('0.5'),False)
            paired = max_certified(grouped,influence,1,iv.mpf('0.5'),True)
            row = dict(graph=graph,eta=strength,candidate=label(incumbent),
                       nominal_certified=int(nominal),
                       separate_rho=float(separate),paired_rho=float(paired))
            for tag in ('0.0001','0.001','0.005'):
                fixed = as_interval(tag)
                for i,name in enumerate(('separate','paired')):
                    row[f'{name}_pass_{tag}'] = int(all(
                        gap > errors(influence,fixed,as_interval(d),1,iv.mpf('0.5'))[i]
                        for d,gap in grouped.items()))
            rows.append(row)
            audits.append(dict(graph=graph,eta=strength,influence=endpoints(influence),
                               nominal_gap_by_distance=[
                                   dict(distance=str(d),margin_lower=endpoints(gap))
                                   for d,gap in sorted(grouped.items())],
                               separate_radius=str(separate),paired_radius=str(paired)))
    csv_save(OUT/'robust_one_step.csv',rows)
    (OUT/'robust_one_step_audit.json').write_text(json.dumps(audits,indent=2)+'\n')


def large_example():
    # Re-create the exact nominal design used in decision_experiments.large_case.
    rng = np.random.default_rng(118300)
    g, k = 16, 8
    a = [[Fraction(0) for _ in range(g)] for _ in range(g)]
    for i in range(g):
        a[i][i] = Fraction(int(rng.integers(68,114)),100)
    for i,j in combinations(range(g),2):
        if (i<8)==(j<8) and rng.random()<.55:
            a[i][j]=a[j][i]=Fraction(int(rng.integers(8,27)),100)
    eta = Fraction('0.0002')
    influence = as_interval(max(sum(abs(v) for v in row) for row in a) + k*eta)
    # There are only eight possible cross-block edges incident on each row.
    distance = 8*eta
    old = json.loads((OUT/'large_milp_0.0002.json').read_text())
    gap = decode(old['proof']['margin'])
    groups = {distance:gap}
    separate = max_certified(groups,influence,3,iv.mpf('0.5'),False)
    paired = max_certified(groups,influence,3,iv.mpf('0.5'),True)
    result=dict(influence=endpoints(influence),distance=str(distance),candidate=old['candidate'],
                nominal_margin_lower=endpoints(gap),
                separate_radius_lower=str(separate),paired_radius_lower=str(paired),
                separate_error_upper=endpoints(errors(influence,as_interval(separate),
                                                       as_interval(distance),3,iv.mpf('0.5'))[0]),
                paired_error_upper=endpoints(errors(influence,as_interval(paired),
                                                     as_interval(distance),3,iv.mpf('0.5'))[1]))
    (OUT/'robust_milp.json').write_text(json.dumps(result,indent=2)+'\n')


def structured_example():
    # Disjoint target rows give ||B(S)-B(U)||_infty <= eta for any competitor.
    eta = Fraction('0.7')
    old = json.loads((OUT/'structured_case.json').read_text())
    gap = decode(old['gap_lower'])
    influence = as_interval(eta)
    groups = {eta:gap}
    separate = max_certified(groups,influence,1,iv.mpf(1),False)
    paired = max_certified(groups,influence,1,iv.mpf(1),True)
    result=dict(influence=endpoints(influence),distance=str(eta),
                nominal_margin_lower=endpoints(gap),
                separate_radius_lower=str(separate),paired_radius_lower=str(paired),
                separate_error_upper=endpoints(errors(influence,as_interval(separate),
                                                       as_interval(eta),1,iv.mpf(1))[0]),
                paired_error_upper=endpoints(errors(influence,as_interval(paired),
                                                     as_interval(eta),1,iv.mpf(1))[1]))
    (OUT/'robust_structured.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    iv.dps = 50
    one_step()
    large_example()
    structured_example()
