"""Reproduce results with Python 3, NumPy, and mpmath. Run from any directory."""
from dataclasses import dataclass
from functools import lru_cache
from fractions import Fraction
from itertools import combinations, product
from math import comb
from pathlib import Path
import csv
import json

from mpmath import iv
import numpy as np

from original_example import BASE_INT, X0_INT, H_INT, EDGES, scenario, ideal_grid

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
iv.dps = 50


@dataclass
class Model:
    a: list
    x: list
    h: list
    weights: list
    edges: tuple
    signs: tuple = ()


def as_interval(value):
    q = Fraction(value)
    return iv.mpf(q.numerator) / q.denominator


def interval_tanh(value):
    def scalar(x):
        y = iv.exp(2 * x)
        return (y - 1) / (y + 1)
    return iv.mpf([scalar(value.a).a, scalar(value.b).b])


def norm(u, weights):
    return iv.sqrt(sum(w * v**2 for w, v in zip(weights, u))).b


def bounds(model, eta, horizon, k, budgeted=False):
    """Outward intervals for row-sum and componentwise error radii."""
    size = len(model.x)
    step = as_interval(eta)
    lam = as_interval('0.5')
    a0 = [[as_interval(v) for v in row] for row in model.a]
    aff = [as_interval(v) for v in model.h]
    weights = [as_interval(v) for v in model.weights]
    box = [as_interval(v) for v in model.x]
    signs = model.signs or (1,)*len(model.edges)
    neighbors = [[(j if i == v else i, sign) for (i, j),sign in zip(model.edges,signs) if v in (i,j)]
                 for v in range(size)]
    abar = [[(abs(a0[i][j]) + (step if any(u==j for u,_ in neighbors[i]) else 0)).b
             for j in range(size)] for i in range(size)]
    a = max(sum(abs(v) for v in row).b for row in a0) + k * step
    cap2, cap3 = 4 / (3 * iv.sqrt(3)), iv.mpf(2)
    s = [iv.mpf(0) for _ in range(3)]
    r = [[iv.mpf(0) for _ in range(size)] for _ in range(3)]
    for _ in range(horizon):
        us = [a*s[0] + step, a*s[1] + 2*step*s[0], a*s[2] + 3*step*s[1]]
        s = [(s[0] + us[0])/2,
             (s[1] + us[1] + cap2*us[0]**2)/2,
             (s[2] + us[2] + 3*cap2*us[0]*us[1] + cap3*us[0]**3)/2]
        new_box = []
        new_r = [[], [], []]
        for i, nbrs in enumerate(neighbors):
            base = aff[i] + sum(v*y for v, y in zip(a0[i], box))
            effects = [sign*step*box[j] for j,sign in nbrs]
            low = sum(sorted(min(iv.mpf(0), p.a) for p in effects)[:k])
            high = sum(sorted((max(iv.mpf(0), p.b) for p in effects), reverse=True)[:k])
            field = iv.mpf([(base+low).a, (base+high).b])
            y = interval_tanh(field)
            nx = (box[i] + y)/2
            new_box.append(iv.mpf([max(nx.a, iv.mpf(-1)), min(nx.b, iv.mpf(1))]))
            d1 = min(iv.mpf(1), abs(1-y**2).b)
            d2 = min(cap2.b, abs(-2*y*(1-y**2)).b)
            d3 = min(cap3, abs((-2+6*y**2)*(1-y**2)).b)
            cr = [sum(coef*v for coef, v in zip(abar[i], values)) for values in r]
            if budgeted:
                cr = [sum(abs(coef)*v for coef,v in zip(a0[i],values)) +
                      step*sum(sorted((values[j] for j,_ in nbrs),reverse=True)[:k]) for values in r]
            initial = [abs(v).b for v in box]
            affected = [step*max((values[j] for j,_ in nbrs), default=iv.mpf(0))
                        for values in [initial, r[0], r[1]]]
            u1 = cr[0] + affected[0]
            u2 = cr[1] + 2*affected[1]
            u3 = cr[2] + 3*affected[2]
            new_r[0].append(((r[0][i] + d1*u1)/2).b)
            new_r[1].append(((r[1][i] + d1*u2 + d2*u1**2)/2).b)
            new_r[2].append(((r[2][i] + d1*u3 + 3*d2*u1*u2 + d3*u1**3)/2).b)
        box, r = new_box, new_r
    s1, s2, s3 = s
    n0 = norm([abs(v).b for v in box], weights)
    n1, n2, n3 = (norm(v, weights) for v in r)
    return (comb(k, 3)*(2*s3+6*s1*s2)).b, (comb(k, 3)*(2*n0*n3+6*n1*n2)).b


def interval_objective(model, eta, horizon, selection):
    a = [[as_interval(v) for v in row] for row in model.a]
    for edge in selection:
        i, j = model.edges[edge]
        change = eta*(model.signs[edge] if model.signs else 1)
        a[i][j] += change
        a[j][i] += change
    x = [as_interval(v) for v in model.x]
    h = [as_interval(v) for v in model.h]
    weights = [as_interval(v) for v in model.weights]
    for _ in range(horizon):
        x = [(old + interval_tanh(bias + sum(v*y for v,y in zip(row,x))))/2
             for old, bias, row in zip(x,h,a)]
    mean = sum(w*v for w,v in zip(weights,x))
    return sum(w*(v-mean)**2 for w,v in zip(weights,x))


@lru_cache(maxsize=None)
def design(m, k):
    pairs = tuple(combinations(range(m), 2))
    training = ((),) + tuple((i,) for i in range(m)) + pairs
    feasible = tuple(combinations(range(m), k))
    train_bits = incidence(training, m)
    bits = incidence(feasible, m)
    pair_bits = bits[:, [i for i,j in pairs]] * bits[:, [j for i,j in pairs]]
    return training, feasible, train_bits, bits, pair_bits


def incidence(sets, m):
    flags = np.zeros((len(sets), m))
    for i, selected in enumerate(sets):
        flags[i, list(selected)] = 1
    return flags


def objective(model, eta, horizon):
    a = np.array(model.a,dtype=float)
    weights = np.array(model.weights,dtype=float)
    x0 = np.array(model.x,dtype=float)
    h = np.array(model.h,dtype=float)
    i, j = map(list, zip(*model.edges))
    def calculate(bits):
        batches = np.broadcast_to(a, (len(bits), *a.shape)).copy()
        updates = float(eta)*bits
        if model.signs:
            updates = updates * model.signs
        batches[:,i,j] += updates
        batches[:,j,i] += updates
        x = np.broadcast_to(x0, (len(bits), len(a))).copy()
        for _ in range(horizon):
            x = (x + np.tanh(np.einsum('nij,nj->ni', batches, x) + h))/2
        return ((x-(x@weights)[:,None])**2)@weights
    return calculate


def classical_baselines(calculate, m, k):
    observed = {}
    def best(candidates):
        ordered = sorted(set(candidates))
        unknown = [s for s in ordered if s not in observed]
        if unknown:
            observed.update(zip(unknown,calculate(incidence(unknown,m))))
        return min(ordered,key=lambda s:(observed[s],s))
    current = ()
    for _ in range(k):
        current = best(tuple(sorted((*current,e))) for e in range(m) if e not in current)
    greedy, greedy_calls = observed[current], len(observed)
    while True:
        nxt = best(tuple(sorted((set(current)-{i})|{j})) for i in current for j in range(m) if j not in current)
        if observed[nxt] >= observed[current]-1e-14:
            break
        current = nxt
    return greedy, observed[current], greedy_calls, len(observed)


def certificate(model, eta, horizon, k, feasible, candidate, radii):
    m = len(model.edges)
    step = as_interval(eta)
    f = lambda s: interval_objective(model, step, horizon, s)
    f0 = f(())
    singles = [f((i,))-f0 for i in range(m)]
    pairs = {s: f(s)-f0-sum(singles[i] for i in s) for s in combinations(range(m),2)}
    def q(s):
        return f0+sum(singles[i] for i in s)+sum(pairs[t] for t in combinations(s,2))
    qhat = q(candidate)
    gap = min((q(s)-qhat).a for s in feasible if s != candidate)
    return gap, tuple(bool(gap > (2*r).b) for r in radii)


def label(selection):
    return ' '.join(str(i+1) for i in selection)


def endpoints(v):
    # The integer mantissas and exponents encode the exact interval endpoints.
    return {'decimal_display': str(v),'dyadic_endpoints': v._mpi_}


def analyse(model, eta, horizon, k, family, setting, rng, details=False):
    m = len(model.edges)
    training, feasible, train_bits, bits, pair_bits = design(m,k)
    calculate = objective(model, eta, horizon)
    f = calculate(bits)
    observed = calculate(train_bits)
    c = observed[1:m+1] - observed[0]
    pair_coeff = observed[1+m:] - observed[0] - np.array([c[i]+c[j] for i,j in training[1+m:]])
    q = observed[0] + bits@c + pair_bits@pair_coeff
    fi, qi = int(f.argmin()), int(q.argmin())
    gaps = q-q[qi]
    q_gap = np.min(np.delete(gaps, qi))
    radii = bounds(model, eta, horizon, k)
    b1,b2 = map(float,radii)
    gap_lower = None
    passes = (False,False)
    audit = None
    if details or q_gap > 2*min(b1,b2):
        gap_lower, passes = certificate(model,eta,horizon,k,feasible,feasible[qi],radii)
        if any(passes):
            assert f[qi]-f[fi] < 1e-12
    if details or any(passes):
        audit = {
            'case': [family,setting,eta,horizon,k,m],
            'candidate': label(feasible[qi]), 'gap_lower': endpoints(gap_lower),
            'radii_upper': [endpoints(r) for r in radii], 'gap_passes': list(passes),
        }
    if details:
        step = as_interval(eta)
        audit['objectives'] = {
            label(s): endpoints(interval_objective(model,step,horizon,s)) for s in feasible
        }
        chosen = interval_objective(model,step,horizon,feasible[fi])
        audit['unique_true_optimum_verified'] = all(
            bool(chosen.b < iv.make_mpf(tuple(map(tuple,v['dyadic_endpoints']))).a)
            for name,v in audit['objectives'].items() if name != label(feasible[fi]))
        audit['true_optimum'] = label(feasible[fi])
    residuals = abs(f-q)
    max_residual = residuals.max()
    assert max_residual <= min(b1,b2)+1e-12
    trials = 128
    draws = rng.integers(len(f),size=(trials,8))
    sample_max = residuals[draws].max(axis=1)
    ratio = float(np.median(sample_max/max_residual)) if k>2 and max_residual>0 else ''
    missed = float(np.mean(sample_max < max_residual-1e-14)) if ratio != '' else ''
    g,l,n_g,n_l = classical_baselines(calculate,m,k)
    row = dict(family=family,setting=setting,m=m,T=horizon,k=k,eta=eta,sets=len(f),surrogate_model_calls=len(training),
               greedy_model_calls=n_g,swap_model_calls=n_l,exact_set=label(feasible[fi]),q_set=label(feasible[qi]),
               F_opt=f[fi],F_at_Q_opt=f[qi],q_regret=f[qi]-f[fi],greedy_regret=g-f[fi],swap_regret=l-f[fi],
               q_gap=q_gap,q_gap_lower=float(gap_lower) if gap_lower is not None else '',
               global_radius=b1,local_radius=b2,max_residual=max_residual,
               global_ratio=b1/max_residual if ratio != '' else '',local_ratio=b2/max_residual if ratio != '' else '',
               global_certificate=int(passes[0]),local_certificate=int(passes[1]),sample_median_fraction=ratio,sample_miss_rate=missed)
    rankings = [(label(s),float(v),float(w),int(i),int(j)) for s,v,w,i,j in zip(feasible,f,q,f.argsort().argsort()+1,q.argsort().argsort()+1)]
    return row,audit,rankings


def original():
    return Model([[Fraction(v,10) for v in row] for row in BASE_INT],
                 [Fraction(v,10) for v in X0_INT],[Fraction(v,10) for v in H_INT],
                 [Fraction(1,5)]*5,EDGES)


def ensemble_model(rng):
    a = [[Fraction(0) for _ in range(8)] for _ in range(8)]
    for i in range(8):
        a[i][i] = Fraction(int(rng.integers(60,121)),100)
    for i,j in combinations(range(8),2):
        same = (i<4)==(j<4)
        if rng.random() < (0.60 if same else 0.15):
            a[i][j] = a[j][i] = Fraction(int(rng.integers(10,41) if same else rng.integers(2,11)),100)
    x = [Fraction(int(rng.integers(4,10))*(1 if i<4 else -1),10) for i in range(8)]
    h = [Fraction(int(rng.integers(-10,11)),100) for _ in range(8)]
    cross = tuple(product(range(4),range(4,8)))
    order = rng.permutation(len(cross))
    return Model(a,x,h,[Fraction(1,8)]*8,tuple(cross[i] for i in order))


def karate():
    links = np.loadtxt(HERE/'data/zachary_edges.csv',delimiter=',',skiprows=1,dtype=int)
    factions = np.loadtxt(HERE/'data/zachary_factions.csv',delimiter=',',skiprows=1,dtype=int)
    groups = [g.tolist() for faction in (0,1) for g in np.array_split(factions[factions[:,1]==faction,0],3)]
    assert len(links)==78 and sum(map(len,groups))==34
    membership = {v:i for i,g in enumerate(groups) for v in g}
    counts = np.zeros((6,6),dtype=int)
    for u,v in links:
        i,j = membership[int(u)],membership[int(v)]
        counts[i,j] += 1
        counts[j,i] += 1
    a = [[Fraction(4,5) if i==j else Fraction(int(counts[i,j]),len(groups[i])*len(groups[j]))
          for j in range(6)] for i in range(6)]
    return Model(a,[Fraction(7 if i<3 else -7,10) for i in range(6)],[0]*6,
                 [Fraction(len(g),34) for g in groups],tuple(product(range(3),range(3,6))))


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(20261206)
    sampling = np.random.default_rng(729)
    rows, certificates = [], []
    for eta,T,k in product(('0.001','0.01','0.05','0.2'), (1,3,6), (2,3,4)):
        row,audit,_ = analyse(original(),eta,T,k,'sweep','anchor',sampling)
        rows.append(row)
        if audit is not None:
            certificates.append(audit)
    for index in range(24):
        network = ensemble_model(rng)
        for m,eta in product((8,12,16), ('0.001','0.05','0.3')):
            model = Model(network.a,network.x,network.h,network.weights,network.edges[:m])
            row,audit,_ = analyse(model,eta,4,4,'ensemble',index,sampling)
            rows.append(row)
            if audit is not None:
                certificates.append(audit)
    for eta in ('0.001','0.05','0.3'):
        row,audit,_ = analyse(karate(),eta,4,3,'karate','zachary',sampling,details=True)
        rows.append(row)
        certificates.append(audit)
    for eta in ('0.001','0.9'):
        row,audit,rankings = analyse(original(),eta,3,3,'original','anchor',sampling,details=True)
        rows.append(row)
        certificates.append(audit)
        with (OUT/f'ranks_{eta}.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['selection','F','Q','F_rank','Q_rank']);w.writerows(rankings)
        ideal_grid(*scenario(eta))
    with (OUT/'experiments.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (OUT/'interval_certificates.json').write_text(json.dumps(certificates,indent=2)+'\n')
    print(f'Wrote {len(rows)} experiment rows and {len(certificates)} interval audit records.')


if __name__ == '__main__':
    main()
