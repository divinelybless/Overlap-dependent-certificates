"""Paired diagnostic of selective interval verification at two horizons."""
from itertools import combinations, product
from math import comb
from pathlib import Path
from time import perf_counter
import json
import platform
import sys

from mpmath import iv
import numpy as np
from threadpoolctl import threadpool_limits

from decision_experiments import csv_save, interval_terms, q_interval
from referee_experiments import one_step_radii
from reproduce import as_interval, bounds, endpoints, ensemble_model, interval_objective, label

OUT = Path(__file__).resolve().parent / 'results'
SEED = 53219
GRAPHS = 6
M, K = 16, 4
STRATA = tuple(product((1, 3), ('0.005', '0.025', '0.075')))


def minimum_margin(lower, choice, upper):
    return (min(value for s, value in lower.items() if s != choice) - upper).a


def direct(model, strength, horizon, options):
    start = perf_counter()
    scores = {s: interval_objective(model, strength, horizon, s) for s in options}
    choice = min(options, key=lambda s: scores[s].b)
    margin = minimum_margin({s: v.a for s, v in scores.items()}, choice, scores[choice].b)
    return choice, margin, perf_counter() - start, scores


def selective(model, eta, strength, horizon, options):
    start = perf_counter()
    anchor, single, pair = interval_terms(model, eta, horizon)
    uniform = min(bounds(model, eta, horizon, K, budgeted=True))
    if horizon == 1:
        triples = one_step_radii(model, strength, allow_singleton_prefix=True)
        radii = {s: min(uniform, sum(triples[t] for t in combinations(s, 3)).b)
                 for s in options}
    else:
        radii = dict.fromkeys(options, uniform)

    surrogate = {s: anchor + q_interval(s, single, pair) for s in options}
    choice = min(options, key=lambda s: surrogate[s].mid)
    lower = {s: (v-radii[s]).a for s, v in surrogate.items()}
    upper = (surrogate[choice]+radii[choice]).b
    nominal_margin = minimum_margin(lower, choice, upper)
    if horizon > 1:
        # In the uniform case, Equation (8) can also certify the nominal proposal.
        overlap_margin = min(
            (surrogate[s]-surrogate[choice] -
             (2*(comb(K,3)-comb(len(set(s)&set(choice)),3))*uniform/comb(K,3)).b).a
            for s in options if s != choice)
        nominal_margin = max(nominal_margin, overlap_margin)
    nominal_seconds = perf_counter()-start
    checks = []
    incumbent = choice
    if nominal_margin > 0:
        margin = nominal_margin
    else:
        def update(selection):
            score = interval_objective(model, strength, horizon, selection)
            checks.append(selection)
            lower[selection] = max(lower[selection], score.a)
            return score.b

        upper = update(incumbent)
        pending = sorted((value, s) for s, value in lower.items() if s != choice)
        for value, s in pending:
            if value > upper:
                break
            candidate_upper = update(s)
            if candidate_upper < upper:
                incumbent, upper = s, candidate_upper
        margin = minimum_margin(lower, incumbent, upper)

    return choice, nominal_margin, incumbent, margin, checks, nominal_seconds, perf_counter()-start


def run():
    iv.dps = 50
    rng = np.random.default_rng(SEED)
    options = tuple(combinations(range(M), K))
    assert len(options) == 1820
    training_calls = 1 + M + comb(M, 2)
    rows, audits = [], []
    for graph in range(GRAPHS):
        model = ensemble_model(rng)
        assert len(model.edges) == M
        for i, (horizon, eta) in enumerate(STRATA):
            strength = as_interval(eta)
            direct_first = (graph+i) % 2 == 0
            if direct_first:
                reference, direct_margin, direct_seconds, scores = direct(model, strength, horizon, options)
            proposal, nominal, selected, margin, checked, train_time, hybrid_time = selective(model, eta, strength, horizon, options)
            if not direct_first:
                reference, direct_margin, direct_seconds, scores = direct(model, strength, horizon, options)
            if margin > 0:
                assert direct_margin > 0 and selected == reference
            proposal_loss = scores[proposal] - scores[reference]
            rows.append(dict(graph=graph, T=horizon, eta=eta, direct_first=int(direct_first),
                             nominal_pass=int(nominal>0), hybrid_pass=int(margin>0),
                             direct_pass=int(direct_margin>0), proposal_matches=int(proposal==reference),
                             corrected=int(proposal!=selected and selected==reference and margin>0),
                             nominal_calls=training_calls, challenger_phase_calls=len(checked),
                             hybrid_calls=training_calls+len(checked), direct_calls=len(options),
                             nominal_seconds=train_time, hybrid_seconds=hybrid_time,
                             direct_seconds=direct_seconds))
            audits.append(dict(graph=graph, T=horizon, eta=eta, proposal=label(proposal),
                               selected=label(selected), direct_choice=label(reference),
                               nominal_margin=endpoints(nominal), hybrid_margin=endpoints(margin),
                               direct_margin=endpoints(direct_margin), proposal_loss=endpoints(proposal_loss),
                               evaluated=[label(s) for s in checked]))
        print(f'Completed graph {graph+1}/{GRAPHS}', flush=True)
    csv_save(OUT/'hybrid_benchmark.csv', rows)
    (OUT/'hybrid_audit.json').write_text(json.dumps(audits, indent=2)+'\n')
    metadata = dict(seed=SEED, graphs=GRAPHS, candidates=M, budget=K, strata=STRATA,
                    python=sys.version.split()[0], numpy=np.__version__, platform=platform.platform(),
                    precision_dps=iv.dps, repetitions=1, threadpool_limit=1,
                    order='Alternating by graph and stratum index')
    (OUT/'hybrid_environment.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
