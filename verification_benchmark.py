"""Compare full interval enumeration with quadratic verification on the same cases."""

from dataclasses import replace
from itertools import combinations
from math import comb
from pathlib import Path
from time import perf_counter
import json
import platform
import sys

import numpy as np
from mpmath import iv
from threadpoolctl import threadpool_limits

from decision_experiments import csv_save, interval_terms, q_interval
from referee_experiments import one_step_radii
from reproduce import as_interval, endpoints, ensemble_model, interval_objective, label

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
STRENGTHS = ('0.025', '0.075', '0.15')
EXAMPLES = {(0, '0.15'), (4, '0.15')}


def direct_estimate(model, strength, sets):
    start = perf_counter()
    scores = {s: interval_objective(model, strength, 1, s) for s in sets}
    evaluated = perf_counter()
    choice = min(sets, key=lambda s: scores[s].mid)
    competitor_lower = min(scores[s].a for s in sets if s != choice)
    margin = (competitor_lower - scores[choice].b).a
    finished = perf_counter()
    return dict(choice=choice, scores=scores, margin=margin,
                evaluation=evaluated-start, verify=finished-evaluated,
                elapsed=finished-start)


def quadratic_estimate(model, eta, strength, sets):
    start = perf_counter()
    f0, single, pair = interval_terms(model, eta, 1)
    trained = perf_counter()
    radii = one_step_radii(model, strength)
    enclosed = perf_counter()
    surrogate = {s: f0 + q_interval(s, single, pair) for s in sets}
    choice = min(sets, key=lambda s: surrogate[s].mid)
    upper = (surrogate[choice] + radii[choice]).b
    lower = {s: (v-radii[s]).a for s,v in surrogate.items() if s != choice}
    weakest = min(lower, key=lambda s: (lower[s], s))
    margin = (lower[weakest]-upper).a
    finished = perf_counter()
    return dict(choice=choice, upper=upper, lower=lower, weakest=weakest, margin=margin,
                surrogate=surrogate, radii=radii, training=trained-start,
                bounds=enclosed-trained, verify=finished-enclosed, elapsed=finished-start)


def certificate_record(graph, eta, result):
    choice = result['choice']
    return dict(
        graph=graph, eta=eta, degree=2, candidates=10, budget=3, precision_dps=iv.dps,
        candidate=label(choice), candidate_surrogate=endpoints(result['surrogate'][choice]),
        candidate_radius_upper=endpoints(result['radii'][choice]),
        candidate_objective_upper=endpoints(result['upper']),
        weakest_competitor=label(result['weakest']),
        smallest_competing_objective_lower=endpoints(result['lower'][result['weakest']]),
        margin_lower=endpoints(result['margin']), certified=bool(result['margin']>0),
        competitors=[
            dict(selection=label(s), surrogate=endpoints(result['surrogate'][s]),
                 radius_upper=endpoints(result['radii'][s]), objective_lower=endpoints(bound))
            for s,bound in result['lower'].items()
        ])


def run():
    iv.dps = 50
    rng = np.random.default_rng(42026)
    archived = {(rec['graph'], rec['eta']):rec
                for rec in json.loads((OUT/'one_step_audit.json').read_text())}
    rows, examples, greedy_losses = [], [], []
    sets = tuple(combinations(range(10), 3))
    assert len(sets) == comb(10,3)
    for graph in range(32):
        model = ensemble_model(rng)
        model = replace(model, edges=model.edges[:10])
        for level,eta in enumerate(STRENGTHS):
            strength = as_interval(eta)
            direct_first = (graph + level) % 2 == 0
            if direct_first:
                direct = direct_estimate(model, strength, sets)
                quadratic = quadratic_estimate(model, eta, strength, sets)
            else:
                quadratic = quadratic_estimate(model, eta, strength, sets)
                direct = direct_estimate(model, strength, sets)
            prior = archived[(graph,eta)]
            assert label(quadratic['choice']) == prior['quadratic']
            positive = bool(quadratic['margin']>0)
            prior_margin = prior['triple_margin']['dyadic_endpoints'][0]
            assert positive == (prior_margin[0] == 0 and prior_margin[1] > 0)
            if positive and direct['margin'] > 0:
                assert direct['choice'] == quadratic['choice']
            rows.append(dict(
                graph=graph, eta=eta, direct_first=int(direct_first),
                direct_full_model_calls=len(sets), quadratic_full_model_calls=1+10+comb(10,2),
                quadratic_bounds_count=len(sets), direct_seconds=direct['elapsed'],
                direct_evaluation_seconds=direct['evaluation'], direct_verify_seconds=direct['verify'],
                quadratic_seconds=quadratic['elapsed'], quadratic_training_seconds=quadratic['training'],
                quadratic_bounds_seconds=quadratic['bounds'], quadratic_verify_seconds=quadratic['verify'],
                direct_certified=int(direct['margin']>0), quadratic_certified=int(positive)))
            if (graph,eta) in EXAMPLES:
                examples.append(certificate_record(graph, eta, quadratic))
            greedy = tuple(int(e)-1 for e in prior['greedy'].split())
            difference = direct['scores'][greedy]-direct['scores'][quadratic['choice']]
            if positive and difference.a>0:
                greedy_losses.append(dict(graph=graph, eta=eta, greedy=label(greedy),
                                          quadratic=label(quadratic['choice']), loss=endpoints(difference)))
    csv_save(OUT/'one_step_costs.csv', rows)
    (OUT/'one_step_witnesses.json').write_text(json.dumps(examples,indent=2)+'\n')
    (OUT/'greedy_losses.json').write_text(json.dumps(greedy_losses,indent=2)+'\n')
    metadata = dict(python=sys.version.split()[0], interval_decimal_digits=iv.dps,
                    operating_system=platform.system(), architecture=platform.machine(),
                    timer='time.perf_counter', repetitions_per_graph_strength_case=1,
                    protocol='Paired methods with alternating order by graph and strength index.')
    (OUT/'one_step_timing_environment.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
