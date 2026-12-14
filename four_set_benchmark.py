"""Paired interval benchmark for k=4, with each radius reused across prefixes."""
from itertools import combinations
import json
from math import comb
import platform
import sys
from time import perf_counter

from mpmath import iv
import numpy as np
from threadpoolctl import threadpool_limits

from decision_experiments import csv_save, interval_terms, q_interval
from referee_experiments import one_step_radii
from reproduce import as_interval, endpoints, ensemble_model, label
from verification_benchmark import OUT, direct_estimate

M = 16
BUDGET = 4
SEED = 83621
GRAPHS = 8
STRENGTHS = ('0.005', '0.025', '0.075')


def quadratic(model, eta, strength, options):
    start = perf_counter()
    f0, single, pair = interval_terms(model, eta, 1)
    trained = perf_counter()
    triples = one_step_radii(model, strength, allow_singleton_prefix=True)
    bounded = perf_counter()
    intervals = {}
    proposals = {}
    for option in options:
        value = f0 + q_interval(option, single, pair)
        radius = sum(triples[triple] for triple in combinations(option, 3))
        intervals[option] = (value - radius).a, (value + radius).b
        proposals[option] = value.mid
    choice = min(options, key=proposals.__getitem__)
    rival = min((s for s in options if s != choice), key=lambda s: intervals[s][0])
    margin = (intervals[rival][0] - intervals[choice][1]).a
    finished = perf_counter()
    return dict(choice=choice, margin=margin, intervals=intervals, elapsed=finished-start,
                training=trained-start, bounds=bounded-trained, verify=finished-bounded)


def run():
    iv.dps = 50
    rng = np.random.default_rng(SEED)
    options = tuple(combinations(range(M), BUDGET))
    rows, audit = [], []
    for graph in range(GRAPHS):
        model = ensemble_model(rng)
        assert len(model.edges) == M
        for index, eta in enumerate(STRENGTHS):
            strength = as_interval(eta)
            direct_first = (graph + index) % 2 == 0
            if direct_first:
                direct = direct_estimate(model, strength, options)
                quad = quadratic(model, eta, strength, options)
            else:
                quad = quadratic(model, eta, strength, options)
                direct = direct_estimate(model, strength, options)
            for option, (lo, hi) in quad['intervals'].items():
                score = direct['scores'][option]
                assert lo <= score.a <= score.b <= hi
            if quad['margin'] > 0 and direct['margin'] > 0:
                assert quad['choice'] == direct['choice']
            rows.append(dict(graph=graph, eta=eta, direct_first=int(direct_first),
                             direct_calls=len(options), quadratic_calls=1+M+comb(M,2),
                             interval_radii=comb(M,3), quadratic_seconds=quad['elapsed'],
                             training_seconds=quad['training'], radius_seconds=quad['bounds'],
                             quadratic_verify_seconds=quad['verify'],
                             direct_seconds=direct['elapsed'], direct_scoring_seconds=direct['evaluation'],
                             direct_verify_seconds=direct['verify'],
                             quadratic_pass=int(quad['margin']>0), direct_pass=int(direct['margin']>0)))
            audit.append(dict(graph=graph, eta=eta, quadratic_choice=label(quad['choice']),
                              direct_choice=label(direct['choice']),
                              quadratic_margin=endpoints(quad['margin']),
                              direct_margin=endpoints(direct['margin'])))
    csv_save(OUT/'four_set_benchmark.csv', rows)
    (OUT/'four_set_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    metadata = dict(seed=SEED, python=sys.version.split()[0], precision_dps=iv.dps,
                    platform=platform.platform(), processor=platform.processor(), timer='time.perf_counter',
                    repetitions=1, order='Alternating by graph and strength index')
    (OUT/'four_set_environment.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
