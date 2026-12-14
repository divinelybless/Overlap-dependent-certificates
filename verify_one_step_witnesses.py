"""Check the archived interval arithmetic and decisions using exact dyadic rationals only."""

from fractions import Fraction
from itertools import combinations
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent


def endpoint(record, index=0):
    sign, mantissa, exponent, _ = record['dyadic_endpoints'][index]
    return (-1)**sign * Fraction(mantissa) * Fraction(2)**exponent


def check(record):
    def selection(label):
        return tuple(map(int, label.split()))

    sets = set(combinations(range(1, record['candidates']+1), record['budget']))
    candidate = selection(record['candidate'])
    assert candidate in sets
    competitors = record['competitors']
    assert len(competitors) == len(sets)-1
    assert {selection(r['selection']) for r in competitors} == sets-{candidate}

    upper = endpoint(record['candidate_objective_upper'], 1)
    candidate_radius = endpoint(record['candidate_radius_upper'], 1)
    assert candidate_radius >= 0
    assert upper >= endpoint(record['candidate_surrogate'], 1) + candidate_radius
    for row in competitors:
        lower = endpoint(row['objective_lower'])
        competitor_radius = endpoint(row['radius_upper'], 1)
        assert competitor_radius >= 0
        assert lower <= endpoint(row['surrogate'])-competitor_radius
    rival = min(competitors, key=lambda r: (endpoint(r['objective_lower']), selection(r['selection'])))
    assert rival['selection'] == record['weakest_competitor']
    lower = endpoint(record['smallest_competing_objective_lower'])
    assert lower == endpoint(rival['objective_lower'])
    margin = endpoint(record['margin_lower'])
    assert margin <= lower-upper
    assert (lower>upper) == (margin>0) == record['certified']
    return record['certified']


if __name__ == '__main__':
    records = json.loads((ROOT/'results/one_step_witnesses.json').read_text())
    assert sorted(check(record) for record in records) == [False, True]
    print('Verified one certified and one inconclusive decision from exact dyadic endpoints.')
