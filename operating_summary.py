"""Summarise archived nominal certificates and paired timing headroom."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median
import csv
import json

RESULTS = Path(__file__).resolve().parent / 'results'


def records(name):
    with (RESULTS / name).open(newline='') as f:
        return list(csv.DictReader(f))


def operating_range():
    rows = defaultdict(lambda: [[0, 0] for _ in range(3)])

    def add(panel, ratio, nominal):
        band = 0 if ratio <= Fraction(1, 100) else 1 if ratio <= Fraction(3, 100) else 2
        counts = rows[panel][band]
        counts[0] += nominal
        counts[1] += 1

    for r in records('strength_sweep.csv'):
        if r['family'] != 'anchor':
            continue
        short = int(r['T']) <= 3 and int(r['k']) <= 4
        norm = Fraction('2.2') * Fraction(r['scale'])
        group = r'Grid: \(T\le3,\ k\le4\)' if short else 'Grid: other settings'
        add(group, Fraction(r['eta']) / norm, int(r['overlap']))

    norms = {
        (x['seed'], x['graph']): max(sum(abs(Fraction(v)) for v in row) for row in x['A0'])
        for x in json.loads((RESULTS / 'ablation_models.json').read_text())
    }
    panels = {('core', '1'): r'Core: \(T=1\)',
              ('core', '3'): r'Core: \(T=3\)',
              ('replication', '3'): 'Replication',
              ('size', '3'): r'Candidate count: \(m=12\)',
              ('budget', '3'): r'Budget: \(k=3\)'}
    for r in records('overlap_ablation.csv'):
        if r['method'] == 'shared':
            norm = norms[int(r['seed']), int(r['graph'])]
            add(panels[r['panel'], r['T']], Fraction(r['eta']) / norm, int(r['nominal']))
    assert sum(n for bands in rows.values() for _, n in bands) == 546
    ids = [r'Grid: \(T\le3,\ k\le4\)', 'Grid: other settings', *panels.values()]
    return [(p, rows[p]) for p in ids]


def break_even():
    by_stratum = defaultdict(list)
    for r in records('hybrid_benchmark.csv'):
        fraction = int(r['challenger_phase_calls']) / int(r['direct_calls'])
        headroom = 1 - float(r['nominal_seconds']) / float(r['direct_seconds'])
        by_stratum[int(r['T']), r['eta']].append((headroom, fraction))
    return [(t, eta, len(rows), median(h for h, _ in rows), median(f for _, f in rows))
            for (t, eta), rows in sorted(by_stratum.items())]


if __name__ == '__main__':
    ranges = operating_range()
    thresholds = break_even()
    operating = '\n'.join(' & '.join([p] + [f'{a}/{b}' if b else 'N/A' for a, b in counts]) + r'\\'
                          for p, counts in ranges)
    timing = '\n'.join(f'{t} & {eta} & {n} & {100*h:.1f} & {100*f:.1f}' + r'\\'
                       for t, eta, n, h, f in thresholds)
    (RESULTS / 'operating_range_rows.tex').write_text(operating + '\n' + r'\bottomrule' + '\n')
    (RESULTS / 'break_even_rows.tex').write_text(timing + '\n' + r'\bottomrule' + '\n')
    print(operating)
    print(timing)
