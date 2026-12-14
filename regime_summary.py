"""Summarize the nominal anchor grid, validating pass flags by exact dyadic signs."""

import csv
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
TESTS = ('scalar', 'old_box', 'budget_box', 'overlap')
BANDS = (r'\(\xi\le 1\%\)', r'\(1\%<\xi\le 3\%\)', r'\(\xi>3\%\)')


def key(row):
    return row['family'], row['scale'] or None, int(row['T']), int(row['k']), row['eta']


def lower_is_positive(record):
    sign, mantissa, _, _ = record['dyadic_endpoints'][0]
    return sign == 0 and mantissa > 0


def summarize():
    source = list(csv.DictReader((OUT/'strength_sweep.csv').open()))
    audit = {tuple(w['case']): w for w in json.loads((OUT/'decision_margins.json').read_text())}
    assert len(source) == len(audit) == 492
    result = defaultdict(list)
    for row in source:
        witness = audit[key(row)]
        assert row['best_set'] == witness['selection']
        assert all(bool(int(row[column])) == lower_is_positive(record)
                   for column, record in zip(TESTS, witness['min_margins'], strict=True))
        if row['family'] != 'anchor':
            continue
        ratio = Fraction(row['eta'])/(Fraction('2.2')*Fraction(row['scale']))
        band = 0 if ratio <= Fraction(1,100) else 1 if ratio <= Fraction(3,100) else 2
        small = int(row['T']) <= 3 and int(row['k']) <= 4
        result[small,band].append(row)
    summary, tex = [], []
    for small in (True, False):
        for band in range(3):
            rows = result[small,band]
            label = r'\(T\le3,\ k\le4\)' if small else 'Other tested settings'
            counts = [len(rows)] + [sum(int(x[t]) for x in rows)
                                    for t in ('scalar','budget_box','overlap')]
            summary.append(dict(group='short_small' if small else 'other',
                                band=('up_to_1pct','over_1_to_3pct','above_3pct')[band],
                                cases=counts[0],scalar=counts[1],budget_box=counts[2],overlap=counts[3]))
            tex.append(' & '.join([label, BANDS[band], *map(str,counts)])+r' \\')
        if small:
            tex.append(r'\addlinespace')
    assert sum(r['cases'] for r in summary)==486
    assert [sum(r[name] for r in summary) for name in ('scalar','budget_box','overlap')]==[104,217,223]
    with (OUT/'regime_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0]); w.writeheader(); w.writerows(summary)
    tex.append(r'\bottomrule')
    (OUT/'regime_summary_rows.tex').write_text('\n'.join(tex)+'\n')


if __name__=='__main__':
    summarize()
    print('Validated 492 archived margin records and summarized the 486 anchor grid cases.')
