"""Audit stored endpoint signs and regenerate LaTeX ablation tables."""
import csv
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from reproduce import ensemble_model

OUT = Path(__file__).resolve().parent / 'results'


def read_results():
    with (OUT/'overlap_ablation.csv').open() as f:
        rows = list(csv.DictReader(f))
    audit = json.loads((OUT/'overlap_ablation_audit.json').read_text())
    group = defaultdict(dict)
    for row, witness in zip(rows,audit,strict=True):
        key = (row['panel'], int(row['seed']), int(row['graph']), int(row['m']),
               int(row['k']), int(row['T']), row['eta'])
        assert key == tuple(witness[k] for k in ('panel','seed','graph','m','k','T','eta'))
        assert row['method'] == witness['method']
        for col,marg in [('nominal','nominal_margin'),('certified','selected_margin'),
                        ('direct_certified','direct_margin')]:
            sign,mantissa,*_ = witness[marg]['dyadic_endpoints'][0]
            assert int(row[col]) == (sign == 0 and mantissa > 0)
        assert len(set(witness['evaluated'])) == len(witness['evaluated']) == int(row['post_training'])
        assert int(row['full_calls']) == int(row['training']) + len(witness['evaluated'])
        if int(row['certified']):
            assert witness['selected'] == witness['direct']
        group[key][row['method']] = row
    return group


def detail_tables(group):
    parts = [('Core, one step','core',1),('Core, three steps','core',3),
             ('Independent replication','replication',3),('Candidate-count sensitivity','size',3),
             ('Budget sensitivity','budget',3)]
    lines = []
    for title,panel,horizon in parts:
        keys = sorted(k for k in group if k[0] == panel and k[5] == horizon)
        first = group[keys[0]]['uniform']
        lines += [r'\begin{table}[htbp]',r'\centering\small',
                  rf'\caption{{{title}. Seed {first["seed"]}, \(m={first["m"]}\), \(k={first["k"]}\), \(T={horizon}\). Direct enumeration used {first["feasible"]} evaluations per row.}}',
                  r'\begin{tabular}{@{}rrcccrc@{}}',r'\toprule',
                  r'Graph & \(\eta\) & Uniform & Labelled & Shared & Direct (s) & Direct pass\\',r'\midrule']
        for key in keys:
            data = group[key]
            def cell(method):
                if method not in data:
                    return 'N/A'
                row = data[method]
                return f'{row["full_calls"]}/{row["challengers"]}, {float(row["seconds"]):.2f}, {row["certified"]}'
            record = data['uniform']
            fields = [record['graph'],record['eta'],*(cell(m) for m in ('uniform','triple','shared')),
                      f'{float(record["direct_seconds"]):.2f}',record['direct_certified']]
            lines.append(' & '.join(fields)+r'\\')
        lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    return '\n'.join(lines)+'\n'


def summary(group):
    strata = defaultdict(list)
    for key, methods in group.items():
        panel,_,_,m,k,T,eta = key
        for method,row in methods.items():
            strata[panel,m,k,T,eta,method].append(row)
    lines=[]
    panels = ('core','replication','size','budget')
    methods = ('uniform','triple','shared')
    ordering = lambda item: (panels.index(item[0][0]), item[0][3], item[0][4],
                             methods.index(item[0][5]))
    for key, rows in sorted(strata.items(),key=ordering):
        panel,m,k,T,eta,method = key
        calls=np.array([int(r['post_training']) for r in rows])
        ratios=np.array([float(r['direct_seconds'])/float(r['seconds']) for r in rows])
        ratio=np.quantile(ratios,[.25,.50,.75])
        calls_text=f'{np.median(calls):g}'
        solved=sum(int(r['certified']) for r in rows)
        flags=sum(int(r['nominal']) for r in rows)
        name={'uniform':'Uniform','triple':'Labelled','shared':'Shared'}[method]
        panel_name={'core':'Core','replication':'Rep.','size':'Size','budget':'Budget'}[panel]
        fields=[panel_name,str(m),str(k),str(T),eta,name,str(flags),f'{solved}/{len(rows)}',
                calls_text,f'{100*np.median(calls)/int(rows[0]["feasible"]):.1f}',
                f'{ratio[1]:.2f} [{ratio[0]:.2f}, {ratio[2]:.2f}]']
        lines.append(' & '.join(fields)+r'\\')
    return '\n'.join(lines)+'\n'


def threshold_audit():
    """Compare exact stored lower endpoints and ordered evaluation traces."""
    records = json.loads((OUT/'overlap_ablation_audit.json').read_text())
    cases = defaultdict(dict)
    keys = ('panel', 'seed', 'graph', 'm', 'k', 'T', 'eta')
    for record in records:
        cases[tuple(record[k] for k in keys)][record['method']] = record

    def lower(record, field):
        sign, mantissa, exponent, _ = record[field]['dyadic_endpoints'][0]
        return (-1)**sign * mantissa * Fraction(2)**exponent

    checks = []
    for key, methods in sorted(cases.items()):
        individual = methods.get('triple', methods['uniform'])
        shared = methods['shared']
        before = lower(individual, 'nominal_margin')
        after = lower(shared, 'nominal_margin')
        checks.append(dict(zip(keys,key)) | dict(
            comparison_method=individual['method'],
            individual_nominal_lower=str(before), shared_nominal_lower=str(after),
            nominal_crossed_zero=(before <= 0 < after),
            same_evaluation_trace=individual['evaluated'] == shared['evaluated'],
            same_selected_margin=lower(individual,'selected_margin') ==
                                 lower(shared,'selected_margin')))
    output = dict(
        configurations=len(checks),
        both_nominal_positive=sum(Fraction(c['individual_nominal_lower']) > 0 and
                                 Fraction(c['shared_nominal_lower']) > 0 for c in checks),
        both_nominal_nonpositive=sum(Fraction(c['individual_nominal_lower']) <= 0 and
                                    Fraction(c['shared_nominal_lower']) <= 0 for c in checks),
        nominal_crossed_zero=sum(c['nominal_crossed_zero'] for c in checks),
        identical_ordered_traces=sum(c['same_evaluation_trace'] for c in checks),
        same_selected_margin_after_direct_calls=sum(
            c['same_selected_margin'] and Fraction(c['shared_nominal_lower']) <= 0 for c in checks),
        cases=checks)
    (OUT/'overlap_threshold_audit.json').write_text(json.dumps(output, indent=2)+'\n')


if __name__ == '__main__':
    cases = read_results()
    threshold_audit()
    assert len(cases) == 60
    (OUT/'ablation_detail_tables.tex').write_text(detail_tables(cases))
    (OUT/'ablation_summary_rows.tex').write_text(summary(cases)+r'\bottomrule'+'\n')
    models = []
    for seed in sorted({key[1] for key in cases}):
        rng = np.random.default_rng(seed)
        for graph in range(1 + max(key[2] for key in cases if key[1] == seed)):
            model = ensemble_model(rng)
            models.append(dict(seed=seed, graph=graph,
                               A0=[list(map(str,row)) for row in model.a],
                               x0=list(map(str,model.x)), h=list(map(str,model.h)),
                               weights=list(map(str,model.weights)), damping='1/2',
                               candidate_order=[list(pair) for pair in model.edges]))
    (OUT/'ablation_models.json').write_text(json.dumps(models,indent=2)+'\n')
