"""Reproduce the interval checks and the ideal p=1 angle-grid illustration.

Requires Python 3, mpmath, and numpy. No external data are used.
"""
from itertools import combinations

from mpmath import iv
import numpy as np

iv.dps = 50
G = 5
EDGES = tuple((i, j) for i in range(2) for j in range(2, 5))
M = len(EDGES)
K = 3
T = 3
BASE_INT = (
    (10, 5, 0, 0, 0),
    (5, 4, 0, 0, 0),
    (0, 0, 5, 5, 5),
    (0, 0, 5, 10, 5),
    (0, 0, 5, 5, 12),
)
X0_INT = (9, 9, -5, -7, -8)
H_INT = (1, -1, 0, -2, -1)
SETS = tuple(combinations(range(M), K))


def tenth(number):
    return iv.mpf(number) / 10


def objective(selected, delta):
    matrix = [[tenth(value) for value in row] for row in BASE_INT]
    for e in selected:
        i, j = EDGES[e]
        matrix[i][j] += delta
        matrix[j][i] += delta
    x = list(map(tenth, X0_INT))
    for _ in range(T):
        local = [
            sum(matrix[i][j] * x[j] for j in range(G)) + tenth(H_INT[i])
            for i in range(G)
        ]
        exp_twice = [iv.exp(2 * value) for value in local]
        x = [(xi + (y - 1) / (y + 1)) / 2 for xi, y in zip(x, exp_twice)]
    mean = sum(x) / G
    return sum((xi - mean) ** 2 for xi in x) / G


def radius(delta):
    # ||A(z)||_infty <= 2.2 + 3*delta on the budget-truncated cube.
    a = tenth(22) + K * delta
    b = delta
    c2 = 4 / (3 * iv.sqrt(3))
    s1 = s2 = s3 = iv.mpf(0)
    for _ in range(T):
        u1 = a * s1 + b
        u2 = a * s2 + 2 * b * s1
        u3 = a * s3 + 3 * b * s2
        s1, s2, s3 = (
            (s1 + u1) / 2,
            (s2 + u2 + c2 * u1**2) / 2,
            (s3 + u3 + 3 * c2 * u1 * u2 + 2 * u1**3) / 2,
        )
    return 2 * s3 + 6 * s1 * s2  # binom(3,3) = 1


def unique_minimum(values):
    ranked = sorted(values, key=lambda s: float(values[s].mid))
    best = ranked[0]
    assert all(bool(values[best].b < values[s].a) for s in ranked[1:])
    for another in ranked[2:]:
        assert bool(values[ranked[1]].b < values[another].a)
    return best, values[ranked[1]] - values[best]


def scenario(delta_text):
    delta = iv.mpf(delta_text)
    f0 = objective((), delta)
    singles = {e: objective((e,), delta) - f0 for e in range(M)}
    pairs = {
        (i, j): objective((i, j), delta) - f0 - singles[i] - singles[j]
        for i, j in combinations(range(M), 2)
    }
    assert all(not (coefficient.a <= 0 <= coefficient.b)
               for coefficient in pairs.values())
    fs = {s: objective(s, delta) for s in SETS}
    qs = {
        s: f0 + sum(singles[i] for i in s) + sum(pairs[ij] for ij in combinations(s, 2))
        for s in SETS
    }
    s_f, gap_f = unique_minimum(fs)
    s_q, gap_q = unique_minimum(qs)
    errors = [abs(fs[s] - qs[s]) for s in SETS]
    low = max(float(err.a) for err in errors)
    high = max(float(err.b) for err in errors)
    bound = radius(delta)
    assert all(bool(err.b < bound.a) for err in errors)
    assert bool(gap_q.a > 2 * bound.b) == (delta_text == '0.001')
    print(f'delta={delta_text}: F0={float(f0.mid):.12g}')
    for label, selected in [('exact', s_f), ('surrogate', s_q)]:
        print(f'{label:<9} {tuple(e + 1 for e in selected)}',
              f' F={float(fs[selected].mid):.12g}, Q={float(qs[selected].mid):.12g}')
    print(f'true gap={float(gap_f.mid):.12g}; surrogate gap={float(gap_q.mid):.12g}')
    print(f'max residual in [{low:.12g}, {high:.12g}]; radius={float(bound.mid):.12g}')
    return fs, qs, s_f, s_q


def exchanges():
    pairs_by_bond = []
    index = {selection: i for i, selection in enumerate(SETS)}
    for a in [*range(0, M - 1, 2), *range(1, M - 1, 2)]:
        exchanges_at_bond = []
        b = a + 1
        for i, selection in enumerate(SETS):
            if a in selection and b not in selection:
                changed = tuple(sorted((set(selection) - {a}) | {b}))
                exchanges_at_bond.append((i, index[changed]))
        pairs_by_bond.append(np.array(exchanges_at_bond).T)
    return pairs_by_bond


def ideal_grid(fs, qs, s_f, s_q):
    f = np.array([float(fs[s].mid) for s in SETS])
    q = np.array([float(qs[s].mid) for s in SETS])
    q_scaled = (q - q.min()) / np.ptp(q)
    n_beta, n_gamma = 65, 129
    gamma = 2 * np.pi * np.arange(n_gamma) / n_gamma
    phase_states = np.exp(-1j * q_scaled[:, None] * gamma) / np.sqrt(len(SETS))
    exch = exchanges()
    best_value = np.inf
    for j in range(n_beta):
        beta = np.pi * j / n_beta
        c, s = np.cos(beta), -1j * np.sin(beta)
        states = phase_states.copy()
        for left, right in exch:
            lval, rval = states[left].copy(), states[right].copy()
            states[left] = c * lval + s * rval
            states[right] = c * rval + s * lval
        probabilities = abs(states)**2
        assert np.allclose(probabilities.sum(axis=0), 1.0, atol=1e-13)
        losses = q_scaled @ probabilities
        k = int(np.argmin(losses))
        if losses[k] < best_value:
            best_value, indices = losses[k], (j, k)
            distribution = probabilities[:, k]
    print(f'grid indices (beta,gamma)={indices}; <F>={f @ distribution:.12g}; '
          f'uniform <F>={f.mean():.12g}')
    print(f'P(true optimum)={distribution[SETS.index(s_f)]:.12g}; '
          f'P(surrogate optimum)={distribution[SETS.index(s_q)]:.12g}')


if __name__ == '__main__':
    for delta in ('0.001', '0.9'):
        ideal_grid(*scenario(delta))
        print()
