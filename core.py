"""Research prototype only: subgroup risk calibration for a prefit four-state model.
Run: python core.py. Demo uses simulated probability vectors, not CBC data.
Column order: neither, iron deficiency only, BTT only, both.
"""
import numpy as np
from scipy.stats import binom


def score(p, w=0.0):
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] != 4 or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError('Expected finite four-state probabilities summing to one.')
    if not np.isfinite(w) or w < 0:
        raise ValueError('w must be finite and nonnegative.')
    return p[:, 2] + (1 + w) * p[:, 3]


def rank_threshold(s, alpha, delta):
    """Largest admissible order-statistic rank; strict score < t is a miss."""
    s = np.sort(np.asarray(s, dtype=float))
    if not (0 < alpha < 1 and 0 < delta < 1) or not np.isfinite(s).all():
        raise ValueError('Invalid risk inputs or scores.')
    ranks = np.arange(1, len(s) + 1)
    ok = ranks[binom.cdf(ranks - 1, len(s), alpha) <= delta]
    if len(ok) == 0:
        return -np.inf, 0  # Refer everyone if calibration cannot certify a rank.
    k = int(ok[-1])
    return float(s[k - 1]), k


def calibrate(p, y, w, alpha=0.05, beta=0.02, delta=0.05):
    """y codes 0,1,2,3 are true four-state labels. Independent calibration only."""
    y = np.asarray(y)
    s = score(p, w)
    if len(y) != len(s) or not np.isin(y, [0, 1, 2, 3]).all():
        raise ValueError('Invalid labels.')
    t0, k0 = rank_threshold(s[y == 2], alpha, delta / 2)
    t1, k1 = rank_threshold(s[y == 3], beta, delta / 2)
    return min(t0, t1), (k0, k1)


def choose_weight(p, y, weights=(0, .25, .5, 1, 2, 3, 4)):
    """Pilot only: freeze w before touching final calibration data."""
    candidates = []
    for w in weights:
        t, _ = calibrate(p, y, w)
        candidates.append((np.mean(score(p, w) >= t), w))
    return min(candidates)[1]


def synthetic(rng, counts):
    """Illustrative data deliberately give coexistence probability useful signal."""
    pb_params = [(2, 15), (2.5, 8), (9, 2.5), (4, 5)]
    fraction_params = [(2, 8), (3, 7), (2, 12), (10, 2)]
    ps, ys = [], []
    for g, n in enumerate(counts):
        b = rng.beta(*pb_params[g], n)
        q = rng.beta(*fraction_params[g], n)
        # Non-carrier split is immaterial to the score; chosen for illustration.
        i = rng.beta(2 if g in (0, 2) else 8, 8 if g in (0, 2) else 2, n)
        ps.append(np.column_stack(((1-b)*(1-i), (1-b)*i, b*(1-q), b*q)))
        ys.append(np.full(n, g))
    return np.concatenate(ps), np.concatenate(ys)


def metrics(p, y, w, t):
    ref = score(p, w) >= t
    return [100*np.mean(~ref[y >= 2]), 100*np.mean(~ref[y == 2]),
            100*np.mean(~ref[y == 3]), 100*np.mean(ref)]


def main():
    rng = np.random.default_rng(2026)
    pilot = synthetic(rng, [3000, 2000, 800, 400])
    cal = synthetic(rng, [3000, 2000, 800, 400])
    test = synthetic(rng, [30000, 20000, 8000, 4000])
    w = choose_weight(*pilot)
    pooled_t, _ = rank_threshold(score(cal[0])[cal[1] >= 2], .05, .05)
    base_t, base_k = calibrate(*cal, 0)
    rescue_t, rescue_k = calibrate(*cal, w)
    print(f'Pilot-selected w={w}; subgroup ranks={rescue_k}')
    print('Method                       t      overall FNR  BTT-only FNR  both FNR  referral (%)')
    for name, weight, t in [('Default 0.5', 0, .5), ('Pooled calibration', 0, pooled_t),
                            ('Subgroup calibration', 0, base_t), ('CoRisk-BTT', w, rescue_t)]:
        m = metrics(*test, weight, t)
        print(f'{name:25} {t:7.3f} ' + ' '.join(f'{v:12.3f}' for v in m))
    print('Simulation only; no clinical validity or general superiority established.')


if __name__ == '__main__':
    main()
