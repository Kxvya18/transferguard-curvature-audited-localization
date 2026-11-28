"""Posterior distance from log-likelihood errors that differ across candidate sources (docs/theory.md, section 5b).

Exact posterior W_s ∝ pi_s L_s, approximation W~_s ∝ pi_s L~_s, error eps_s = log L~_s - log L_s.
Theorem 1(b) (proved and checked in theory.md) gives TV(W, W~) <= tanh(Delta / 4) with
Delta = max eps - min eps over the support, when L and L~ vanish on the same candidates.
Trimmed form (Theorem 1(a) applied to the split S / not S): for any set S of candidates on which
L and L~ are both positive,
    TV(W, W~) <= |W(S) - W~(S)| + W(S) tanh(Delta_S / 4) + W(not S),   Delta_S = osc of eps over S
(the three terms of Theorem 1(a) for the two groups S and not S: the group weights, the posterior
within S, which is Theorem 1(b), and at most 1 within not S).
`trimmed_bound` returns the smallest value over the sets S = the k candidates with the largest exact
posterior (k = 1, 2, ...) intersected with the common support. It needs no common support overall.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _post(loglik):
    out = np.zeros(len(loglik))
    ok = np.isfinite(loglik)
    if ok.any():
        out[ok] = np.exp(loglik[ok] - logsumexp(loglik[ok]))
    return out


def trimmed_bound(loglik_exact, loglik_approx) -> dict:
    """Uniform prior over the listed candidates. Returns the true TV, the best trimmed bound, its k,
    Delta over the chosen set, the largest |eps| there, and Delta over the whole common support."""
    a, b = np.asarray(loglik_exact, float), np.asarray(loglik_approx, float)
    W, Wt = _post(a), _post(b)
    tv = 0.5 * np.abs(W - Wt).sum()
    both = np.isfinite(a) & np.isfinite(b)
    order = [i for i in np.argsort(-W) if both[i]]
    best = {"bound": 1.0, "k": 0, "Delta_S": np.nan, "max|eps|_S": np.nan}
    eps = np.where(both, b - a, np.nan)
    for k in range(1, len(order) + 1):
        S = np.array(order[:k])
        delta = float(eps[S].max() - eps[S].min())
        out_w, out_wt = 1 - W[S].sum(), 1 - Wt[S].sum()
        value = out_w + abs(out_w - out_wt) + W[S].sum() * np.tanh(delta / 4)
        if value < best["bound"]:
            best = {"bound": float(value), "k": k, "Delta_S": delta, "max|eps|_S": float(np.abs(eps[S]).max())}
    full = float(np.nanmax(eps) - np.nanmin(eps)) if both.any() else np.nan
    return {"TV": float(tv), **best, "Delta all": full, "support mismatch": int(np.sum(np.isfinite(a) != np.isfinite(b)))}
