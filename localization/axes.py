"""Two-axis error of a localizer against the exact posterior (docs/ieee_trans_review.md section 15).

Every localizer here gives, for each grid point g = (start, rate), a weight W~_g and a posterior over
people pi~_g; its answer is P~(s) = sum_g W~_g pi~_g(s). With the exact W, pi, P (same model, grid and
uniform prior), Theorem 1(a) gives
    TV(P, P~) <= TV(W, W~) + sum_g W_g TV(pi_g, pi~_g)  =  axis 1 (weights over guesses)
                                                         + axis 2 (people within a guess).
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def from_table(loglik: np.ndarray):
    """Weights and per-guess posteriors from a table loglik[g, s] (uniform prior). Guesses or people
    with -inf get 0."""
    loglik = np.asarray(loglik, float)
    row = np.array([logsumexp(r) if np.isfinite(r).any() else -np.inf for r in loglik])
    w = np.zeros(len(row))
    ok = np.isfinite(row)
    if ok.any():
        w[ok] = np.exp(row[ok] - logsumexp(row[ok]))
    pi = np.zeros_like(loglik)
    for g in np.flatnonzero(ok):
        pi[g] = np.exp(loglik[g] - row[g])
    return w, pi


def normalize_rows(pi: np.ndarray) -> np.ndarray:
    pi = np.clip(np.nan_to_num(np.asarray(pi, float)), 0, None)
    total = pi.sum(axis=1, keepdims=True)
    return np.divide(pi, total, out=np.zeros_like(pi), where=total > 0)


def weights_from_log(log_w: np.ndarray) -> np.ndarray:
    log_w = np.asarray(log_w, float)
    w = np.zeros(len(log_w))
    ok = np.isfinite(log_w)
    if ok.any():
        w[ok] = np.exp(log_w[ok] - logsumexp(log_w[ok]))
    return w


def axes(w, pi, w_t, pi_t) -> dict:
    """axis 1, axis 2, their sum, and the true TV(P, P~)."""
    tv = lambda a, b: 0.5 * np.abs(a - b).sum()
    P, Pt = w @ pi, w_t @ pi_t
    a1 = tv(w, w_t)
    a2 = float(sum(w[g] * tv(pi[g], pi_t[g]) for g in range(len(w)) if w[g] > 0))
    return {"axis 1": float(a1), "axis 2": a2, "bound": float(a1 + a2), "TV": float(tv(P, Pt))}


def compose(w, pi) -> np.ndarray:
    return w @ pi
