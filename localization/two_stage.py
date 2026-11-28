"""Two-stage localizer: mean-field weights over (start, rate), exact re-ranking of the top candidates.

Theorem 1(a) (docs/theory.md) splits the distance between the exact posterior over sources and an
approximation into (1) the distance between their weights over the (start, rate) grid and (2) the
weighted distance between their per-grid-point posteriors. The experiments (X1, X2) show that
mean field's weights are reliable (term 1), and the Step 2 pilot (review 12.2) shows that its
per-grid-point posteriors are not always (term 2: told the truth, MF trails the exact likelihood on
Primary school, CollegeMsg, High school). So:

  stage 1  mean field: log-likelihood ll[g, s] for every grid point g = (start, rate) and person s;
           weights W_g ∝ sum_s exp(ll[g, s]) (uniform prior); per-grid posteriors pi_g(s).
  stage 2  for the grid points G* holding `mass` of the weight (at most `max_grid`) and the `k`
           people with the highest mean-field score, the exact likelihood L(s | g) is estimated by
           the particle filter (localization/exact_is.py, unbiased). Within the top k, pi_g is
           replaced by pi_g(top k) * L(s | g) / sum_{top k} L(. | g); everything else stays as mean field.
  score    P(s) = sum_g W_g pi_g(s).

The weights are never taken from the particle filter: its evidence is noisy, and the weights are the
part mean field already gets right.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.special import logsumexp

from . import exact_is
from .estimators import INFEASIBLE
from .mean_field import _start_times, mean_field_loglik

PROBS = (0.1, 0.3, 0.5, 0.7, 0.9)


def two_stage(ctx, ks=(10,), mass=0.9, max_grid=8, particles=1000, rng=None, prob_grid=PROBS, n_start_times=8):
    """Scores (log P(s)) for each k in `ks` (the particle filter runs once, on the largest k), the
    mean-field score, and timings."""
    rng = rng or np.random.default_rng(0)
    graph, ob = ctx.graph, ctx.outbreak
    start = time.time()
    ll = mean_field_loglik(ctx, prob_grid=prob_grid, n_start_times=n_start_times)
    starts = _start_times(ctx, n_start_times)
    grid = [(int(tau), float(p)) for tau in starts for p in prob_grid]  # row order of mean_field_loglik
    log_w = np.array([logsumexp(row) if np.isfinite(row).any() else -np.inf for row in ll])
    w = np.exp(log_w - logsumexp(log_w))
    mf_score = logsumexp(ll, axis=0)
    t_mf = time.time() - start
    # per-grid posteriors
    pi = np.zeros_like(ll)
    for g in range(len(grid)):
        if np.isfinite(log_w[g]):
            pi[g] = np.exp(ll[g] - log_w[g])
    order = np.argsort(-w)
    chosen = [int(order[0])]
    for g in order[1:]:
        if w[chosen].sum() >= mass or len(chosen) >= max_grid or w[g] == 0:
            break
        chosen.append(int(g))
    feasible = np.flatnonzero(np.isfinite(mf_score))
    top = feasible[np.argsort(-mf_score[feasible])][: max(ks)]
    start = time.time()
    counts = exact_is.contact_counts(graph, int(min(grid[g][0] for g in chosen)), ob.t_observe)
    pf = np.full((len(grid), len(top)), -np.inf)
    for g in chosen:
        tau, p = grid[g]
        for i, s in enumerate(top):
            pf[g, i] = exact_is.log_likelihood(graph, ob, int(s), tau, p, particles, rng, counts)[0]
    t_pf = time.time() - start
    scores = {}
    for k in ks:
        post = (w[:, None] * pi).sum(axis=0)
        sub = top[:k]
        for g in chosen:
            row = pf[g, :k]
            if not np.isfinite(row).any():
                continue
            share = pi[g, sub].sum()
            replaced = share * np.exp(row - logsumexp(row))
            post[sub] += w[g] * (replaced - pi[g, sub])
        post = np.maximum(post, 0.0)
        scores[k] = np.where(post > 0, np.log(np.maximum(post, 1e-300)), INFEASIBLE)
    return {"scores": scores, "mean field": np.where(np.isfinite(mf_score), mf_score, INFEASIBLE),
            "grid points re-ranked": len(chosen), "weight re-ranked": float(w[chosen].sum()),
            "seconds MF": t_mf, "seconds PF": t_pf, "top": top}
