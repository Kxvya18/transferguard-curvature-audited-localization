"""Steered particle filter for the exact likelihood P(reports | source, start, p) (review section 17).

Same model, forcing of observers and resampling as localization/exact_is.py. The one change: a
person who could be infected in a window (not an observer, at least one infectious contact) is
infected with a tilted probability
    q' = q L / (q L + 1 - q),   q = 1 - (1 - p)^k   (the model's chance; k infectious contacts),
and the run's weight is multiplied by q / q' if infected, by (1 - q) / (1 - q') if not. That keeps
the estimate unbiased for any L > 0, so L only changes the variance. L is the factor by which the
infection raises the chance of reaching, in time, the observers still to be reported infected,
times the chance that it does not reach those reported healthy. Both chances come from
`reach_tables`, a backward mean-field pass over the contacts.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from localization.exact_is import contact_counts  # noqa: F401  (same contact format)

CLIP = 8.0  # |log L| is capped; any finite L keeps the estimate unbiased
EPS = 1e-9


def reach_tables(graph, outbreak, t_begin, p, counts):
    """Backward pass, for t = t_begin .. t_obs - 1 (row t - t_begin):
    reach[t] (n x O): chance that a person infected by window t passes the infection on so that infected
        observer j is infected at its report time y_j (1 at (o_j, y_j); 0 for t > y_j);
    log_safe[t] (n): sum over observers reported healthy of log(1 - chance of reaching them by t_obs - 1).
    Contacts of window t infect at t + 1; infections at t_obs or later look healthy."""
    n, t_obs = graph.n_nodes, outbreak.t_observe
    obs, y = outbreak.observers, outbreak.observed_times.astype(int)
    hit = y < t_obs
    targets, ty, healthy = obs[hit], y[hit], obs[~hit]
    last = t_obs - 1
    steps = last - t_begin + 1
    reach = np.zeros((steps, n, len(targets)))
    log_safe = np.zeros((steps, n))
    r = np.zeros((n, len(targets)))
    h = np.zeros((n, len(healthy)))
    j = np.arange(len(targets))
    for t in range(last, t_begin - 1, -1):
        c = counts.get(t)
        if t < last and c is not None:  # from R(., t + 1) to R(., t)
            r = 1 - (1 - r) * np.exp(c @ np.log1p(-p * np.minimum(r, 1 - EPS)))
            h = 1 - (1 - h) * np.exp(c @ np.log1p(-p * np.minimum(h, 1 - EPS)))
        r[:, ty < t] = 0.0  # already reported: nothing left to reach
        r[targets, j] = (ty == t).astype(float)  # an observer counts only if infected exactly at its report
        h[healthy, np.arange(len(healthy))] = 1.0
        reach[t - t_begin] = r
        log_safe[t - t_begin] = np.log1p(-np.minimum(h, 1 - EPS)).sum(axis=1)
    return {"t_begin": t_begin, "reach": reach, "log_safe": log_safe, "ty": ty}


def log_likelihood(graph, outbreak, source, start, p, particles, rng, counts, tables):
    """log of the estimated P(reports | source, start, p); -inf if impossible. Returns (value, final ESS share).
    `tables` from reach_tables with the same p and t_begin <= start."""
    n, t_obs = graph.n_nodes, outbreak.t_observe
    observers, y = outbreak.observers, outbreak.observed_times.astype(int)
    begin = max(int(start), int(graph.join[source]))
    if begin >= t_obs:
        return -np.inf, 0.0
    own = np.flatnonzero(observers == source)
    if len(own) and y[own[0]] != begin:
        return -np.inf, 0.0
    if np.any((y <= begin) & (observers != source)):
        return -np.inf, 0.0
    t0 = tables["t_begin"]
    is_observer = np.zeros(n, dtype=bool)
    is_observer[observers] = True
    must_infect_at = np.full(n, -1)
    must_infect_at[observers[y < t_obs]] = y[y < t_obs]
    infected = np.zeros((particles, n), dtype=bool)
    infected[:, source] = True
    log_w = np.zeros(particles)
    log_z = 0.0
    log1mp = np.log1p(-p)
    for t in range(begin, t_obs - 1):
        c = counts.get(t)
        k = (infected.astype(np.float64) @ c.toarray()) if c is not None and n <= 3000 and False else (
            np.asarray((c.T @ infected.T.astype(np.float64)).T) if c is not None else np.zeros((particles, n)))
        susceptible = ~infected
        escape_log = k * log1mp
        # steered proposal for everyone who is not an observer
        catch = np.zeros_like(infected)
        pi, vi = np.nonzero(susceptible & ~is_observer[None, :] & (k > 0))
        if len(pi):
            q = -np.expm1(escape_log[pi, vi])
            log_l = tables["log_safe"][t + 1 - t0][vi].copy()
            pending = tables["ty"] >= t + 2
            if pending.any():
                l1m = np.log1p(-np.minimum(tables["reach"][t + 1 - t0][:, pending], 1 - EPS))  # n x O'
                miss = (infected.astype(np.float64) @ l1m)[pi]  # log P(no current infection reaches j)
                before = np.log(np.maximum(-np.expm1(miss), EPS))
                after = np.log(np.maximum(-np.expm1(miss + l1m[vi]), EPS))
                log_l += (after - before).sum(axis=1)
            tilt = q * np.exp(np.clip(log_l, -CLIP, CLIP))
            q2 = tilt / (tilt + 1 - q)
            got = rng.random(len(pi)) < q2
            with np.errstate(divide="ignore", invalid="ignore"):
                step = np.where(got, np.log(q) - np.log(q2), np.log1p(-q) - np.log1p(-q2))
            np.add.at(log_w, pi, step)
            catch[pi[got], vi[got]] = True
        # observers: forced, exactly as in exact_is
        forced_now = (must_infect_at == t + 1)[None, :] & susceptible
        stay = susceptible & is_observer[None, :] & ~forced_now
        with np.errstate(divide="ignore"):
            log_w += np.where(forced_now, np.log(-np.expm1(escape_log)), 0.0).sum(axis=1)
        log_w += np.where(stay, escape_log, 0.0).sum(axis=1)
        infected |= catch | forced_now
        alive = np.isfinite(log_w)
        if not alive.any():
            return -np.inf, 0.0
        w = np.exp(log_w - log_w[alive].max())
        ess = w.sum() ** 2 / (w ** 2).sum()
        if ess < particles / 2:
            log_z += logsumexp(log_w) - np.log(particles)
            pick = rng.choice(particles, size=particles, p=w / w.sum())
            infected = infected[pick]
            log_w = np.zeros(particles)
    alive = np.isfinite(log_w)
    if not alive.any():
        return -np.inf, 0.0
    w = np.exp(log_w - log_w[alive].max())
    return log_z + logsumexp(log_w) - np.log(particles), float(w.sum() ** 2 / (w ** 2).sum() / particles)
