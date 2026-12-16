"""The exact posterior under the stage-3 departures (docs/ieee_trans_review.md section 19.15).

Three departures from the SI model the localizers assume. Each has a known law, and the exact
filter here uses it, so the posterior is still the Bayes posterior of the model that made the data:

- recovery (SIR): after each window in which an infected person is infectious, they recover with
  probability `recovery` and stop spreading;
- uneven rates: each person's transmission probability is p x f, with f lognormal (mean 1, sd of
  log f = `sigma`), capped at 0.99;
- report delays: an infected observer reports D windows late, D uniform on 0 .. `delay`; a report
  that would fall at or after the observation time reads "healthy".

Same SI semantics as `spread.spread` and `exact_is`: a person infected at window t can pass it on
in window t, and the contact is then infected at t + 1. With no departure, `log_likelihood` is the
same algorithm as `exact_is.log_likelihood`.

The filter keeps each person's latent state (recovered or not, factor f) per particle and draws it
from the model, so the weights only count the observed events. That keeps the estimate unbiased.
`experiments.routec3 tiny` checks this against brute-force simulation on tiny graphs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.special import logsumexp

from .exact_is import contact_counts
from .spread import Outbreak

CAP = 0.99


@dataclass(frozen=True)
class Departure:
    recovery: float = 0.0  # per-window recovery probability of an infectious person
    sigma: float = 0.0  # sd of log f, the per-person factor on the transmission probability
    delay: int = 0  # reports are late by 0 .. delay windows, uniformly


def person_rates(p, dep, rng, shape):
    """Transmission probability of each person (one row per run or particle)."""
    if not dep.sigma:
        return np.full(shape, float(p))
    f = rng.lognormal(-dep.sigma ** 2 / 2, dep.sigma, shape)  # mean 1
    return np.minimum(p * f, CAP)


def run_many(graph, rng, p, source, t_begin, t_end, dep, runs):
    """Infection times (runs x n) of `runs` independent outbreaks from one source."""
    n = graph.n_nodes
    rate = person_rates(p, dep, rng, (runs, n))
    times = np.full((runs, n), np.inf)
    times[:, source] = t_begin
    recovered = np.zeros((runs, n), dtype=bool)
    for t in range(t_begin, t_end):
        infectious = (times <= t) & ~recovered
        c = graph.windows[t]
        if len(c):
            u, v = np.r_[c[:, 0], c[:, 1]], np.r_[c[:, 1], c[:, 0]]
            hit = infectious[:, u] & (times[:, v] > t + 1) & (rng.random((runs, len(u))) < rate[:, u])
            rows, cols = np.nonzero(hit)
            np.minimum.at(times, (rows, v[cols]), t + 1)
        if dep.recovery:
            recovered |= infectious & (rng.random((runs, n)) < dep.recovery)
    return times


def reports(times, t_observe, dep, rng):
    """What the observers report: infection time plus the delay, or t_observe if that is not before it."""
    late = times + (rng.integers(0, dep.delay + 1, times.shape) if dep.delay else 0)
    return np.where(late < t_observe, late, t_observe).astype(float)


def simulate(graph, rng, p, horizon, observer_fraction, dep, min_infected_observers=3, max_tries=200):
    """One any-start outbreak under `dep`, observed sparsely (at least 3 observers report infected)."""
    n = graph.n_nodes
    n_obs = max(int(round(observer_fraction * n)), min_infected_observers)
    for _ in range(max_tries):
        t_start = int(rng.integers(0, graph.n_windows - horizon))
        active = np.flatnonzero(graph.join <= t_start)
        if not len(active):
            continue
        source = int(rng.choice(active))
        t_observe = t_start + horizon
        times = run_many(graph, rng, p, source, t_start, t_observe, dep, 1)[0]
        observers = rng.choice(n, size=n_obs, replace=False)
        seen = reports(times[observers], t_observe, dep, rng)
        if np.sum(seen < t_observe) >= min_infected_observers:
            return Outbreak(source, t_start, t_observe, observers, seen)
    return None


def log_likelihood(graph, outbreak, source, start, p, particles, rng, dep, counts=None):
    """log of the estimated P(reports | source, start, p, dep); -inf if impossible. Returns (value, final ESS share)."""
    n, t_obs, M = graph.n_nodes, outbreak.t_observe, dep.delay
    observers, y = outbreak.observers, outbreak.observed_times.astype(int)
    begin = max(int(start), int(graph.join[source]))
    if begin >= t_obs:
        return -np.inf, 0.0
    log_z = 0.0
    own = np.flatnonzero(observers == source)
    if len(own):  # the source is infected at `begin`; its report must fit a delay
        d = y[own[0]] - begin
        if y[own[0]] < t_obs:
            if not 0 <= d <= M:
                return -np.inf, 0.0
            log_z -= np.log(M + 1)
        else:
            late = M - (t_obs - begin) + 1  # delays that push the report past t_obs
            if late <= 0:
                return -np.inf, 0.0
            log_z += np.log(late / (M + 1))
    others = observers != source
    if np.any((y <= begin) & others):  # someone else reported infected at or before the start
        return -np.inf, 0.0
    counts = counts if counts is not None else contact_counts(graph, begin, t_obs)
    report = np.full(n, -1)  # report time of each observer other than the source; -1 for everyone else
    report[observers[others]] = y[others]
    infected = np.zeros((particles, n), dtype=bool)
    infected[:, source] = True
    recovered = np.zeros((particles, n), dtype=bool)
    log1m = np.log1p(-person_rates(p, dep, rng, (particles, n)))  # log(1 - transmission probability) per person
    log_w = np.zeros(particles)
    for t in range(begin, t_obs - 1):  # infections at t + 1 <= t_obs - 1 matter; later ones look healthy
        tau = t + 1
        # what each person may do at time tau, and the weight of an infection that the model draws
        reported = (report >= 0) & (report < t_obs)
        healthy = report == t_obs
        natural = (report < 0) | (reported & (report - M <= tau) & (tau < report)) | (healthy & (tau >= t_obs - M))
        forced_at = reported & (report == tau)
        must_escape = (report >= 0) & ~natural & ~forced_at
        with np.errstate(divide="ignore"):
            natural_w = np.where(reported, -np.log(M + 1), 0.0)
            natural_w = np.where(healthy, np.log(np.clip(M - (t_obs - tau) + 1, 0, None) / (M + 1)), natural_w)
        c = counts.get(t)
        infectious = infected & ~recovered
        if c is not None:
            escape_log = (sp.csr_matrix(np.where(infectious, log1m, 0.0)) @ c).toarray()  # log P(escape this window)
        else:
            escape_log = np.zeros((particles, n))
        susceptible = ~infected
        catch = susceptible & natural[None, :] & (rng.random((particles, n)) >= np.exp(escape_log))
        forced = susceptible & forced_at[None, :]
        stay = susceptible & must_escape[None, :]
        with np.errstate(divide="ignore"):
            log_w += np.where(forced, np.log(-np.expm1(escape_log)) - np.log(M + 1), 0.0).sum(axis=1)
        log_w += np.where(stay, escape_log, 0.0).sum(axis=1)
        log_w += np.where(catch, natural_w[None, :], 0.0).sum(axis=1)
        if dep.recovery:
            recovered |= infectious & (rng.random((particles, n)) < dep.recovery)
        infected |= catch | forced
        alive = np.isfinite(log_w)
        if not alive.any():
            return -np.inf, 0.0
        w = np.exp(log_w - log_w[alive].max())
        ess = w.sum() ** 2 / (w ** 2).sum()
        if ess < particles / 2:
            log_z += logsumexp(log_w) - np.log(particles)
            pick = rng.choice(particles, size=particles, p=w / w.sum())
            infected, recovered, log1m = infected[pick], recovered[pick], log1m[pick]
            log_w = np.zeros(particles)
    alive = np.isfinite(log_w)
    if not alive.any():
        return -np.inf, 0.0
    w = np.exp(log_w - log_w[alive].max())
    return log_z + logsumexp(log_w) - np.log(particles), float(w.sum() ** 2 / (w ** 2).sum() / particles)
