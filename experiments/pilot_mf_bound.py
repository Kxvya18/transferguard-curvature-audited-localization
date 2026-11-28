"""Step 2 pilot (docs/theory.md section 6; rule fixed in docs/ieee_trans_review.md section 12): how tight
is the computable bound on mean field's error, on real networks, with the true start and rate given?

Outbreaks: the first <count> of the BP comparison (seed 101, true rate, 10% observers), so they are the
same outbreaks as every main table. Prior: uniform over the people with a contact at the true start
(as the simulator draws the source). Per outbreak:
  - marginals of the true source: exact by Monte Carlo (20,000 runs), MF, message passing (DMP),
    and the bound E; validity = E >= exact error - 4 MC standard errors everywhere;
  - eps_bound(s) for every candidate s; P(A) = chance of >= 3 infected observers (Monte Carlo);
  - posteriors over candidates: exact likelihood by particle filter (twice, for its own noise),
    MF and DMP without floor; TV(MF, exact), TV(DMP, exact), TV(exact run 1, run 2);
  - the posterior bound 3 * mean(eps_bound) / P(A) (valid for the mean over outbreaks of TV(MF, exact)).

Run:  SHARD=i/n python -m experiments.pilot_mf_bound <network> <count>
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from scipy.special import logsumexp

from experiments.benchmark_localization import DATASETS, PROJECT_ROOT
from localization import exact_is
from localization.mf_bound import bound, dmp_marginals, mf_observation_logprob, suffix_tables
from localization.spread import simulate_outbreak, spread

RUNS, ACCEPT_RUNS, PARTICLES = 20_000, 2_000, 1_000


def posterior(loglik):
    loglik = np.asarray(loglik, dtype=float)
    if not np.isfinite(loglik).any():
        return np.full(len(loglik), np.nan)
    return np.exp(loglik - logsumexp(loglik))


def tv(a, b):
    return float(0.5 * np.abs(a - b).sum()) if np.all(np.isfinite(a)) and np.all(np.isfinite(b)) else None


def rank(post, k):
    return float(1 + np.sum(post > post[k]) + 0.5 * (np.sum(post == post[k]) - 1))


def main(name, count):
    loader, p, horizon, _ = DATASETS[name]
    graph = loader(101)
    rng = np.random.default_rng(101)
    sim = np.random.default_rng(2701)
    shard, shards = map(int, os.environ.get("SHARD", "0/1").split("/"))
    folder = PROJECT_ROOT / "outputs" / "pilot_mf_bound"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name.replace(' ', '_')}_shard{shard}of{shards}.jsonl"
    done = 0
    while done < count:
        ob = simulate_outbreak(graph, rng, p, horizon, 0.1)
        if ob is None:
            continue
        if done % shards != shard:
            done += 1
            continue
        start = time.time()
        tau, t_obs, n = ob.t_start, ob.t_observe, graph.n_nodes
        observers, reports = ob.observers, ob.observed_times.astype(int)
        candidates = np.unique(graph.windows[tau].ravel()).astype(int)
        H = suffix_tables(graph, tau, t_obs - 1, p)
        # true source: marginals
        b_true = bound(graph, ob.source, tau, t_obs, p, observers, H)
        first = np.full((RUNS, n), np.inf)
        first[:, ob.source] = tau
        T = spread(graph, first, tau, t_obs, p, sim)
        P = np.array([(T <= t).mean(axis=0) for t in range(tau, t_obs)])
        se = np.sqrt(P * (1 - P) / RUNS)
        err = b_true["q"] - P
        m = dmp_marginals(graph, ob.source, tau, t_obs - 1, p)
        row = {"network": name, "outbreak": done, "n": n, "candidates": len(candidates), "horizon": horizon,
               "MF max error": float(err.max()), "MF mean error": float(err.mean()),
               "MP max error": float(np.abs(m - P).max()), "MP mean error": float(np.abs(m - P).mean()),
               "bound max": float(b_true["E"].max()), "bound mean": float(b_true["E"].mean()),
               "bound violations": int(np.sum(b_true["E"] < err - 4 * se - 1e-6)),
               "Lemma 1 violations": int(np.sum(err < -4 * se - 1e-6))}
        # candidates: eps bound, acceptance, likelihoods
        eps, accept, mf_ll, mp_ll, pf1, pf2 = [], [], [], [], [], []
        counts = exact_is.contact_counts(graph, tau, t_obs)
        for s in candidates:
            b = b_true if s == ob.source else bound(graph, int(s), tau, t_obs, p, observers, H)
            eps.append(b["eps"])
            mf_ll.append(mf_observation_logprob(b["q"], tau, t_obs, observers, reports))
            ms = dmp_marginals(graph, int(s), tau, t_obs - 1, p)
            mp_ll.append(mf_observation_logprob(np.clip(ms, 0, 1), tau, t_obs, observers, reports))
            first = np.full((ACCEPT_RUNS, n), np.inf)
            first[:, s] = tau
            Ts = spread(graph, first, tau, t_obs, p, sim)
            accept.append(float((np.sum(Ts[:, observers] < t_obs, axis=1) >= 3).mean()))
            pf1.append(exact_is.log_likelihood(graph, ob, int(s), tau, p, PARTICLES, sim, counts)[0])
            pf2.append(exact_is.log_likelihood(graph, ob, int(s), tau, p, PARTICLES, sim, counts)[0])
        k = int(np.flatnonzero(candidates == ob.source)[0])
        post_mf, post_mp, post_1, post_2 = map(posterior, (mf_ll, mp_ll, pf1, pf2))
        PA = float(np.mean(accept))
        row.update({"eps bound mean": float(np.mean(eps)), "eps bound true source": float(b_true["eps"]),
                    "eps joint true source": float(b_true["eps joint"]), "P(A)": PA,
                    "posterior bound": float(3 * np.mean(eps) / PA) if PA > 0 else None,
                    "TV(MF, exact)": tv(post_mf, post_1), "TV(MP, exact)": tv(post_mp, post_1),
                    "TV(exact, exact rerun)": tv(post_1, post_2),
                    "rank MF": rank(post_mf, k), "rank MP": rank(post_mp, k), "rank exact": rank(post_1, k),
                    "seconds": time.time() - start,
                    # per-candidate log-likelihoods (true source at index "source index"), for later analysis
                    "source index": k, "loglik MF": [float(x) for x in mf_ll], "loglik MP": [float(x) for x in mp_ll],
                    "loglik exact 1": [float(x) for x in pf1], "loglik exact 2": [float(x) for x in pf2]})
        with path.open("a") as h:
            h.write(json.dumps(row) + "\n")
        print(done, {key: (round(v, 4) if isinstance(v, float) else v) for key, v in row.items()}, flush=True)
        done += 1


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
