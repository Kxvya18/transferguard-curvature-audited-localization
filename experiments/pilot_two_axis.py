"""Two-axis pilot (rule: docs/ieee_trans_review.md section 15). Start and rate unknown.

Outbreaks: the first <count> of the BP comparison (seed 101, true rate, 10% observers). For each, the
table of likelihoods over grid points (8 start times x 5 rates) and people is built for:
  exact (particle filter, 2 halves of 500 particles, averaged), mean field (MF), message passing (MP),
  belief propagation (BP, damping 0.8: weights from the Bethe evidence, per-guess posteriors from
  the normalized seed marginals).
Derived localizers (weights from one, per-guess posteriors from another): hybrid (MF weights, BP
people), swap (BP weights, MF people), MF weights + exact people, exact weights + MF people,
two-stage (MF weights; exact people within MF's top 10, as localization/two_stage.py).
Per localizer: axis 1, axis 2, TV to the exact posterior, and the rank of the true source.
The exact-half-1 vs half-2 comparison gives the particle filter's own noise on both axes.

Run:  SHARD=i/n python -m experiments.pilot_two_axis <network> <count>
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from scipy.special import logsumexp

from experiments.benchmark_localization import DATASETS, PROJECT_ROOT, rank_of_source
from localization import estimators as est
from localization import exact_is
from localization.axes import axes, compose, from_table, normalize_rows, weights_from_log
from localization.belief_propagation import bp_scores
from localization.mean_field import _start_times, mean_field_loglik, message_passing_loglik
from localization.spread import simulate_outbreak

PROBS = (0.1, 0.3, 0.5, 0.7, 0.9)
HALF = 500


def rank(P, source):
    return rank_of_source(np.where(P > 0, np.log(np.maximum(P, 1e-300)), est.INFEASIBLE), source)


def two_stage_pi(w_mf, pi_mf, pi_ex, k=10):
    """MF's per-guess posteriors with the exact ones inside MF's top k (MF score), mass preserved."""
    top = np.argsort(-(w_mf @ pi_mf))[:k]
    out = pi_mf.copy()
    for g in range(len(w_mf)):
        share = pi_mf[g, top].sum()
        inside = pi_ex[g, top]
        if inside.sum() > 0 and share > 0:
            out[g, top] = share * inside / inside.sum()
    return out


def main(name, count):
    loader, p, horizon, lookback = DATASETS[name]
    graph = loader(101)
    rng = np.random.default_rng(101)
    shard, shards = map(int, os.environ.get("SHARD", "0/1").split("/"))
    folder = PROJECT_ROOT / "outputs" / "pilot_two_axis"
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
        sim = np.random.default_rng(9000 + done)  # same particle-filter seeds as pilot_bayes_limit
        ctx = est.build_context(graph, ob, lookback)
        n = graph.n_nodes
        start = time.time()
        mf = mean_field_loglik(ctx, prob_grid=PROBS, n_start_times=8)
        mp = message_passing_loglik(ctx, prob_grid=PROBS, n_start_times=8)
        bp_ll, bp_seed, bp_err = bp_scores(ctx, prob_grid=PROBS, n_start_times=8, damping=0.8, parts=True)
        t_approx = time.time() - start
        starts = _start_times(ctx, 8)
        cands = np.flatnonzero(np.isfinite(mf).any(axis=0))
        counts = exact_is.contact_counts(graph, int(starts.min()), ob.t_observe)
        h1 = np.full((len(starts) * len(PROBS), n), -np.inf)
        h2 = np.full_like(h1, -np.inf)
        g = 0
        for tau in starts:
            for q in PROBS:
                for s in cands:
                    h1[g, s] = exact_is.log_likelihood(graph, ob, int(s), int(tau), q, HALF, sim, counts)[0]
                    h2[g, s] = exact_is.log_likelihood(graph, ob, int(s), int(tau), q, HALF, sim, counts)[0]
                g += 1
        ex = np.logaddexp(h1, h2) - np.log(2.0)
        t_exact = time.time() - start - t_approx
        w_ex, pi_ex = from_table(ex)
        w_mf, pi_mf = from_table(mf)
        w_mp, pi_mp = from_table(mp)
        if len(bp_ll) == len(mf):
            w_bp, pi_bp = weights_from_log(bp_ll), normalize_rows(np.exp(bp_seed))
            pi_bp[:, ctx.graph.join > int(ctx.infected_times.min())] = 0.0
            pi_bp = normalize_rows(pi_bp)
        else:  # a guess without contacts was skipped by BP: no BP-based rows for this outbreak
            w_bp = pi_bp = None
        methods = {"MF": (w_mf, pi_mf), "MP": (w_mp, pi_mp),
                   "MF weights + exact people": (w_mf, pi_ex), "Exact weights + MF people": (w_ex, pi_mf),
                   "Two-stage": (w_mf, two_stage_pi(w_mf, pi_mf, pi_ex))}
        if w_bp is not None:
            methods.update({"BP": (w_bp, pi_bp), "Hybrid (MF weights, BP people)": (w_mf, pi_bp),
                            "Swap (BP weights, MF people)": (w_bp, pi_mf)})
        w1, pi1 = from_table(h1)
        w2, pi2 = from_table(h2)
        row = {"network": name, "outbreak": done, "candidates": int(len(cands)),
               "rank Exact": rank(compose(w_ex, pi_ex), ob.source),
               "noise (half 1 vs half 2)": axes(w1, pi1, w2, pi2),
               "BP not converged (share of guesses)": float(np.mean(np.asarray(bp_err) > 1e-6)) if len(bp_err) else None,
               "seconds approx": t_approx, "seconds exact": t_exact, "methods": {}}
        for label, (w_t, pi_t) in methods.items():
            row["methods"][label] = {**axes(w_ex, pi_ex, w_t, pi_t), "rank": rank(compose(w_t, pi_t), ob.source)}
        with path.open("a") as h:
            h.write(json.dumps(row) + "\n")
        print(done, {k: v for k, v in row.items() if k != "methods"}, {k: round(v["bound"], 3) for k, v in row["methods"].items()}, flush=True)
        done += 1


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
