"""Exact check of every inequality in localization/mf_bound.py and docs/theory.md section 6, on tiny
temporal graphs where all transmission coins can be enumerated (no Monte Carlo error).

Checked per instance and per source s (uniform prior over the people with a contact at tau = 0):
  L1  q >= P                                  (Lemma 1)
  B1  E >= q - P                              (marginal error bound)
  B2  eps_bound(s) >= TV(exact law of reports, MF product law)
  P1  E_{D | A} TV(exact posterior, MF posterior) <= 2 TV(J_A, J~_A) <= 3 eps_exact / P(A) <= 3 eps_bound / P(A)
      (A = at least one observer infected; J, J~ = joint laws of (source, reports) under the prior)
  D1  on instances whose contacts form a forest: dynamic message passing marginals = P (reported, not assumed)
Any violation is printed and counted; the script exits with status 1 if any L1/B1/B2/P1 check fails.

Run:  python -m experiments.verify_mf_bound [instances] [seed]
"""
from __future__ import annotations

import itertools
import json
import sys
from collections import defaultdict

import numpy as np

from experiments.benchmark_localization import PROJECT_ROOT
from localization.mf_bound import bound, dmp_marginals, mf_observation_logprob, suffix_tables
from localization.temporal_graph import TemporalGraph, _join_times

TOL = 1e-6  # float32 suffix tables


def random_graph(rng, tree: bool):
    while True:
        n, T = int(rng.integers(4, 8)), int(rng.integers(3, 7))
        if tree:
            edges = [(int(rng.integers(v)), v) for v in range(1, n)]  # random recursive tree
        else:
            edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < 0.5]
        if not edges:
            continue
        windows = []
        for _ in range(T):
            pick = [e for e in edges if rng.random() < 0.4]
            windows.append(np.array(sorted({tuple(sorted(e)) for e in pick}), dtype=np.int64).reshape(-1, 2))
        k = sum(len(w) for w in windows)
        if 3 <= k <= 7 and len(windows[0]):  # <= 14 coins
            return TemporalGraph("tiny", n, windows, _join_times(n, windows))


def enumerate_times(graph, source, p):
    """All coin configurations: infection times (configs x n) and their probabilities."""
    coins = [(t, int(u), int(v)) for t, w in enumerate(graph.windows) for a, b in w for u, v in ((a, b), (b, a))]
    K, n, T = len(coins), graph.n_nodes, graph.n_windows
    bits = np.array(list(itertools.product([0, 1], repeat=K)), dtype=bool).reshape(-1, K)
    prob = np.prod(np.where(bits, p, 1 - p), axis=1)
    times = np.full((len(bits), n), np.inf)
    times[:, source] = 0
    for t in range(T):
        now = times.copy()
        for k, (r, u, v) in enumerate(coins):
            if r == t:
                hit = bits[:, k] & (now[:, u] <= t) & (times[:, v] > t + 1)
                times[hit, v] = t + 1
    return times, prob


def main(instances=300, seed=7):
    rng = np.random.default_rng(seed)
    fails = defaultdict(int)
    worst = defaultdict(float)
    tight = []
    dmp_err = []
    out = PROJECT_ROOT / "outputs" / "theory_checks"
    out.mkdir(parents=True, exist_ok=True)
    for k in range(instances):
        tree = k % 3 == 0
        graph = random_graph(rng, tree)
        n, t_obs = graph.n_nodes, graph.n_windows
        p = float(rng.choice([0.2, 0.5, 0.8]))
        observers = np.sort(rng.choice(n, size=int(rng.integers(2, min(n, 4) + 1)), replace=False))  # MF law enumerated over (T+1)^|obs| reports
        H = suffix_tables(graph, 0, t_obs - 1, p)
        sources = np.unique(graph.windows[0].ravel())
        J, Jt = defaultdict(float), defaultdict(float)  # (s, reports) -> probability (prior included)
        eps_exact, eps_bound = [], []
        for s in sources:
            s = int(s)
            times, prob = enumerate_times(graph, s, p)
            P = np.array([[(prob * (times[:, x] <= t)).sum() for x in range(n)] for t in range(t_obs)])
            b = bound(graph, s, 0, t_obs, p, observers, H)
            q, E = b["q"], b["E"]
            gap = q - P
            if gap.min() < -TOL:
                fails["L1"] += 1
            worst["L1"] = min(worst["L1"], gap.min())
            if (E - gap).min() < -TOL:
                fails["B1"] += 1
                print("B1 fail", k, s, (E - gap).min(), flush=True)
            if gap.max() > 1e-9:
                tight.append(float(E.max() / gap.max()))
            if tree:
                m = dmp_marginals(graph, s, 0, t_obs - 1, p)
                dmp_err.append(float(np.abs(m - P).max()))
            # exact law of reports and MF product law
            reports = np.minimum(times[:, observers], t_obs).astype(int)
            law = defaultdict(float)
            for r, w in zip(map(tuple, reports), prob):
                law[r] += w
            support = set(law)
            mf = {}
            for r in itertools.product(*[range(0, t_obs + 1)] * len(observers)):
                lp = mf_observation_logprob(q, 0, t_obs, observers, r)
                if np.isfinite(lp):
                    mf[r] = np.exp(lp)
            support |= set(mf)
            tv = 0.5 * sum(abs(law.get(r, 0.0) - mf.get(r, 0.0)) for r in support)
            eps_exact.append(tv)
            eps_bound.append(b["eps"])
            if b["eps"] < tv - TOL:
                fails["B2"] += 1
                print("B2 fail", k, s, b["eps"], tv, flush=True)
            for r in support:
                J[(s, r)] += law.get(r, 0.0) / len(sources)
                Jt[(s, r)] += mf.get(r, 0.0) / len(sources)
        # posterior check, conditioned on A = at least one observer infected
        in_A = lambda r: any(y < t_obs for y in r)
        keys = [key for key in set(J) | set(Jt) if in_A(key[1])]
        PA = sum(J.get(key, 0.0) for key in keys)
        PtA = sum(Jt.get(key, 0.0) for key in keys)
        if PA <= 0 or PtA <= 0:
            continue
        tv_joint = 0.5 * sum(abs(J.get(key, 0.0) / PA - Jt.get(key, 0.0) / PtA) for key in keys)
        by_r = defaultdict(list)
        for s_, r in keys:
            by_r[r].append(s_)
        e_tv = 0.0
        for r, ss in by_r.items():
            m, mt = sum(J.get((s_, r), 0.0) for s_ in ss), sum(Jt.get((s_, r), 0.0) for s_ in ss)
            if m <= 0:
                continue
            post = {s_: J.get((s_, r), 0.0) / m for s_ in ss}
            postt = {s_: (Jt.get((s_, r), 0.0) / mt if mt > 0 else 0.0) for s_ in ss}
            e_tv += (m / PA) * 0.5 * sum(abs(post[s_] - postt[s_]) for s_ in ss)
        chain = [e_tv, 2 * tv_joint, 3 * np.mean(eps_exact) / PA, 3 * np.mean(eps_bound) / PA]
        for a, b_ in zip(chain, chain[1:]):
            if a > b_ + TOL:
                fails["P1"] += 1
                print("P1 fail", k, chain, flush=True)
        with (out / f"verify_mf_bound_seed{seed}.jsonl").open("a") as h:
            h.write(json.dumps({"instance": k, "tree": tree, "n": n, "T": t_obs, "p": p, "observers": len(observers),
                                "E TV posterior": e_tv, "2 TV(J_A)": 2 * tv_joint, "3 eps exact / P(A)": chain[2],
                                "3 eps bound / P(A)": chain[3], "P(A)": PA}) + "\n")
    print(f"instances {instances}; failures {dict(fails)}; min(q - P) {worst['L1']:.2e}")
    if tight:
        print(f"bound / true max error: median {np.median(tight):.2f}, 90% {np.percentile(tight, 90):.2f}, max {np.max(tight):.2f}")
    if dmp_err:
        print(f"DMP vs exact on forests: max abs error {np.max(dmp_err):.2e} over {len(dmp_err)} source-instances")
    sys.exit(1 if any(fails[c] for c in ("L1", "B1", "B2", "P1")) else 0)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
