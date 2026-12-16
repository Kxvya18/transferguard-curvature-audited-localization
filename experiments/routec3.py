"""Route C stage 3 (rules: docs/ieee_trans_review.md section 19.15).

F6 robustness: five conditions on the six smaller networks, each against the exact posterior of the
model that made the data (localization/exact_general.py). F7: sequential use on stage-1 outbreaks.

  python -m experiments.routec3 tiny <condition> [instances]   unbiasedness check of the extended filter
  python -m experiments.routec3 tiny-gate                       fails unless every tiny check passes
  SHARD=k/K python -m experiments.routec3 f6-exact <network>
  SHARD=k/K python -m experiments.routec3 f6-methods <network>
  SHARD=k/K python -m experiments.routec3 f6-bp <network>
  python -m experiments.routec3 f6-learned <network> <method>
  SHARD=k/K python -m experiments.routec3 f7 <network>
  python -m experiments.routec3 scope-probe
  python -m experiments.routec3 summary3
"""
from __future__ import annotations

import glob
import json
import math
import sys
import time

import numpy as np
from scipy.special import logsumexp

from experiments import routec as rc
from experiments.benchmark_localization import PROJECT_ROOT, rank_of_source
from localization import estimators as est
from localization import exact_general as eg
from localization import exact_is
from localization.spread import Outbreak, spread

STAGE3 = rc.OUT / "stage3"
F6_NETWORKS = ("Hospital", "Primary school", "Office", "High school", "Email-Eu", "HT2009")
CEILING = ("Hospital", "Primary school", "Office", "Email-Eu", "HT2009")  # High school failed the stage-1 Monte Carlo re-check
D = eg.Departure
CONDITIONS = {  # observer fraction, departure from the assumed SI model
    "observers 5%": (0.05, D()),
    "observers 20%": (0.2, D()),
    "SIR": (0.1, D(recovery=0.2)),
    "report delays": (0.1, D(delay=2)),
    "uneven rates": (0.1, D(sigma=0.5)),
}
LATENT = ("SIR", "report delays", "uneven rates")  # the filter draws latent states: Monte Carlo re-check
TINY = {"none": D(), "SIR": D(recovery=0.2), "uneven rates": D(sigma=0.5), "report delays": D(delay=2)}
SEED3 = {"f6": 711, "f6 exact A": 712, "f6 exact B": 713, "f7": 714, "tiny": 718}
TINY_Z = 4.2  # Bonferroni over 4 conditions x 100 instances x 2 particle counts at 1%
K, ALPHA, STEP = 5, 0.1, 2  # F7: stop when the top 5 hold 90% of the posterior; checks every 2 windows
BAND = 0.03


def n_f6(name):
    return 50 if name == "Email-Eu" else 100


def n_recheck(name):
    return 10 if name == "Email-Eu" else 20


n_f7 = n_f6


def cond_index(condition):
    return list(CONDITIONS).index(condition)


# ---- the tiny unbiasedness check ---------------------------------------------------------------

def z_value(values, reference, reference_se):
    se = math.sqrt(values.var(ddof=1) / len(values) + reference_se ** 2)
    gap = values.mean() - reference
    return float(gap / se) if se > 0 else (0.0 if abs(gap) < 1e-9 else float("inf"))


def run_tiny(condition, instances=100):
    """Filter (1 and 5 particles) against brute-force simulation of the same model on tiny graphs."""
    from experiments.verify_mf_bound import random_graph

    dep = TINY[condition]
    rng = np.random.default_rng([SEED3["tiny"], list(TINY).index(condition)])
    STAGE3.mkdir(parents=True, exist_ok=True)
    with (STAGE3 / f"tiny_{rc.tag(condition)}.jsonl").open("w") as h:
        for k in range(instances):
            graph = random_graph(rng, tree=k % 3 == 0)
            n, T = graph.n_nodes, graph.n_windows
            p = float(rng.choice([0.2, 0.5, 0.8]))
            source = int(rng.choice(np.unique(graph.windows[0].ravel())))
            obs = np.sort(rng.choice(n, size=int(rng.integers(2, min(n, 4) + 1)), replace=False))
            seen = eg.reports(eg.run_many(graph, rng, p, source, 0, T, dep, 1)[0][obs], T, dep, rng)
            ob = Outbreak(source, 0, T, obs, seen)
            sims = 200_000
            got = eg.reports(eg.run_many(graph, rng, p, source, 0, T, dep, sims)[:, obs], T, dep, rng)
            brute = float(np.all(got == seen[None, :], axis=1).mean())
            brute_se = math.sqrt(brute * (1 - brute) / sims)
            counts = exact_is.contact_counts(graph, 0, T)
            row = {"condition": condition, "instance": k, "brute force": brute, "p": p, "nodes": n, "windows": T}
            for particles, runs in ((1, 4000), (5, 2000)):
                values = np.exp([eg.log_likelihood(graph, ob, source, 0, p, particles, rng, dep, counts)[0] for _ in range(runs)])
                row[f"{particles} particles"] = {"mean": float(values.mean()), "z": z_value(values, brute, brute_se)}
            h.write(json.dumps(row) + "\n")
            h.flush()
    print(condition, "tiny done", flush=True)


def tiny_gate():
    rows = [json.loads(l) for f in glob.glob(str(rc.OUT / "**" / "tiny_*.jsonl"), recursive=True) for l in open(f)]
    worst = {}
    for r in rows:
        z = max(abs(r["1 particles"]["z"]), abs(r["5 particles"]["z"]))
        worst[r["condition"]] = max(worst.get(r["condition"], 0.0), z)
    count = {c: sum(r["condition"] == c for r in rows) for c in TINY}
    print(json.dumps({"instances": count, "worst |z|": worst}))
    ok = all(count[c] == 100 for c in TINY) and all(z <= TINY_Z for z in worst.values())
    sys.exit(0 if ok else 1)


# ---- F6: outbreaks, candidates, runs -----------------------------------------------------------

def f6_outbreak(graph, horizon, lookback, condition, i):
    """Outbreak i of an F6 condition: any-start, rate uniform on [0.1, 0.9], its own seed."""
    fraction, dep = CONDITIONS[condition]
    for attempt in range(100):
        rng = np.random.default_rng([SEED3["f6"], cond_index(condition), i, attempt])
        rate = float(rng.uniform(0.1, 0.9))
        ob = eg.simulate(graph, rng, rate, horizon, fraction, dep)
        if ob is not None:
            return ob, rate, est.build_context(graph, ob, lookback)
    raise RuntimeError(f"no outbreak: {graph.name} {condition} {i}")


def candidates(graph, ob, ctx, n_start, rates, dep):
    """Start times and the people the exact filter scores. Without delays: MF's feasible set (the same
    support). With report delays MF would drop true sources (it takes report times as infection times),
    so: everyone who can reach every infected observer by its report time from the earliest start."""
    from localization.mean_field import _start_times, mean_field_loglik

    starts = _start_times(ctx, n_start)
    if not dep.delay:
        mf = mean_field_loglik(ctx, prob_grid=rates, n_start_times=n_start)
        return starts, np.flatnonzero(np.isfinite(mf).any(axis=0))
    t0, first = int(starts.min()), int(ctx.infected_times.min())
    may = np.flatnonzero(graph.join <= first)
    times = np.full((len(may), graph.n_nodes), np.inf)
    times[np.arange(len(may)), may] = np.maximum(t0, graph.join[may])
    times = spread(graph, times, t0, ob.t_observe, 1.0, None)  # earliest arrival
    caught = ob.observed_times < ob.t_observe
    ok = (times[:, ob.observers[caught]] <= ob.observed_times[caught][None, :]).all(axis=1)
    return starts, may[ok]


def run_f6_exact(name):
    """One task per (condition, outbreak, rate): log of the likelihood summed over start times, per candidate."""
    if name not in CEILING:
        return
    graph, horizon, lookback = rc.load(name)
    st = rc.settings(name)
    n_start, rates = rc.grid(st)
    tasks = [(c, i, r, "A") for c in CONDITIONS for i in range(n_f6(name)) for r in range(len(rates))]
    tasks += [(c, i, r, "B") for c in LATENT for i in range(n_recheck(name)) for r in range(len(rates))]
    skip = rc.done(f"f6exact_{rc.tag(name)}", lambda row: (row["condition"], row["outbreak"], row["rate index"], row["run"]))
    tasks = [t for t in tasks if t not in skip]
    shard, shards = rc.shard_of()
    STAGE3.mkdir(parents=True, exist_ok=True)
    cache = {}
    with (STAGE3 / f"f6exact_{rc.tag(name)}_{shard}of{shards}{rc.PART}.jsonl").open("w") as h:
        for c, i, r, run in tasks[shard::shards]:
            dep = CONDITIONS[c][1]
            if (c, i) not in cache:
                ob, rate, ctx = f6_outbreak(graph, horizon, lookback, c, i)
                starts, cands = candidates(graph, ob, ctx, n_start, rates, dep)
                cache = {(c, i): (ob, starts, cands, exact_is.contact_counts(graph, int(starts.min()), ob.t_observe))}
            ob, starts, cands, counts = cache[(c, i)]
            rng = np.random.default_rng([SEED3[f"f6 exact {run}"], cond_index(c), i, r])
            start = time.time()
            lse = [float(logsumexp([eg.log_likelihood(graph, ob, int(s), int(t), rates[r], st["particles"], rng, dep, counts)[0]
                                    for t in starts])) for s in cands]
            h.write(json.dumps({"network": name, "condition": c, "outbreak": i, "rate index": r, "run": run,
                                "source": int(ob.source), "cands": cands.tolist(), "lse": lse,
                                "seconds": time.time() - start}) + "\n")
            h.flush()
            print(name, c, i, r, run, round(time.time() - start, 1), flush=True)


def f6_tasks(name, prefix):
    skip = rc.done(prefix, lambda row: (row["condition"], row["outbreak"]))
    shard, shards = rc.shard_of()
    return [(c, i) for c in CONDITIONS for i in range(n_f6(name)) if (c, i) not in skip][shard::shards], shard, shards


def run_f6_methods(name):
    """MF and MP on the network's stage-1 grid, SME, simulation posterior; centers and LPSI (scores)."""
    from localization.mean_field import mean_field_loglik, message_passing_loglik

    graph, horizon, lookback = rc.load(name)
    st = rc.settings(name)
    tune = st["tuning"]
    n_start, rates = rc.grid(st)
    prefix = f"f6methods_{rc.tag(name)}"
    tasks, shard, shards = f6_tasks(name, prefix)
    STAGE3.mkdir(parents=True, exist_ok=True)
    with (STAGE3 / f"{prefix}_{shard}of{shards}{rc.PART}.jsonl").open("w") as h:
        for c, i in tasks:
            ob, rate, ctx = f6_outbreak(graph, horizon, lookback, c, i)
            probs, seconds = {}, {}
            for label, f in (("MF", mean_field_loglik), ("MP", message_passing_loglik)):
                start = time.time()
                probs[label] = rc.posterior(f(ctx, prob_grid=rates, n_start_times=n_start))[0]
                seconds[label] = time.time() - start
            k = tune["SME"]
            start = time.time()
            probs["SME"] = est.sme_posterior(ctx, np.random.default_rng([7, cond_index(c), i]), est.pinto_style(ctx),
                                             n_simulations=k["simulations"], width=k["width"]).probability
            seconds["SME"] = time.time() - start
            k = tune["Simulation posterior"]
            start = time.time()
            probs["Simulation posterior"] = est.boltzmann_posterior(ctx, np.random.default_rng([8, cond_index(c), i]),
                                                                    n_candidates=k["candidates"], n_simulations=k["simulations"]).probability
            seconds["Simulation posterior"] = time.time() - start
            scores = {"Distance center": est.distance_center(ctx), "Jordan center": est.jordan_center(ctx),
                      "LPSI": est.lpsi(ctx, alpha=tune["LPSI"]["alpha"])}
            h.write(json.dumps({"network": name, "condition": c, "outbreak": i, "source": int(ob.source), "rate": rate,
                                "probs": {m: rc.sparse(v, v > 1e-12) for m, v in probs.items()},
                                "scores": {m: rc.sparse(v, v > est.INFEASIBLE / 2) for m, v in scores.items()},
                                "seconds": seconds}) + "\n")
            h.flush()
            print(name, "f6 methods", c, i, flush=True)


def run_f6_bp(name):
    """BP (sib), default grid, tuned damping, as stage-1 'BP default grid'."""
    from localization.belief_propagation import bp_scores

    graph, horizon, lookback = rc.load(name)
    st = rc.settings(name)
    prefix = f"f6bp_{rc.tag(name)}"
    tasks, shard, shards = f6_tasks(name, prefix)
    STAGE3.mkdir(parents=True, exist_ok=True)
    with (STAGE3 / f"{prefix}_{shard}of{shards}{rc.PART}.jsonl").open("w") as h:
        for c, i in tasks:
            ob, rate, ctx = f6_outbreak(graph, horizon, lookback, c, i)
            start = time.time()
            score = bp_scores(ctx, prob_grid=rc.PROBS, n_start_times=8, damping=st["tuning"]["BP"]["damping"])
            h.write(json.dumps({"network": name, "condition": c, "outbreak": i, "source": int(ob.source),
                                "seconds": time.time() - start, "score": rc.sparse(score, score > est.INFEASIBLE / 2)}) + "\n")
            h.flush()
            print(name, "f6 BP", c, i, round(time.time() - start), flush=True)


def run_f6_learned(name, method):
    """The stage-1 seed-0 model (same training set, seed and setting), tested on every F6 condition."""
    import torch
    from localization.learned import predict, train_model

    torch.set_num_threads(2)
    graph, horizon, lookback = rc.load(name)
    cfg = rc.settings(name)["tuning"][method]
    stem = f"f6learned_{rc.tag(name)}_{rc.tag(method)}"
    tests = [(c, i) for c in CONDITIONS for i in range(n_f6(name))]
    if len(rc.done(stem, lambda row: (row["condition"], row["outbreak"]))) >= len(tests):
        return
    train = [est.build_context(graph, rc.draw(graph, horizon, rc.SEED["train"], i)[0], lookback) for i in range(rc.N_TRAIN)]
    model = train_model(method, train, seed=0, epochs=cfg["epochs"], lr=cfg["lr"])
    del train
    STAGE3.mkdir(parents=True, exist_ok=True)
    with (STAGE3 / f"{stem}{rc.PART}.jsonl").open("w") as h:
        for c, i in tests:
            ob, rate, ctx = f6_outbreak(graph, horizon, lookback, c, i)
            logits = predict(method, model, ctx)
            p = np.exp(logits - logsumexp(logits))
            h.write(json.dumps({"network": name, "method": method, "condition": c, "outbreak": i,
                                "source": int(ob.source), "prob": rc.sparse(p, p > 1e-12)}) + "\n")
            h.flush()
    print(name, method, "f6 done", flush=True)


# ---- F7: sequential use ------------------------------------------------------------------------

def known_by(ob, t):
    """The reports known at the end of window t - 1: later infections look healthy."""
    return Outbreak(ob.source, ob.t_start, t, ob.observers, np.minimum(ob.observed_times, t))


def f7_checks(ob):
    first = int(ob.observed_times[ob.observed_times < ob.t_observe].min())
    checks = list(range(first + 1, ob.t_observe + 1, STEP))
    if checks[-1] != ob.t_observe:
        checks.append(ob.t_observe)
    return first, checks


def top_k(post, source):
    order = np.argsort(-post)[:K]
    return {"top mass": float(post[order].sum()), "source in top": bool(source in order.tolist())}


def run_f7(name):
    """Exact and MF posteriors at every check of the first stage-1 test outbreaks; one task per (outbreak, check)."""
    if name not in CEILING:
        return
    from localization.mean_field import _start_times, mean_field_loglik

    graph, horizon, lookback = rc.load(name)
    st = rc.settings(name)
    n_start, rates = rc.grid(st)
    outbreaks = {i: rc.draw(graph, horizon, rc.SEED["test"], i)[0] for i in range(n_f7(name))}
    tasks = [(i, t) for i, ob in outbreaks.items() for t in f7_checks(ob)[1]]
    skip = rc.done(f"f7_{rc.tag(name)}", lambda row: (row["outbreak"], row["t"]))
    tasks = [x for x in tasks if x not in skip]
    shard, shards = rc.shard_of()
    STAGE3.mkdir(parents=True, exist_ok=True)
    with (STAGE3 / f"f7_{rc.tag(name)}_{shard}of{shards}{rc.PART}.jsonl").open("w") as h:
        for i, t in tasks[shard::shards]:
            ob = outbreaks[i]
            first, checks = f7_checks(ob)
            ctx = est.build_context(graph, known_by(ob, t), lookback)
            start = time.time()
            mf = mean_field_loglik(ctx, prob_grid=rates, n_start_times=n_start)
            t_mf = time.time() - start
            starts = _start_times(ctx, n_start)
            cands = np.flatnonzero(np.isfinite(mf).any(axis=0))
            cut = known_by(ob, t)
            counts = exact_is.contact_counts(graph, int(starts.min()), t)
            rng = np.random.default_rng([SEED3["f7"], i, t])
            table = np.full((len(rates), graph.n_nodes), -np.inf)
            start = time.time()
            for r, q in enumerate(rates):
                for s in cands:
                    table[r, s] = logsumexp([exact_is.log_likelihood(graph, cut, int(s), int(tau), q, st["particles"], rng, counts)[0]
                                             for tau in starts])
            t_ex = time.time() - start
            row = {"network": name, "outbreak": i, "t": t, "offset": t - first - 1, "last": t == checks[-1],
                   "source": int(ob.source), "candidates": int(len(cands)), "seconds MF": t_mf, "seconds exact": t_ex}
            for label, tab in (("exact", table), ("MF", mf)):
                post, score = rc.posterior(tab)
                row[label] = {**top_k(post, ob.source), "rank": rank_of_source(score, ob.source)}
            h.write(json.dumps(row) + "\n")
            h.flush()
            print(name, "f7", i, t, round(t_ex, 1), flush=True)


# ---- scope network: a feasibility probe only (its run is fixed after the probe, section 19.15) --

def run_scope_probe():
    from experiments.scalability import top_users
    from localization.mean_field import mean_field_loglik, message_passing_loglik
    from localization.temporal_graph import load_snap_temporal

    start = time.time()
    graph = load_snap_temporal(PROJECT_ROOT / "data" / "raw" / "temporal" / "wiki-talk-temporal.txt.gz", "wiki-talk", 86400)
    print("loaded", graph.n_nodes, "people", graph.n_windows, "days", round(time.time() - start), "s", flush=True)
    graph = top_users(graph, 20000)
    contacts = int(sum(len(w) for w in graph.windows))
    horizon = rc.horizon_rule(graph)
    out = {"people": graph.n_nodes, "days": graph.n_windows, "contacts": contacts, "horizon": horizon, "outbreaks": []}
    print(json.dumps(out), flush=True)
    for i in range(3):
        for fraction in (0.01, 0.1):
            t0 = time.time()
            ob, rate = rc.draw(graph, horizon, 799, i, observers=fraction)
            row = {"outbreak": i, "observers": fraction, "seconds draw": time.time() - t0,
                   "infected observers": int(np.sum(ob.observed_times < ob.t_observe))}
            t0 = time.time()
            ctx = est.build_context(graph, ob, 2 * horizon)
            row["seconds context"] = time.time() - t0
            for label, f in (("MF", mean_field_loglik), ("MP", message_passing_loglik)):
                t0 = time.time()
                f(ctx, prob_grid=rc.PROBS, n_start_times=8)
                row[f"seconds {label}"] = time.time() - t0
            t0 = time.time()
            est.sme_posterior(ctx, np.random.default_rng([7, i]), est.pinto_style(ctx), n_simulations=100, width=0.25)
            row["seconds SME"] = time.time() - t0
            out["outbreaks"].append(row)
            print(json.dumps(row), flush=True)
    STAGE3.mkdir(parents=True, exist_ok=True)
    (STAGE3 / "scope_probe.json").write_text(json.dumps(out, indent=1))


# ---- summary (rules in section 19.15) ----------------------------------------------------------

def rows3(prefix):
    return rc.read_rows(prefix, STAGE3)


def f6_exact_posteriors(name, n):
    """{(condition, run): {outbreak: ((posterior, score), source)}} from the per-rate tasks."""
    rows = {}
    for r in rows3(f"f6exact_{rc.tag(name)}"):
        rows.setdefault((r["condition"], r["outbreak"], r["rate index"], r["run"]), r)
    n_rates = len(rc.grid(rc.settings(name))[1])
    out = {}
    for c, i, run in {(k[0], k[1], k[3]) for k in rows}:
        got = [rows.get((c, i, r, run)) for r in range(n_rates)]
        if all(got):
            table = np.full((n_rates, n), -np.inf)
            for r, row in enumerate(got):
                table[r, row["cands"]] = row["lse"]
            out.setdefault((c, run), {})[i] = (rc.posterior(table), got[0]["source"])
    return out


def method_summary(m):
    v = list(m.values())
    k = int(sum(x["covered"] for x in v))
    return {"MRR": rc.mean_ci([x["rr"] for x in v]), "top-1": rc.mean_ci([x["top1"] for x in v]),
            "top-5": rc.mean_ci([x["top5"] for x in v]), "log-loss": rc.mean_ci([x["logloss"] for x in v]),
            "90% coverage": {"k": k, "n": len(v), "ci": rc.clopper_pearson(k, len(v)) if v else None},
            "top-5 mass minus hit": rc.paired({i: {"x": x["top5 mass"]} for i, x in m.items()},
                                              {i: {"x": x["top5"]} for i, x in m.items()}, "x")}


def f6_metrics(name, temps):
    """{condition: {method: {outbreak: metrics}}}"""
    graph = rc.load(name)[0]
    n = graph.n_nodes
    per = {c: {} for c in CONDITIONS}
    if name in CEILING:
        for (c, run), d in f6_exact_posteriors(name, n).items():
            for i, ((p, score), source) in d.items():
                if i < n_f6(name):
                    per[c].setdefault("Exact" if run == "A" else "Exact (run B)", {})[i] = rc.metrics(p, score, source)
    for r in rc.first(rows3(f"f6methods_{rc.tag(name)}"), lambda r: (r["condition"], r["outbreak"])).values():
        for k, s in r["probs"].items():
            p = rc.dense(s, n)
            per[r["condition"]].setdefault(k, {})[r["outbreak"]] = rc.metrics(p, p, r["source"])
        for k, s in r["scores"].items():
            s = rc.dense(s, n, est.INFEASIBLE)
            per[r["condition"]].setdefault(k, {})[r["outbreak"]] = rc.metrics(rc.softmax(s, temps[k]), s, r["source"])
    for r in rc.first(rows3(f"f6bp_{rc.tag(name)}"), lambda r: (r["condition"], r["outbreak"])).values():
        s = rc.dense(r["score"], n, est.INFEASIBLE)
        per[r["condition"]].setdefault("BP", {})[r["outbreak"]] = rc.metrics(rc.softmax(s), s, r["source"])
    for method in rc.LEARNED:
        for r in rc.first(rows3(f"f6learned_{rc.tag(name)}_{rc.tag(method)}"), lambda r: (r["condition"], r["outbreak"])).values():
            p = rc.dense(r["prob"], n)
            per[r["condition"]].setdefault(method, {})[r["outbreak"]] = rc.metrics(p, p, r["source"])
    return per


def f6():
    from scipy import stats

    s1 = json.loads((rc.OUT / "stage1_summary.json").read_text())
    result = {}
    for name in F6_NETWORKS:
        per = f6_metrics(name, s1["networks"][name]["temperatures"])
        net = {}
        for c, methods in per.items():
            cell = {"methods": {m: method_summary(v) for m, v in methods.items()}}
            ceiling = "Exact" in methods
            if ceiling and c in LATENT:
                a, b = methods["Exact"], methods.get("Exact (run B)", {})
                shared = sorted(set(a) & set(b))[:n_recheck(name)]
                ma = float(np.mean([a[i]["rr"] for i in shared])) if shared else None
                mb = float(np.mean([b[i]["rr"] for i in shared])) if shared else None
                agree = sum(a[i]["top person"] == b[i]["top person"] for i in shared)
                ok = len(shared) == n_recheck(name) and abs(ma - mb) <= 0.01 and agree >= math.ceil(0.95 * len(shared))
                cell["Monte Carlo re-check"] = {"outbreaks": len(shared), "MRR A": ma, "MRR B": mb, "same top-1 person": agree, "pass": bool(ok)}
                ceiling = ok
            cell["ceiling"] = ceiling
            others = [m for m in methods if not m.startswith("Exact")]
            if ceiling:
                cell["gaps to exact"] = {m: {k: rc.paired(methods[m], methods["Exact"], k) for k in ("rr", "top5", "logloss")} for m in others}
            elif "MF" in methods:
                cell["vs MF"] = {m: rc.paired(methods[m], methods["MF"], "rr") for m in others if m != "MF"}
            net[c] = cell
        result[name] = net
    # claims as in F1 and F2, Holm across every (network, condition, method)
    keys = [(n, c, m) for n in result for c in result[n] if result[n][c]["ceiling"] for m in result[n][c]["gaps to exact"]]
    eq = [rc.tost(result[n][c]["gaps to exact"][m]["rr"], BAND) for n, c, m in keys]
    diff = [result[n][c]["gaps to exact"][m]["rr"].get("p two-sided", 1.0) for n, c, m in keys]
    for (n, c, m), p, r, rd in zip(keys, eq, rc.holm(eq, 0.025), rc.holm(diff, 0.05)):
        g = result[n][c]["gaps to exact"][m]["rr"]
        g["TOST p"], g["near-optimal (Holm)"], g["differs from exact (Holm)"] = p, r, rd
    keys = [(n, c, m) for n in result for c in result[n] for m in result[n][c]["methods"] if m != "Exact (run B)"]
    p_cov, p_mass = [], []
    for n, c, m in keys:
        s = result[n][c]["methods"][m]
        cov = s["90% coverage"]
        p_cov.append(float(stats.binom.cdf(cov["k"], cov["n"], 0.9)) if cov["n"] else 1.0)
        tm = s["top-5 mass minus hit"]
        p_mass.append(tm.get("p two-sided", 1.0) / 2 if (tm["mean"] or 0) > 0 else 1.0)
    for (n, c, m), r1, r2 in zip(keys, rc.holm(p_cov, 0.05), rc.holm(p_mass, 0.05)):
        result[n][c]["methods"][m]["overconfident (Holm)"] = {"coverage below 0.90": r1, "top-5 mass above hit": r2, "claim": bool(r1 or r2)}
    claims = {"near-optimal": [[n, c, m] for n, c, m in [(n, c, m) for n in result for c in result[n] if result[n][c]["ceiling"]
                                                         for m in result[n][c]["gaps to exact"]]
                               if result[n][c]["gaps to exact"][m]["rr"]["near-optimal (Holm)"]],
              "overconfident": [[n, c, m] for n, c, m in keys if result[n][c]["methods"][m]["overconfident (Holm)"]["claim"]]}
    return result, claims


def stop(checks, label):
    """(stopped, wrong) for one outbreak. Stopped: some check's top-5 mass reached 0.9 (the last check
    included, as in section 18.1); wrong: the source is not in the top 5 where it acted."""
    for c in checks:
        if c[label]["top mass"] >= 1 - ALPHA:
            return True, not c[label]["source in top"]
    return False, not checks[-1][label]["source in top"]


def f7():
    result, wrong_pairs = {}, {}
    pooled = {"exact": [0, 0], "MF": [0, 0]}  # [stops, wrong among them]
    for name in CEILING:
        graph, horizon, _ = rc.load(name)
        rows = rc.first(rows3(f"f7_{rc.tag(name)}"), lambda r: (r["outbreak"], r["t"]))
        net = {"outbreaks": 0}
        for i in range(n_f7(name)):
            ob = rc.draw(graph, horizon, rc.SEED["test"], i)[0]
            checks = [rows.get((i, t)) for t in f7_checks(ob)[1]]
            if not all(checks):
                continue
            net["outbreaks"] += 1
            wrong = {}
            for label in ("exact", "MF"):
                early, bad = stop(checks, label)
                net.setdefault(label, {"stops": 0, "wrong among them": 0})
                net[label]["stops"] += int(early)
                net[label]["wrong among them"] += int(early and bad)
                pooled[label][0] += int(early)
                pooled[label][1] += int(early and bad)
                wrong[label] = float(early and bad)
            wrong_pairs[(name, i)] = wrong
        result[name] = net
    k, m = pooled["exact"][1], pooled["exact"][0]
    ci = rc.clopper_pearson(k, m) if m else [0.0, 1.0]
    diff = rc.paired({key: {"x": w["MF"]} for key, w in wrong_pairs.items()},
                     {key: {"x": w["exact"]} for key, w in wrong_pairs.items()}, "x")
    return {"networks": result,
            "exact error when stopped": {"wrong": k, "stops": m, "ci": ci, "reliable (upper <= 0.15)": bool(m and ci[1] <= 0.15)},
            "MF error when stopped": {"wrong": pooled["MF"][1], "stops": pooled["MF"][0],
                                      "ci": rc.clopper_pearson(pooled["MF"][1], pooled["MF"][0]) if pooled["MF"][0] else None},
            "wrong stops, MF minus exact (per outbreak)": diff,
            "MF stops wrongly more often": bool("ci" in diff and diff["ci"][0] > 0)}


def tiny_summary():
    rows = [json.loads(l) for f in glob.glob(str(rc.OUT / "**" / "tiny_*.jsonl"), recursive=True) for l in open(f)]
    out = {}
    for c in TINY:
        got = [r for r in rows if r["condition"] == c]
        zs = [max(abs(r["1 particles"]["z"]), abs(r["5 particles"]["z"])) for r in got]
        out[c] = {"instances": len(got), "worst |z|": max(zs) if zs else None, "pass": bool(len(got) == 100 and max(zs) <= TINY_Z)}
    return out


def summary3():
    f6_result, f6_claims = f6()
    out = {"rules": "docs/ieee_trans_review.md section 19.15", "tiny check": tiny_summary(),
           "F6": f6_result, "F6 claims": f6_claims, "F7": f7()}
    (rc.OUT / "stage3_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "F6"}, indent=1)[:20000])


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "tiny":
        run_tiny(sys.argv[2], *(int(a) for a in sys.argv[3:4]))
    elif mode == "tiny-gate":
        tiny_gate()
    elif mode == "f6-exact":
        run_f6_exact(sys.argv[2])
    elif mode == "f6-methods":
        run_f6_methods(sys.argv[2])
    elif mode == "f6-bp":
        run_f6_bp(sys.argv[2])
    elif mode == "f6-learned":
        run_f6_learned(sys.argv[2], sys.argv[3])
    elif mode == "f7":
        run_f7(sys.argv[2])
    elif mode == "scope-probe":
        run_scope_probe()
    elif mode == "summary3":
        summary3()
