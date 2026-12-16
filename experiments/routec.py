"""Route C: comparison against the exact posterior (rules: docs/ieee_trans_review.md section 19).

Stage 0 (section 19.3):
  SHARD=k/K python -m experiments.routec reference <network> <count>   Monte Carlo and grid checks
  python -m experiments.routec tune <network> <method> <config index>  equal tuning (section 19.2)
  python -m experiments.routec stage0                                  apply the stage-0 rules

Stage 1 (section 19.4, settings in section 19.8):
  SHARD=k/K python -m experiments.routec exact <network>      exact posterior, one task per (outbreak, rate)
  SHARD=k/K python -m experiments.routec methods <network>    MF, MP, SME, simulation posterior, centers, LPSI
  SHARD=k/K python -m experiments.routec bp <network>         belief propagation
  python -m experiments.routec learned <network> <model>      GCNSI, Temporal GCN, Arrival GNN
  SHARD=k/K python -m experiments.routec annfore <network>    annfore, told (three smallest networks)
  python -m experiments.routec summary                        stage-1 metrics and findings F1, F2, F4
"""
from __future__ import annotations

import glob
import gzip
import itertools
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from experiments.benchmark_localization import CONTACTS, DATASETS, HOUR, PROJECT_ROOT, rank_of_source
from localization import estimators as est
from localization import exact_is
from localization.spread import Outbreak, simulate_outbreak, spread
from localization.temporal_graph import load_copenhagen_bt, load_netzschleuder_contacts

PROBS = (0.1, 0.3, 0.5, 0.7, 0.9)
FINE = tuple(round(0.1 * k, 1) for k in range(1, 10))
PARTICLES = 300
NETWORKS = ("Hospital", "Primary school", "Office", "High school", "Email-Eu", "CollegeMsg", "HT2009", "Copenhagen")
HORIZONS = tuple(range(4, 49, 2))
SEED = {"reference": 701, "validation": 702, "train": 703}
LEARNED = ("GCNSI", "Temporal GCN", "Arrival GNN", "Backtracking Network")
N_VAL, N_VAL_BP, N_TRAIN = 100, 50, 1000
# sd of 1/rank(exact) - 1/rank(MF) in the earlier pilot (outputs/pilot_two_axis), for the power rule
EARLIER_SD = {"CollegeMsg": 0.309, "Email-Eu": 0.277, "High school": 0.202, "Hospital": 0.168,
              "Office": 0.179, "Primary school": 0.284}
CONFIGS = {
    "BP": [{"damping": d} for d in (0.5, 0.7, 0.8, 0.9)],
    "SME": [{"width": w, "simulations": m} for w in (0.15, 0.25, 0.5) for m in (100, 300)],
    "Simulation posterior": [{"candidates": c, "simulations": m} for c in (50, 100) for m in (100, 300)],
    "LPSI": [{"alpha": a} for a in (0.3, 0.5, 0.7, 0.9)],
    **{g: [{"lr": lr, "epochs": e} for lr in (1e-3, 5e-3) for e in (15, 30)] for g in ("GCNSI", "Temporal GCN", "Arrival GNN", "Backtracking Network")},
}
OUT = PROJECT_ROOT / "outputs" / "routec"


def tag(name):
    return name.replace(" ", "_")


def horizon_rule(graph, draws=200):
    """Smallest horizon whose median share infected at rate 0.5 (any-start) is in [0.3, 0.5]."""
    rng = np.random.default_rng(700)
    longest = HORIZONS[-1]
    shares = []
    for _ in range(draws):
        t0 = int(rng.integers(0, graph.n_windows - longest))
        source = int(rng.choice(np.flatnonzero(graph.join <= t0)))
        start = np.full((1, graph.n_nodes), np.inf)
        start[0, source] = t0
        times = spread(graph, start, t0, t0 + longest, 0.5, rng)[0]
        shares.append([np.mean(times < t0 + h) for h in HORIZONS])
    median = np.median(shares, axis=0)
    inside = [h for h, m in zip(HORIZONS, median) if 0.3 <= m <= 0.5]
    return inside[0] if inside else HORIZONS[int(np.argmin(np.abs(median - 0.4)))]


def load(name):
    """The graph, horizon and lookback of a network."""
    if name in DATASETS:
        loader, _, horizon, lookback = DATASETS[name]
        return loader(101), horizon, lookback
    if name == "HT2009":
        graph = load_netzschleuder_contacts(CONTACTS / "sp_hypertext.csv.zip", "HT2009", 900)
    else:
        graph = load_copenhagen_bt(CONTACTS / "copenhagen_bt.csv.zip", "Copenhagen", HOUR)
    horizon = horizon_rule(graph)
    return graph, horizon, 2 * horizon


def draw(graph, horizon, seed, i, any_start=True, observers=0.1):
    """Outbreak i of a set: any-start, rate uniform on [0.1, 0.9], 10% observers; its own seed.
    Stage 2 also draws contact-start sets (F3) and full snapshots (observers=1.0, F5)."""
    for attempt in range(100):
        rng = np.random.default_rng([seed, i, attempt])
        rate = float(rng.uniform(0.1, 0.9))
        ob = simulate_outbreak(graph, rng, rate, horizon, observers, any_start=any_start)
        if ob is not None:
            return ob, rate
    raise RuntimeError(f"no outbreak: {graph.name} {seed} {i}")


def posterior(table):
    """Posterior over people (grid points summed, uniform prior) and a score for ranking."""
    total = logsumexp(table, axis=0)
    ok = np.isfinite(total)
    post = np.zeros(len(total))
    if ok.any():
        post[ok] = np.exp(total[ok] - logsumexp(total[ok]))
    return post, np.where(ok, total, est.INFEASIBLE)


def exact_table(graph, ob, cands, starts, probs, rng):
    counts = exact_is.contact_counts(graph, int(starts.min()), ob.t_observe)
    table = np.full((len(starts) * len(probs), graph.n_nodes), -np.inf)
    for g, (tau, q) in enumerate(itertools.product(starts, probs)):
        for s in cands:
            table[g, s] = exact_is.log_likelihood(graph, ob, int(s), int(tau), q, PARTICLES, rng, counts)[0]
    return table


def run_reference(name, count):
    from localization.mean_field import _start_times, mean_field_loglik

    graph, horizon, lookback = load(name)
    shard, shards = map(int, os.environ.get("SHARD", "0/1").split("/"))
    folder = OUT / "stage0"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"reference_{tag(name)}_{shard}of{shards}{PART}.jsonl").open("w") as h:
        for i in range(shard, count, shards):
            ob, rate = draw(graph, horizon, SEED["reference"], i)
            ctx = est.build_context(graph, ob, lookback)
            row = {"network": name, "outbreak": i, "rate": rate, "source": int(ob.source), "horizon": horizon}
            mf = mean_field_loglik(ctx, prob_grid=PROBS, n_start_times=8)
            mf_fine = mean_field_loglik(ctx, prob_grid=FINE, n_start_times=None)
            cands = np.flatnonzero(np.isfinite(mf).any(axis=0))
            cands_fine = np.flatnonzero(np.isfinite(mf_fine).any(axis=0))
            row["candidates"], row["candidates fine"] = int(len(cands)), int(len(cands_fine))
            start = time.time()
            a = exact_table(graph, ob, cands, _start_times(ctx, 8), PROBS, np.random.default_rng([7011, i]))
            row["seconds exact"] = time.time() - start
            b = exact_table(graph, ob, cands, _start_times(ctx, 8), PROBS, np.random.default_rng([7012, i]))
            start = time.time()
            fine = exact_table(graph, ob, cands_fine, _start_times(ctx, None), FINE, np.random.default_rng([7013, i]))
            row["seconds exact fine"] = time.time() - start
            posts = {}
            for label, table in (("exact A", a), ("exact B", b), ("exact fine", fine), ("MF", mf), ("MF fine", mf_fine)):
                post, score = posterior(table)
                posts[label] = post
                row[f"rank {label}"] = rank_of_source(score, ob.source)
                row[f"top1 {label}"] = int(np.argmax(post))
            row["TV exact A vs fine"] = float(0.5 * np.abs(posts["exact A"] - posts["exact fine"]).sum())
            row["TV exact A vs B"] = float(0.5 * np.abs(posts["exact A"] - posts["exact B"]).sum())
            h.write(json.dumps(row) + "\n")
            h.flush()
            print(name, i, {k: v for k, v in row.items() if k.startswith(("rank", "seconds"))}, flush=True)


def validation(graph, horizon, lookback, count):
    for i in range(count):
        ob, _ = draw(graph, horizon, SEED["validation"], i)
        yield i, est.build_context(graph, ob, lookback), ob.source


def run_tune(name, method, k):
    graph, horizon, lookback = load(name)
    config = CONFIGS[method][k]
    folder = OUT / "stage0"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"tune_{tag(name)}_{tag(method)}_{k}.jsonl"
    if method in LEARNED:
        return tune_learned(graph, horizon, lookback, name, method, config, path)
    from localization.belief_propagation import bp_scores

    with path.open("w") as h:
        for i, ctx, source in validation(graph, horizon, lookback, N_VAL_BP if method == "BP" else N_VAL):
            if method == "BP":
                score = bp_scores(ctx, prob_grid=PROBS, n_start_times=8, damping=config["damping"])
            elif method == "SME":
                score = est.sme_posterior(ctx, np.random.default_rng([7, i]), est.pinto_style(ctx),
                                          n_simulations=config["simulations"], width=config["width"]).score
            elif method == "Simulation posterior":
                score = est.boltzmann_posterior(ctx, np.random.default_rng([8, i]), n_candidates=config["candidates"],
                                                n_simulations=config["simulations"]).score
            else:
                score = est.lpsi(ctx, alpha=config["alpha"])
            h.write(json.dumps({"network": name, "method": method, "config": k, "index": i, "rank": rank_of_source(score, source)}) + "\n")
            h.flush()


def tune_learned(graph, horizon, lookback, name, method, config, path):
    """Train once at the configuration's learning rate; evaluate after 15 and after 30 epochs."""
    import torch
    from torch import nn
    from localization.learned import MODELS, predict

    if config["epochs"] != 30:
        return  # the 15-epoch configuration is evaluated inside the 30-epoch run
    torch.set_num_threads(2)
    torch.manual_seed(0)
    model_cls, make_inputs = MODELS[method]
    data = []
    for i in range(N_TRAIN):
        ob, _ = draw(graph, horizon, SEED["train"], i)
        data.append((make_inputs(est.build_context(graph, ob, lookback)), ob.source))
    val = list(validation(graph, horizon, lookback, N_VAL))
    model = model_cls()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=1e-4)
    order = np.random.default_rng(0)
    k_at = {e: CONFIGS[method].index({"lr": config["lr"], "epochs": e}) for e in (15, 30)}
    with path.open("w") as h:
        for epoch in range(1, 31):
            model.train()
            for idx in order.permutation(len(data)):
                inputs, source = data[idx]
                loss = nn.functional.cross_entropy(model(*inputs).unsqueeze(0), torch.tensor([source]))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch in k_at:
                model.eval()
                for i, ctx, source in val:
                    h.write(json.dumps({"network": name, "method": method, "config": k_at[epoch], "index": i,
                                        "rank": rank_of_source(predict(method, model, ctx), source)}) + "\n")
                h.flush()
                print(name, method, config["lr"], epoch, flush=True)


def stage0():
    rows = [json.loads(l) for f in glob.glob(str(OUT / "**" / "reference_*.jsonl"), recursive=True) for l in open(f)]
    tunes = [json.loads(l) for f in glob.glob(str(OUT / "**" / "tune_*.jsonl"), recursive=True) for l in open(f)]
    mrr = lambda ranks: float(np.mean([1 / r for r in ranks]))
    result = {}
    for name in NETWORKS:
        rs = list({r["outbreak"]: r for r in rows if r["network"] == name}.values())
        net = {"outbreaks": len(rs)}
        if rs:
            net["horizon"] = rs[0]["horizon"]
            net["MRR"] = {k: mrr([r[f"rank {k}"] for r in rs]) for k in ("exact A", "exact B", "exact fine", "MF", "MF fine")}
            agree = sum(r["top1 exact A"] == r["top1 exact B"] for r in rs)
            net["Monte Carlo"] = {"MRR difference": net["MRR"]["exact A"] - net["MRR"]["exact B"], "top-1 agreement": agree,
                                  "pass": bool(abs(net["MRR"]["exact A"] - net["MRR"]["exact B"]) <= 0.01 and agree >= math.ceil(0.95 * len(rs))),
                                  "mean TV A vs B": float(np.mean([r["TV exact A vs B"] for r in rs]))}
            net["grid"] = {"MRR difference": net["MRR"]["exact A"] - net["MRR"]["exact fine"],
                           "pass": bool(abs(net["MRR"]["exact A"] - net["MRR"]["exact fine"]) <= 0.02),
                           "mean TV default vs fine": float(np.mean([r["TV exact A vs fine"] for r in rs]))}
            sd = float(np.std([1 / r["rank exact A"] - 1 / r["rank MF"] for r in rs], ddof=1)) if len(rs) > 1 else None
            used = max(v for v in (sd, EARLIER_SD.get(name)) if v is not None)
            n = max(200, math.ceil((1.96 * used / 0.03) ** 2))
            net["power"] = {"sd stage 0": sd, "sd earlier": EARLIER_SD.get(name), "n needed": n, "n used": min(n, 500),
                            "band": 0.03 if n <= 500 else float(1.96 * used / math.sqrt(500))}
            net["seconds exact (median)"] = float(np.median([r["seconds exact"] for r in rs]))
            net["seconds exact fine (median)"] = float(np.median([r["seconds exact fine"] for r in rs]))
            net["stage 1"] = {"particles": PARTICLES if net["Monte Carlo"]["pass"] else 1000,
                              "grid": "default" if net["grid"]["pass"] else "fine", "test outbreaks": min(n, 500)}
        picks = {}
        for method, configs in CONFIGS.items():
            got = {k: [t["rank"] for t in tunes if t["network"] == name and t["method"] == method and t["config"] == k] for k in range(len(configs))}
            scored = {k: mrr(v) for k, v in got.items() if v}
            if scored:
                best = max(scored, key=lambda k: (scored[k], -k))
                picks[method] = {"config": configs[best], "MRR": scored, "validation outbreaks": len(got[best])}
        net["tuning"] = picks
        result[name] = net
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stage0_summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


# ---- Stage 1 (section 19.4; settings from stage 0 and section 19.8) ----------------------------
SEED["test"] = 704
# Copenhagen joined the no-ceiling group in section 19.9: its exact posterior costs about 16,000 s per task.
NO_CEILING, N_NO_CEILING = ("CollegeMsg", "Copenhagen"), 200
PART = os.environ.get("PART", "")  # file-name suffix of a top-up run
ANN_NETWORKS, N_ANN = ("Hospital", "Office", "HT2009"), 50
N_RECHECK = 20
# Stage 1b and stage 2 (section 19.11)
SEED.update({"contact test": 707, "snapshot test": 708, "snapshot train": 709})
N_F3_SMALL, N_F3_LARGE = 200, 100
N_BP_FINE, N_SNAPSHOT = {"Hospital": 200, "Primary school": 100}, 200
SEEDS = (0, 1, 2, 3, 4)


def settings(name):
    """Stage-1 settings of a network: particles, grid, test outbreaks, tuned configurations."""
    s0 = json.loads((OUT / "stage0_summary.json").read_text())[name]
    st = dict(s0["stage 1"])
    if name in NO_CEILING:
        st["test outbreaks"] = N_NO_CEILING
    st["tuning"] = {m: v["config"] for m, v in s0["tuning"].items()}
    if "Backtracking Network" not in st["tuning"]:  # tuned in stage 1b by the stage-0 rule (section 19.11)
        st["tuning"]["Backtracking Network"] = tuned_pick(name, "Backtracking Network")
    return st


def tuned_pick(name, method):
    """The stage-0 rule: highest validation MRR, ties to the earlier configuration."""
    configs = CONFIGS[method]
    rows = [json.loads(l) for f in glob.glob(str(OUT / "**" / f"tune_{tag(name)}_{tag(method)}_*.jsonl"), recursive=True)
            for l in open(f) if l.strip()]
    scored = {k: float(np.mean([1 / r["rank"] for r in rows if r["config"] == k])) for k in {r["config"] for r in rows}}
    if not scored:
        return None
    return configs[max(scored, key=lambda k: (scored[k], -k))]


def grid(st):
    """(number of start times or None for all, rates) of the grid the stage-0 rule chose."""
    return (None, FINE) if st["grid"] == "fine" else (8, PROBS)


def test_outbreak(graph, horizon, lookback, i):
    ob, rate = draw(graph, horizon, SEED["test"], i)
    return ob, rate, est.build_context(graph, ob, lookback)


def sparse(values, keep):
    idx = np.flatnonzero(keep)
    return {"i": idx.tolist(), "v": [float(f"{x:.6g}") for x in values[idx]]}


def result_files(folder, prefix):
    """Files named prefix, then an optional shard (_3of8) and run suffix (-r2), then .jsonl."""
    pattern = re.compile(re.escape(prefix) + r"(_\d+of\d+)?(-r\d+)?\.jsonl")
    return [f for f in glob.glob(f"{folder}/{prefix}*.jsonl", recursive=True) if pattern.fullmatch(Path(f).name)]


def done(prefix, key):
    """Keys of results that earlier runs already wrote (folder $PREVIOUS), so a top-up run skips them."""
    keys = set()
    folder = os.environ.get("PREVIOUS")
    if folder:
        for f in result_files(f"{folder}/**", prefix):
            for line in open(f):
                try:
                    keys.add(key(json.loads(line)))
                except ValueError:
                    pass  # a line cut off when a job hit its time limit
    return keys


def shard_of():
    return tuple(map(int, os.environ.get("SHARD", "0/1").split("/")))


def run_exact(name):
    """One task per (outbreak, rate): log of the likelihood summed over start times, per candidate.
    Rate index -1 is 'told': the true start time and the true rate only."""
    from localization.mean_field import _start_times, mean_field_loglik

    graph, horizon, lookback = load(name)
    st = settings(name)
    n_start, rates = grid(st)
    n, particles = st["test outbreaks"], st["particles"]
    tasks = [(i, r, "A") for i in range(n) for r in [*range(len(rates)), -1]]
    if particles == 1000:
        tasks += [(i, r, "B") for i in range(N_RECHECK) for r in range(len(rates))]
    if name in NO_CEILING:
        return
    skip = done(f"exact_{tag(name)}", lambda row: (row["outbreak"], row["rate index"], row["run"]))
    tasks = [t for t in tasks if t not in skip]
    shard, shards = shard_of()
    folder = OUT / "stage1"
    folder.mkdir(parents=True, exist_ok=True)
    cache = {}
    with (folder / f"exact_{tag(name)}_{shard}of{shards}{PART}.jsonl").open("w") as h:
        for i, r, run in tasks[shard::shards]:
            if i not in cache:
                ob, rate, ctx = test_outbreak(graph, horizon, lookback, i)
                mf = mean_field_loglik(ctx, prob_grid=rates, n_start_times=n_start)
                cache = {i: (ob, rate, ctx, np.flatnonzero(np.isfinite(mf).any(axis=0)))}
            ob, rate, ctx, cands = cache[i]
            rng = np.random.default_rng([705 if run == "A" else 706, i, r + 1])
            starts, q = (np.array([ob.t_start]), rate) if r < 0 else (_start_times(ctx, n_start), rates[r])
            counts = exact_is.contact_counts(graph, int(starts.min()), ob.t_observe)
            start = time.time()
            lse = [float(logsumexp([exact_is.log_likelihood(graph, ob, int(s), int(t), q, particles, rng, counts)[0]
                                    for t in starts])) for s in cands]
            h.write(json.dumps({"network": name, "outbreak": i, "rate index": r, "run": run, "source": int(ob.source),
                                "cands": cands.tolist(), "lse": lse, "seconds": time.time() - start}) + "\n")
            h.flush()
            print(name, i, r, run, round(time.time() - start, 1), flush=True)


def run_methods(name):
    """MF and MP on both grids, SME, simulation posterior (probabilities); distance center,
    Jordan center, LPSI (scores, also on the validation outbreaks for the softmax temperature)."""
    from localization.mean_field import mean_field_loglik, message_passing_loglik

    graph, horizon, lookback = load(name)
    st = settings(name)
    tune = st["tuning"]
    shard, shards = shard_of()
    folder = OUT / "stage1"
    folder.mkdir(parents=True, exist_ok=True)

    def scores(ctx):
        return {"Distance center": est.distance_center(ctx), "Jordan center": est.jordan_center(ctx),
                "LPSI": est.lpsi(ctx, alpha=tune["LPSI"]["alpha"])}

    with (folder / f"methods_{tag(name)}_{shard}of{shards}{PART}.jsonl").open("w") as h:
        skip = done(f"methods_{tag(name)}", lambda row: (row["split"], row["outbreak"]))
        for i, ctx, source in validation(graph, horizon, lookback, N_VAL):
            if i % shards == shard and ("validation", i) not in skip:
                row = {"network": name, "split": "validation", "outbreak": i, "source": int(source),
                       "scores": {k: sparse(v, v > est.INFEASIBLE / 2) for k, v in scores(ctx).items()}}
                h.write(json.dumps(row) + "\n")
        for i in [i for i in range(st["test outbreaks"]) if ("test", i) not in skip][shard::shards]:
            ob, rate, ctx = test_outbreak(graph, horizon, lookback, i)
            probs, seconds = {}, {}
            for label, f in (("MF", mean_field_loglik), ("MP", message_passing_loglik)):
                for g, (k, rs) in (("default", (8, PROBS)), ("fine", (None, FINE))):
                    start = time.time()
                    probs[f"{label} {g} grid"] = posterior(f(ctx, prob_grid=rs, n_start_times=k))[0]
                    seconds[f"{label} {g} grid"] = time.time() - start
            c = tune["SME"]
            start = time.time()
            probs["SME"] = est.sme_posterior(ctx, np.random.default_rng([7, i]), est.pinto_style(ctx),
                                             n_simulations=c["simulations"], width=c["width"]).probability
            seconds["SME"] = time.time() - start
            c = tune["Simulation posterior"]
            start = time.time()
            probs["Simulation posterior"] = est.boltzmann_posterior(ctx, np.random.default_rng([8, i]), n_candidates=c["candidates"],
                                                                    n_simulations=c["simulations"]).probability
            seconds["Simulation posterior"] = time.time() - start
            row = {"network": name, "split": "test", "outbreak": i, "source": int(ob.source), "rate": rate,
                   "probs": {k: sparse(v, v > 1e-12) for k, v in probs.items()},
                   "scores": {k: sparse(v, v > est.INFEASIBLE / 2) for k, v in scores(ctx).items()}, "seconds": seconds}
            h.write(json.dumps(row) + "\n")
            h.flush()
            print(name, "methods", i, flush=True)


def run_bp(name):
    """BP (sib), default grid, tuned damping; its combined score is a log posterior up to a constant."""
    from localization.belief_propagation import bp_scores

    graph, horizon, lookback = load(name)
    st = settings(name)
    shard, shards = shard_of()
    folder = OUT / "stage1"
    folder.mkdir(parents=True, exist_ok=True)
    skip = done(f"bp_{tag(name)}", lambda row: row["outbreak"])
    with (folder / f"bp_{tag(name)}_{shard}of{shards}{PART}.jsonl").open("w") as h:
        for i in [i for i in range(st["test outbreaks"]) if i not in skip][shard::shards]:
            ob, rate, ctx = test_outbreak(graph, horizon, lookback, i)
            start = time.time()
            score = bp_scores(ctx, prob_grid=PROBS, n_start_times=8, damping=st["tuning"]["BP"]["damping"])
            h.write(json.dumps({"network": name, "outbreak": i, "source": int(ob.source), "seconds": time.time() - start,
                                "score": sparse(score, score > est.INFEASIBLE / 2)}) + "\n")
            h.flush()
            print(name, "BP", i, round(time.time() - start), flush=True)


def run_learned(name, method, seed=0, prior="any"):
    """Train at the tuned configuration; softmax of the logits on the test outbreaks.
    seed: training seed (section 19.11 uses 0-4). prior "contact": trained on contact-start
    outbreaks and tested on a contact-start set (matched) and on the stage-1 test set (shifted), F3."""
    import torch
    from localization.learned import predict, train_model

    torch.set_num_threads(2)
    graph, horizon, lookback = load(name)
    st = settings(name)
    c = st["tuning"][method]
    if prior == "any":
        stem = f"learned_{tag(name)}_{tag(method)}" + ("" if seed == 0 else f"_s{seed}")
    else:
        stem = f"f3_{tag(name)}_{tag(method)}_s{seed}"
    tests = [("test", i) for i in range(st["test outbreaks"])]
    if prior == "contact":
        tests = [("matched", i) for i in range(n_f3(name))] + [("shifted", i) for i in range(st["test outbreaks"])]
    if len(done(stem, lambda row: (row.get("set", "test"), row["outbreak"]))) >= len(tests):
        return
    train = [est.build_context(graph, draw(graph, horizon, SEED["train"], i, any_start=prior == "any")[0], lookback)
             for i in range(N_TRAIN)]
    start = time.time()
    model = train_model(method, train, seed=seed, epochs=c["epochs"], lr=c["lr"])
    trained = time.time() - start
    folder = OUT / "stage1"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{stem}{PART}.jsonl").open("w") as h:
        for split, i in tests:
            if split == "matched":
                ob = draw(graph, horizon, SEED["contact test"], i, any_start=False)[0]
                ctx = est.build_context(graph, ob, lookback)
            else:
                ob, rate, ctx = test_outbreak(graph, horizon, lookback, i)
            logits = predict(method, model, ctx)
            p = np.exp(logits - logsumexp(logits))
            h.write(json.dumps({"network": name, "method": method, "seed": seed, "set": split, "outbreak": i,
                                "source": int(ob.source), "seconds training": trained, "prob": sparse(p, p > 1e-12)}) + "\n")
            h.flush()
    print(name, method, seed, prior, "done", flush=True)


def n_f3(name):
    return N_F3_SMALL if name in ("Hospital", "Primary school", "Office", "HT2009") else N_F3_LARGE


def run_exact_contact(name):
    """F3: exact posterior (uniform prior over everyone present) on the contact-start test set."""
    from localization.mean_field import _start_times, mean_field_loglik

    graph, horizon, lookback = load(name)
    st = settings(name)
    n_start, rates = grid(st)
    tasks = [(i, r) for i in range(n_f3(name)) for r in range(len(rates))]
    skip = done(f"exactcs_{tag(name)}", lambda row: (row["outbreak"], row["rate index"]))
    tasks = [t for t in tasks if t not in skip]
    shard, shards = shard_of()
    folder = OUT / "stage1"
    folder.mkdir(parents=True, exist_ok=True)
    cache = {}
    with (folder / f"exactcs_{tag(name)}_{shard}of{shards}{PART}.jsonl").open("w") as h:
        for i, r in tasks[shard::shards]:
            if i not in cache:
                ob = draw(graph, horizon, SEED["contact test"], i, any_start=False)[0]
                ctx = est.build_context(graph, ob, lookback)
                mf = mean_field_loglik(ctx, prob_grid=rates, n_start_times=n_start)
                cache = {i: (ob, ctx, np.flatnonzero(np.isfinite(mf).any(axis=0)))}
            ob, ctx, cands = cache[i]
            rng = np.random.default_rng([710, i, r + 1])
            starts = _start_times(ctx, n_start)
            counts = exact_is.contact_counts(graph, int(starts.min()), ob.t_observe)
            start = time.time()
            lse = [float(logsumexp([exact_is.log_likelihood(graph, ob, int(s), int(t), rates[r], st["particles"], rng, counts)[0]
                                    for t in starts])) for s in cands]
            h.write(json.dumps({"network": name, "outbreak": i, "rate index": r, "run": "A", "source": int(ob.source),
                                "cands": cands.tolist(), "lse": lse, "seconds": time.time() - start}) + "\n")
            h.flush()
            print(name, "exact contact", i, r, round(time.time() - start, 1), flush=True)


def run_bp_fine(name):
    """Gap 1 (section 19.11): BP on the fine grid, first N_BP_FINE test outbreaks."""
    from localization.belief_propagation import bp_scores

    graph, horizon, lookback = load(name)
    st = settings(name)
    shard, shards = shard_of()
    folder = OUT / "stage1"
    folder.mkdir(parents=True, exist_ok=True)
    skip = done(f"bpfine_{tag(name)}", lambda row: row["outbreak"])
    with (folder / f"bpfine_{tag(name)}_{shard}of{shards}{PART}.jsonl").open("w") as h:
        for i in [i for i in range(min(N_BP_FINE[name], st["test outbreaks"])) if i not in skip][shard::shards]:
            ob, rate, ctx = test_outbreak(graph, horizon, lookback, i)
            start = time.time()
            score = bp_scores(ctx, prob_grid=FINE, n_start_times=None, damping=st["tuning"]["BP"]["damping"])
            h.write(json.dumps({"network": name, "outbreak": i, "source": int(ob.source), "seconds": time.time() - start,
                                "score": sparse(score, score > est.INFEASIBLE / 2)}) + "\n")
            h.flush()
            print(name, "BP fine", i, round(time.time() - start), flush=True)


def snapshot(graph, horizon, seed, i):
    """F5 (Brack et al.'s observation model): everyone's state at t_observe, not when; start known.
    Infected people get the placeholder time t_observe - 1, which every method below reads as status only."""
    ob, rate = draw(graph, horizon, seed, i, observers=1.0)
    times = np.where(ob.observed_times < ob.t_observe, ob.t_observe - 1, ob.t_observe)
    return Outbreak(ob.source, ob.t_start, ob.t_observe, ob.observers, times), rate


def run_snapshot(name):
    """F5 model-based and score methods: MF, MP and BP status-only at the known start (fine rates),
    distance center, Jordan center, LPSI. The lookback equals the horizon, so t_lo is the start."""
    from localization.belief_propagation import bp_scores
    from localization.mean_field import mean_field_loglik, message_passing_loglik

    graph, horizon, _ = load(name)
    st = settings(name)
    shard, shards = shard_of()
    folder = OUT / "stage1"
    folder.mkdir(parents=True, exist_ok=True)
    skip = done(f"snapshot_{tag(name)}", lambda row: row["outbreak"])
    with (folder / f"snapshot_{tag(name)}_{shard}of{shards}{PART}.jsonl").open("w") as h:
        for i in [i for i in range(N_SNAPSHOT) if i not in skip][shard::shards]:
            ob, rate = snapshot(graph, horizon, SEED["snapshot test"], i)
            ctx = est.build_context(graph, ob, horizon)
            scores, seconds = {}, {}
            for label, f in (("MF", mean_field_loglik), ("MP", message_passing_loglik)):
                start = time.time()
                scores[label] = posterior(f(ctx, prob_grid=FINE, n_start_times=1, status_only=True))[1]
                seconds[label] = time.time() - start
            start = time.time()
            scores["BP"] = bp_scores(ctx, prob_grid=FINE, n_start_times=1, damping=st["tuning"]["BP"]["damping"], status_only=True)
            seconds["BP"] = time.time() - start
            scores["Distance center"] = est.distance_center(ctx)
            scores["Jordan center"] = est.jordan_center(ctx)
            scores["LPSI"] = est.lpsi(ctx, alpha=st["tuning"]["LPSI"]["alpha"])
            h.write(json.dumps({"network": name, "outbreak": i, "source": int(ob.source), "rate": rate, "seconds": seconds,
                                "scores": {k: sparse(v, v > est.INFEASIBLE / 2) for k, v in scores.items()}}) + "\n")
            h.flush()
            print(name, "snapshot", i, flush=True)


def run_snapshot_sme(name):
    """F5: SME (Antulov-Fantulin et al. 2015) is a snapshot method in its published form, so it is in F5.
    Its candidates are screened by distance center: with every report time equal, the time-of-arrival
    screen of stage 1 is flat (section 19.11, correction)."""
    graph, horizon, _ = load(name)
    c = settings(name)["tuning"]["SME"]
    shard, shards = shard_of()
    folder = OUT / "stage1"
    folder.mkdir(parents=True, exist_ok=True)
    skip = done(f"snapsme_{tag(name)}", lambda row: row["outbreak"])
    with (folder / f"snapsme_{tag(name)}_{shard}of{shards}{PART}.jsonl").open("w") as h:
        for i in [i for i in range(N_SNAPSHOT) if i not in skip][shard::shards]:
            ob, rate = snapshot(graph, horizon, SEED["snapshot test"], i)
            ctx = est.build_context(graph, ob, horizon)
            start = time.time()
            post = est.sme_posterior(ctx, np.random.default_rng([11, i]), est.distance_center(ctx),
                                     n_simulations=c["simulations"], width=c["width"])
            h.write(json.dumps({"network": name, "outbreak": i, "source": int(ob.source), "seconds": time.time() - start,
                                "score": sparse(post.score, post.score > est.INFEASIBLE / 2),
                                "prob": sparse(post.probability, post.probability > 1e-12)}) + "\n")
            h.flush()
            print(name, "snapshot SME", i, flush=True)


def run_snapshot_learned(name, method, seed):
    """F5 learned methods: trained on snapshot outbreaks (tuned stage-0 configuration), tested on the F5 set."""
    import torch
    from localization.learned import predict, train_model

    torch.set_num_threads(2)
    graph, horizon, _ = load(name)
    c = settings(name)["tuning"][method]
    stem = f"snaplearned_{tag(name)}_{tag(method)}_s{seed}"
    if len(done(stem, lambda row: row["outbreak"])) >= N_SNAPSHOT:
        return
    train = [est.build_context(graph, snapshot(graph, horizon, SEED["snapshot train"], i)[0], horizon) for i in range(N_TRAIN)]
    start = time.time()
    model = train_model(method, train, seed=seed, epochs=c["epochs"], lr=c["lr"])
    trained = time.time() - start
    folder = OUT / "stage1"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{stem}{PART}.jsonl").open("w") as h:
        for i in range(N_SNAPSHOT):
            ob, _ = snapshot(graph, horizon, SEED["snapshot test"], i)
            logits = predict(method, model, est.build_context(graph, ob, horizon))
            p = np.exp(logits - logsumexp(logits))
            h.write(json.dumps({"network": name, "method": method, "seed": seed, "outbreak": i, "source": int(ob.source),
                                "seconds training": trained, "prob": sparse(p, p > 1e-12)}) + "\n")
            h.flush()
    print(name, method, seed, "snapshot done", flush=True)


def run_annfore(name):
    """annfore (Biazzo et al. 2022), told the true start and rate, validated setting (section 19.8)."""
    from localization.ann_biazzo import ann_source_probs

    graph, horizon, lookback = load(name)
    shard, shards = shard_of()
    folder = OUT / "stage1"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"annfore_{tag(name)}_{shard}of{shards}{PART}.jsonl").open("w") as h:
        skip = done(f"annfore_{tag(name)}", lambda row: row["outbreak"])
        for i in [i for i in range(N_ANN) if i not in skip][shard::shards]:
            ob, rate, _ = test_outbreak(graph, horizon, lookback, i)
            p, seconds = ann_source_probs(graph, ob, ob.t_start, rate, 1000, 1000, seed=i)
            h.write(json.dumps({"network": name, "outbreak": i, "source": int(ob.source), "seconds": seconds,
                                "prob": sparse(p, p > 1e-12)}) + "\n")
            h.flush()
            print(name, "annfore", i, round(seconds), flush=True)


# ---- Stage-1 summary (rules: sections 19.4, 19.8, 19.9 and 19.10) ------------------------------
MIX = 0.001  # log-loss mixing with the uniform distribution (19.8)
TEMPERATURES = np.logspace(-2, 3, 101)


def read_rows(prefix, folder=None):
    """Rows of every stage-1 file with this prefix: earlier runs first, cut-off lines skipped.
    folder: another folder to search, recursively (a top-up run's earlier results)."""
    where = f"{folder}/**" if folder else str(OUT / "stage1")
    files = sorted(result_files(where, prefix), key=lambda f: ("-r" in Path(f).name, f))
    rows = []
    for f in files:
        for line in open(f):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def first(rows, key):
    """One row per key, the first one seen."""
    out = {}
    for r in rows:
        out.setdefault(key(r), r)
    return out


def dense(sp, n, fill=0.0):
    v = np.full(n, fill)
    v[sp["i"]] = sp["v"]
    return v


def softmax(score, t=1.0):
    p = np.zeros(len(score))
    ok = score > est.INFEASIBLE / 2
    if ok.any():
        z = score[ok] / t
        p[ok] = np.exp(z - logsumexp(z))
    return p


def metrics(prob, score, source):
    """Per-outbreak metrics of one method (19.4, 19.8)."""
    from experiments.benchmark_localization import credible_set

    n = len(prob)
    rank = rank_of_source(score, source)
    size, covered = credible_set(prob, source, 0.9)
    return {"rr": 1 / rank, "top1": float(rank <= 1), "top5": float(rank <= 5), "top person": int(np.argmax(score)),
            "logloss": float(-np.log((1 - MIX) * prob[source] + MIX / n)),
            "set size": size, "covered": float(covered), "top5 mass": float(np.sort(prob)[-5:].sum())}


def exact_rows(prefix, name, folder=None):
    """(outbreak, rate index, run) -> row. A task split into candidate chunks (section 19.13) counts
    once all its chunks are there; their candidates and values are joined."""
    rows = read_rows(f"{prefix}_{tag(name)}", folder) + read_rows(f"{prefix}chunk_{tag(name)}", folder)
    whole = first([r for r in rows if "chunk" not in r], lambda r: (r["outbreak"], r["rate index"], r["run"]))
    parts = {}
    for r in rows:
        if "chunk" in r:
            parts.setdefault((r["outbreak"], r["rate index"], r["run"]), {}).setdefault(r["chunk"], r)
    for key, got in parts.items():
        if key not in whole and len(got) == next(iter(got.values()))["chunks"]:
            ordered = [got[c] for c in sorted(got)]
            whole[key] = {**ordered[0], "cands": [x for g in ordered for x in g["cands"]],
                          "lse": [x for g in ordered for x in g["lse"]], "seconds": sum(g["seconds"] for g in ordered)}
            whole[key].pop("chunk")
    return whole


def run_exact_chunks(name, prefix, chunks):
    """Section 19.13: the tasks of `prefix` (exact or exactcs) still missing, each split into `chunks`
    pieces of candidates, so no piece needs more than the 6-hour job limit."""
    from localization.mean_field import _start_times, mean_field_loglik

    graph, horizon, lookback = load(name)
    st = settings(name)
    n_start, rates = grid(st)
    if prefix == "exact":
        tasks = [(i, r, "A") for i in range(st["test outbreaks"]) for r in [*range(len(rates)), -1]]
        if st["particles"] == 1000:
            tasks += [(i, r, "B") for i in range(N_RECHECK) for r in range(len(rates))]
    else:
        tasks = [(i, r, "A") for i in range(n_f3(name)) for r in range(len(rates))]
    have = exact_rows(prefix, name, os.environ.get("PREVIOUS"))
    chunk_done = done(f"{prefix}chunk_{tag(name)}", lambda row: (row["outbreak"], row["rate index"], row["run"], row["chunk"]))
    work = [(i, r, run, c) for i, r, run in tasks if (i, r, run) not in have for c in range(chunks)
            if (i, r, run, c) not in chunk_done]
    print(name, prefix, "pieces to run", len(work), flush=True)
    shard, shards = shard_of()
    folder = OUT / "stage1"
    folder.mkdir(parents=True, exist_ok=True)
    cache = {}
    with (folder / f"{prefix}chunk_{tag(name)}_{shard}of{shards}{PART}.jsonl").open("w") as h:
        for i, r, run, c in work[shard::shards]:
            if i not in cache:
                if prefix == "exact":
                    ob, rate, ctx = test_outbreak(graph, horizon, lookback, i)
                else:
                    ob, rate = draw(graph, horizon, SEED["contact test"], i, any_start=False)
                    ctx = est.build_context(graph, ob, lookback)
                mf = mean_field_loglik(ctx, prob_grid=rates, n_start_times=n_start)
                cache = {i: (ob, rate, ctx, np.flatnonzero(np.isfinite(mf).any(axis=0)))}
            ob, rate, ctx, cands = cache[i]
            mine = np.array_split(cands, chunks)[c]
            base = 710 if prefix == "exactcs" else (705 if run == "A" else 706)
            rng = np.random.default_rng([base, i, r + 1, 1000 + c])
            starts, q = (np.array([ob.t_start]), rate) if r < 0 else (_start_times(ctx, n_start), rates[r])
            counts = exact_is.contact_counts(graph, int(starts.min()), ob.t_observe)
            start = time.time()
            lse = [float(logsumexp([exact_is.log_likelihood(graph, ob, int(s), int(t), q, st["particles"], rng, counts)[0]
                                    for t in starts])) for s in mine]
            h.write(json.dumps({"network": name, "outbreak": i, "rate index": r, "run": run, "chunk": c, "chunks": chunks,
                                "source": int(ob.source), "cands": mine.tolist(), "lse": lse,
                                "seconds": time.time() - start}) + "\n")
            h.flush()
            print(name, prefix, i, r, run, c, round(time.time() - start, 1), flush=True)


def exact_posteriors(name, n, prefix="exact"):
    """Exact posterior per test outbreak from the (outbreak, rate) tasks; 'told' uses the true start and rate."""
    rows = exact_rows(prefix, name)
    n_rates = len(grid(settings(name))[1])
    out = {"A": {}, "B": {}, "told": {}}
    for i in sorted({k[0] for k in rows}):
        for run in ("A", "B"):
            got = [rows.get((i, r, run)) for r in range(n_rates)]
            if all(got):
                table = np.full((n_rates, n), -np.inf)
                for r, row in enumerate(got):
                    table[r, row["cands"]] = row["lse"]
                out[run][i] = (posterior(table), got[0]["source"], sum(g["seconds"] for g in got))
        row = rows.get((i, -1, "A"))
        if row:
            table = np.full((1, n), -np.inf)
            table[0, row["cands"]] = row["lse"]
            out["told"][i] = (posterior(table), row["source"], row["seconds"])
    return out


def fit_temperature(rows, method, n):
    """T minimising the mixed log-loss of softmax(score / T) on the validation outbreaks (19.8)."""
    scores = [(dense(r["scores"][method], n, est.INFEASIBLE), r["source"]) for r in rows]
    loss = [np.mean([-np.log((1 - MIX) * softmax(s, t)[src] + MIX / n) for s, src in scores]) for t in TEMPERATURES]
    return float(TEMPERATURES[int(np.argmin(loss))])


def network_metrics(name):
    """{method: {outbreak: metrics}} for one network, plus the fitted temperatures."""
    graph = load(name)[0]
    n = graph.n_nodes
    st = settings(name)
    main = st["grid"]
    per = {}

    def put(method, i, prob, score, source, seconds=None):
        m = metrics(prob, score, source)
        m["seconds"] = seconds
        per.setdefault(method, {})[i] = m

    if name not in NO_CEILING:
        ex = exact_posteriors(name, n)
        for run, label in (("A", "Exact"), ("B", "Exact (run B)"), ("told", "Exact told")):
            for i, ((p, score), source, sec) in ex[run].items():
                put(label, i, p, score, source, sec)
    rows = first(read_rows(f"methods_{tag(name)}"), lambda r: (r["split"], r["outbreak"]))
    val = [r for k, r in rows.items() if k[0] == "validation"]
    temps = {m: fit_temperature(val, m, n) for m in ("Distance center", "Jordan center", "LPSI")} if val else {}
    for (split, i), r in rows.items():
        if split != "test" or i >= st["test outbreaks"]:
            continue
        for k, sp in r["probs"].items():
            p = dense(sp, n)
            method = k.replace(f" {main} grid", "") if k.endswith(f" {main} grid") else k
            put(method, i, p, p, r["source"], r["seconds"][k])
        for k, sp in r["scores"].items():
            s = dense(sp, n, est.INFEASIBLE)
            put(k, i, softmax(s, temps[k]), s, r["source"])
    fine = first(read_rows(f"bpfine_{tag(name)}"), lambda r: r["outbreak"])
    for r in first(read_rows(f"bp_{tag(name)}"), lambda r: r["outbreak"]).values():
        if r["outbreak"] < st["test outbreaks"]:
            s = dense(r["score"], n, est.INFEASIBLE)
            put("BP default grid" if fine else "BP", r["outbreak"], softmax(s), s, r["source"], r["seconds"])
    for r in fine.values():  # gap 1 (19.11): on these outbreaks BP on the fine grid is the F1 entry
        s = dense(r["score"], n, est.INFEASIBLE)
        put("BP", r["outbreak"], softmax(s), s, r["source"], r["seconds"])
    spread = {}
    for method in LEARNED:
        by_seed = {}
        for k in SEEDS:
            stem = f"learned_{tag(name)}_{tag(method)}" + ("" if k == 0 else f"_s{k}")
            rows = first(read_rows(stem), lambda r: r["outbreak"])
            by_seed[k] = {i: metrics(dense(r["prob"], n), dense(r["prob"], n), r["source"])
                          for i, r in rows.items() if i < st["test outbreaks"]}
        mean, sd = seed_mean(by_seed)
        if mean:
            per[method] = mean
            spread[method] = sd
    for r in first(read_rows(f"annfore_{tag(name)}"), lambda r: r["outbreak"]).values():
        p = dense(r["prob"], n)
        put("annfore told", r["outbreak"], p, p, r["source"], r["seconds"])
    return per, temps, spread


AVERAGED = ("rr", "top1", "top5", "logloss", "set size", "covered", "top5 mass")


def seed_mean(by_seed):
    """Gap 2 (19.11): per outbreak, the mean over training seeds of each metric (outbreaks every
    non-empty seed has); and the sd across seeds of the network-level MRR."""
    seeds = [d for d in by_seed.values() if d]
    if not seeds:
        return {}, None
    shared = set.intersection(*(set(d) for d in seeds))
    mean = {i: {**{k: float(np.mean([d[i][k] for d in seeds])) for k in AVERAGED}, "seconds": None, "seeds": len(seeds)}
            for i in sorted(shared)}
    mrr = [np.mean([d[i]["rr"] for i in shared]) for d in seeds]
    return mean, {"seeds": len(seeds), "MRR per seed": [float(m) for m in mrr],
                  "sd": float(np.std(mrr, ddof=1)) if len(mrr) > 1 else None}


def paired(a, b, key):
    """Paired mean difference a - b over shared outbreaks: mean, 95% t-interval, p-values."""
    from scipy import stats

    shared = sorted(set(a) & set(b))
    d = np.array([a[i][key] - b[i][key] for i in shared])
    out = {"n": len(d), "mean": float(d.mean()) if len(d) else None}
    if len(d) > 1:
        se = d.std(ddof=1) / np.sqrt(len(d))
        q = stats.t.ppf(0.975, len(d) - 1)
        out["ci"] = [float(d.mean() - q * se), float(d.mean() + q * se)]
        if se > 0:
            tval = d.mean() / se
            out["p two-sided"] = float(2 * stats.t.sf(abs(tval), len(d) - 1))
            out["se"] = float(se)
        else:
            out["p two-sided"] = 1.0 if d.mean() == 0 else 0.0
            out["se"] = 0.0
    return out


def tost(res, band):
    """Equivalence p-value: both one-sided tests that the mean difference lies inside the band."""
    from scipy import stats

    if "se" not in res:
        return 1.0
    if res["se"] == 0:
        return 0.0 if abs(res["mean"]) < band else 1.0
    df = res["n"] - 1
    lo = stats.t.sf((res["mean"] + band) / res["se"], df)
    hi = stats.t.cdf((res["mean"] - band) / res["se"], df)
    return float(max(lo, hi))


def holm(pvalues, alpha):
    """Holm step-down: which of the p-values are rejected at familywise level alpha."""
    order = np.argsort(pvalues)
    reject = np.zeros(len(pvalues), bool)
    for k, j in enumerate(order):
        if pvalues[j] > alpha / (len(pvalues) - k):
            break
        reject[j] = True
    return reject.tolist()


def clopper_pearson(k, n):
    from scipy import stats

    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


def mean_ci(values):
    from scipy import stats

    v = np.array(values, float)
    if len(v) < 2:
        return {"n": len(v), "mean": float(v.mean()) if len(v) else None}
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return {"n": len(v), "mean": float(v.mean()), "ci": [float(v.mean() - h), float(v.mean() + h)]}


def stage1():
    """Every stage-1 number: per-outbreak metrics (CSV) and the findings F1, F2, F4 (JSON)."""
    from scipy import stats

    s0 = json.loads((OUT / "stage0_summary.json").read_text())
    nets, csv = {}, ["network,method,outbreak,rr,top1,top5,logloss,set_size,covered,top5_mass,seconds"]
    for name in NETWORKS:
        per, temps, spread = network_metrics(name)
        for method, d in per.items():
            for i, m in sorted(d.items()):
                csv.append(",".join(map(str, [name, method, i, m["rr"], m["top1"], m["top5"], m["logloss"], m["set size"],
                                              m["covered"], m["top5 mass"], "" if m["seconds"] is None else round(m["seconds"], 2)])))
        nets[name] = {"per": per, "temperatures": temps, "seed spread": spread}
        print(name, {k: len(v) for k, v in per.items()}, flush=True)
    result = {"networks": {}, "rules": "docs/ieee_trans_review.md sections 19.4, 19.8, 19.9, 19.10"}
    ceiling = []
    for name, d in nets.items():
        per = d["per"]
        net = {"temperatures": d["temperatures"], "seed spread": d["seed spread"], "methods": {}}
        for method, m in per.items():
            v = list(m.values())
            k = int(sum(x["covered"] for x in v))
            net["methods"][method] = {
                "MRR": mean_ci([x["rr"] for x in v]), "top-1": mean_ci([x["top1"] for x in v]),
                "top-5": mean_ci([x["top5"] for x in v]), "log-loss": mean_ci([x["logloss"] for x in v]),
                "90% coverage": {"k": k, "n": len(v), "rate": k / len(v) if v else None, "ci": clopper_pearson(k, len(v)) if v else None},
                "90% set size (median)": float(np.median([x["set size"] for x in v])) if v else None,
                "top-5 mass minus hit": paired({i: {"x": x["top5 mass"]} for i, x in m.items()},
                                               {i: {"x": x["top5"]} for i, x in m.items()}, "x"),
                "seconds (median)": float(np.median([x["seconds"] for x in v if x["seconds"] is not None]))
                                    if any(x["seconds"] is not None for x in v) else None}
        if "Exact" in per and "Exact (run B)" in per:
            a, b = per["Exact"], per["Exact (run B)"]
            shared = sorted(set(a) & set(b))[:N_RECHECK]
            mrr_a = float(np.mean([a[i]["rr"] for i in shared])); mrr_b = float(np.mean([b[i]["rr"] for i in shared]))
            agree = sum(a[i]["top person"] == b[i]["top person"] for i in shared)
            net["Monte Carlo re-check"] = {"outbreaks": len(shared), "MRR A": mrr_a, "MRR B": mrr_b, "same top-1 person": agree,
                                           "pass": bool(len(shared) == N_RECHECK and abs(mrr_a - mrr_b) <= 0.01 and agree >= 19)}
        has_ceiling = "Exact" in per and net.get("Monte Carlo re-check", {"pass": True})["pass"]
        net["ceiling"] = has_ceiling
        if has_ceiling:
            ceiling.append(name)
            band = s0[name]["power"]["band"] if name in s0 else 0.03
            net["band"] = band
            net["gaps to exact"] = {method: {k: paired(per[method], per["Exact"], k) for k in ("rr", "top5", "logloss")}
                                    for method in per if not method.startswith("Exact") and method != "annfore told"}
            if "annfore told" in per and "Exact told" in per:
                net["gaps to exact"]["annfore told (vs exact told)"] = {k: paired(per["annfore told"], per["Exact told"], k)
                                                                       for k in ("rr", "top5", "logloss")}
            if "Exact told" in per and "MF" in per:
                told, ex, mf = per["Exact told"], per["Exact"], per["MF"]
                shared = set(told) & set(ex) & set(mf)
                net["F4"] = {"timing gap": paired({i: told[i] for i in shared}, {i: ex[i] for i in shared}, "rr"),
                             "approximation gap": paired({i: ex[i] for i in shared}, {i: mf[i] for i in shared}, "rr"),
                             "timing minus approximation": paired({i: {"x": told[i]["rr"] - ex[i]["rr"]} for i in shared},
                                                                  {i: {"x": ex[i]["rr"] - mf[i]["rr"]} for i in shared}, "x")}
        else:
            base = per.get("MF", {})
            net["vs MF"] = {method: paired(per[method], base, "rr") for method in per if method != "MF"}
        for g in ("MF", "MP"):
            other = "fine" if settings(name)["grid"] == "default" else "default"
            if g in per and f"{g} {other} grid" in per:
                net[f"{g} main grid minus {other} grid"] = paired(per[g], per[f"{g} {other} grid"], "rr")
        result["networks"][name] = net
    # F1: near-optimal (equivalence, TOST) and worse than exact (two-sided), Holm across method x network
    keys = [(n, m) for n in ceiling for m in result["networks"][n]["gaps to exact"]]
    eq = [tost(result["networks"][n]["gaps to exact"][m]["rr"], result["networks"][n]["band"]) for n, m in keys]
    diff = [result["networks"][n]["gaps to exact"][m]["rr"].get("p two-sided", 1.0) for n, m in keys]
    for (n, m), p, r, pd, rd in zip(keys, eq, holm(eq, 0.025), diff, holm(diff, 0.05)):
        g = result["networks"][n]["gaps to exact"][m]["rr"]
        g["TOST p"], g["near-optimal (Holm)"] = p, r
        g["differs from exact (Holm)"] = rd
    # F2: overconfidence (Holm across method x network); exact calibrated on all ceiling networks
    keys = [(n, m) for n in result["networks"] for m in result["networks"][n]["methods"] if m != "Exact (run B)"]
    p_cov, p_mass = [], []
    for n, m in keys:
        c = result["networks"][n]["methods"][m]["90% coverage"]
        p_cov.append(float(stats.binom.cdf(c["k"], c["n"], 0.9)) if c["n"] else 1.0)
        tm = result["networks"][n]["methods"][m]["top-5 mass minus hit"]
        p_mass.append(tm.get("p two-sided", 1.0) / 2 if (tm["mean"] or 0) > 0 else 1.0)
    for (n, m), r1, r2 in zip(keys, holm(p_cov, 0.05), holm(p_mass, 0.05)):
        result["networks"][n]["methods"][m]["overconfident (Holm)"] = {"coverage below 0.90": r1, "top-5 mass above hit": r2,
                                                                       "claim": bool(r1 or r2)}
    calibrated = [n for n in ceiling if result["networks"][n]["methods"]["Exact"]["90% coverage"]["ci"][0] <= 0.9
                  <= result["networks"][n]["methods"]["Exact"]["90% coverage"]["ci"][1]]
    result["F2 exact calibrated"] = {"networks": calibrated, "of": len(ceiling), "needed": math.ceil(7 / 8 * len(ceiling)),
                                     "claim": len(calibrated) >= math.ceil(7 / 8 * len(ceiling))}
    # F4: timing gap exceeds approximation gap, Holm across ceiling networks
    f4 = [n for n in ceiling if "F4" in result["networks"][n]]
    ps = [result["networks"][n]["F4"]["timing minus approximation"].get("p two-sided", 1.0) for n in f4]
    yes = [n for n, r in zip(f4, holm(ps, 0.05)) if r and result["networks"][n]["F4"]["timing minus approximation"]["mean"] > 0]
    result["F4 timing costs more"] = {"networks": yes, "of": len(f4), "needed": math.ceil(5 / 8 * len(ceiling)),
                                      "claim": len(yes) >= math.ceil(5 / 8 * len(ceiling))}
    result["ceiling networks"] = ceiling
    (OUT / "stage1_summary.json").write_text(json.dumps(result, indent=1))
    with gzip.open(OUT / "stage1_metrics.csv.gz", "wt") as h:
        h.write("\n".join(csv) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "networks"}, indent=1))


def welch(a, b):
    """mean(a) - mean(b) for independent samples: estimate, 95% interval, two-sided p (Welch)."""
    from scipy import stats

    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    d, se = float(a.mean() - b.mean()), float(np.sqrt(va + vb))
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1.0
    q = stats.t.ppf(0.975, df)
    p = float(2 * stats.t.sf(abs(d) / se, df)) if se > 0 else (1.0 if d == 0 else 0.0)
    return {"estimate": d, "ci": [d - q * se, d + q * se], "p two-sided": p, "n matched": len(a), "n shifted": len(b)}


def stage2():
    """F3 (prior artifact) and F5 (snapshot bridge), rules in section 19.11; needs stage1_summary's inputs."""
    result = {"rules": "docs/ieee_trans_review.md section 19.11", "F3": {}, "F5": {}}
    stage1_rr = {}
    for name in NETWORKS:
        graph, horizon, _ = load(name)
        n = graph.n_nodes
        st = settings(name)
        per, _, _ = network_metrics(name)
        stage1_rr[name] = {m: {i: x["rr"] for i, x in d.items()} for m, d in per.items()}
        # F3
        if name not in NO_CEILING and "Exact" in per:
            matched_exact = {i: metrics(p, score, src)["rr"]
                             for i, ((p, score), src, _) in exact_posteriors(name, n, "exactcs")["A"].items()}
            shifted_exact = stage1_rr[name]["Exact"]
            net = {"exact": {"matched MRR": float(np.mean(list(matched_exact.values()))) if matched_exact else None,
                             "shifted MRR": float(np.mean(list(shifted_exact.values()))), "n matched": len(matched_exact)}}
            for method in LEARNED:
                by_set = {"matched": {}, "shifted": {}}
                for k in SEEDS:
                    for r in first(read_rows(f"f3_{tag(name)}_{tag(method)}_s{k}"), lambda r: (r["set"], r["outbreak"])).values():
                        p = dense(r["prob"], n)
                        by_set[r["set"]].setdefault(k, {})[r["outbreak"]] = metrics(p, p, r["source"])
                mm, _ = seed_mean(by_set["matched"])
                ms, _ = seed_mean(by_set["shifted"])
                gm = [mm[i]["rr"] - matched_exact[i] for i in mm if i in matched_exact]
                gs = [ms[i]["rr"] - shifted_exact[i] for i in ms if i in shifted_exact]
                if len(gm) > 1 and len(gs) > 1:
                    net[method] = {"matched MRR": float(np.mean([x["rr"] for x in mm.values()])),
                                   "shifted MRR": float(np.mean([x["rr"] for x in ms.values()])),
                                   "D = drop(X) - drop(exact)": welch(gm, gs)}
            result["F3"][name] = net
        # F5
        snap = {}
        for r in first(read_rows(f"snapshot_{tag(name)}"), lambda r: r["outbreak"]).values():
            for m, sp in r["scores"].items():
                snap.setdefault(m, {})[r["outbreak"]] = rank_of_source(dense(sp, n, est.INFEASIBLE), r["source"]) ** -1.0
        for r in first(read_rows(f"snapsme_{tag(name)}"), lambda r: r["outbreak"]).values():
            snap.setdefault("SME", {})[r["outbreak"]] = rank_of_source(dense(r["score"], n, est.INFEASIBLE), r["source"]) ** -1.0
        for method in LEARNED:
            by_seed = {}
            for k in SEEDS:
                rows = first(read_rows(f"snaplearned_{tag(name)}_{tag(method)}_s{k}"), lambda r: r["outbreak"])
                by_seed[k] = {i: metrics(dense(r["prob"], n), dense(r["prob"], n), r["source"]) for i, r in rows.items()}
            mean, sd = seed_mean(by_seed)
            if mean:
                snap[method] = {i: x["rr"] for i, x in mean.items()}
        methods = sorted(set(snap) & set(stage1_rr[name]))
        pairs = {}
        for a, b in itertools.combinations(methods, 2):
            t = paired({i: {"x": v} for i, v in stage1_rr[name][a].items()}, {i: {"x": v} for i, v in stage1_rr[name][b].items()}, "x")
            f = paired({i: {"x": v} for i, v in snap[a].items()}, {i: {"x": v} for i, v in snap[b].items()}, "x")
            flip = bool("ci" in t and "ci" in f and (t["ci"][0] > 0 and f["ci"][1] < 0 or t["ci"][1] < 0 and f["ci"][0] > 0))
            pairs[f"{a} vs {b}"] = {"stage 1": t, "snapshot": f, "flips": flip}
        result["F5"][name] = {"snapshot MRR": {m: mean_ci(list(v.values())) for m, v in snap.items()},
                              "stage-1 MRR": {m: mean_ci(list(stage1_rr[name][m].values())) for m in methods}, "pairs": pairs}
        print(name, "stage 2 done", flush=True)
    # F3 claims: Holm across (learned method x ceiling network), at least ceil(5/8 of the ceiling networks)
    keys = [(n, m) for n, d in result["F3"].items() for m in LEARNED if m in d]
    ps = [result["F3"][n][m]["D = drop(X) - drop(exact)"]["p two-sided"] for n, m in keys]
    for (n, m), r in zip(keys, holm(ps, 0.05)):
        d = result["F3"][n][m]["D = drop(X) - drop(exact)"]
        d["exploits prior (Holm)"] = bool(r and d["estimate"] > 0)
    n_ceiling = len(result["F3"])
    need = math.ceil(5 / 8 * n_ceiling)
    result["F3 claims"] = {m: {"networks": [n for n in result["F3"] if m in result["F3"][n]
                                            and result["F3"][n][m]["D = drop(X) - drop(exact)"]["exploits prior (Holm)"]],
                               "needed": need} for m in LEARNED}
    for m, c in result["F3 claims"].items():
        c["claim"] = len(c["networks"]) >= need
    # F5 claim: some pair flips on at least 4 of the 8 networks
    flips = {}
    for n, d in result["F5"].items():
        for pair, v in d["pairs"].items():
            if v["flips"]:
                flips.setdefault(pair, []).append(n)
    result["F5 claim"] = {"flipping pairs": flips, "needed": 4,
                          "ranking changes": any(len(v) >= 4 for v in flips.values())}
    (OUT / "stage2_summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("F3", "F5")}, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "reference":
        run_reference(sys.argv[2], int(sys.argv[3]))
    elif mode == "tune":
        run_tune(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif mode == "exact":
        run_exact(sys.argv[2])
    elif mode == "methods":
        run_methods(sys.argv[2])
    elif mode == "bp":
        run_bp(sys.argv[2])
    elif mode == "learned":
        run_learned(sys.argv[2], sys.argv[3])
    elif mode == "annfore":
        run_annfore(sys.argv[2])
    elif mode == "learned-seed":
        run_learned(sys.argv[2], sys.argv[3], seed=int(sys.argv[4]))
    elif mode == "f3-learned":
        run_learned(sys.argv[2], sys.argv[3], seed=int(sys.argv[4]), prior="contact")
    elif mode == "f3-exact":
        run_exact_contact(sys.argv[2])
    elif mode == "bp-fine":
        run_bp_fine(sys.argv[2])
    elif mode == "snapshot":
        run_snapshot(sys.argv[2])
    elif mode == "snapshot-sme":
        run_snapshot_sme(sys.argv[2])
    elif mode == "snapshot-learned":
        run_snapshot_learned(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif mode == "exact-chunks":
        run_exact_chunks(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif mode == "summary":
        stage1()
    elif mode == "summary2":
        stage2()
    else:
        stage0()
