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
"""
from __future__ import annotations

import glob
import itertools
import json
import math
import os
import sys
import time

import numpy as np
from scipy.special import logsumexp

from experiments.benchmark_localization import CONTACTS, DATASETS, HOUR, PROJECT_ROOT, rank_of_source
from localization import estimators as est
from localization import exact_is
from localization.spread import simulate_outbreak, spread
from localization.temporal_graph import load_copenhagen_bt, load_netzschleuder_contacts

PROBS = (0.1, 0.3, 0.5, 0.7, 0.9)
FINE = tuple(round(0.1 * k, 1) for k in range(1, 10))
PARTICLES = 300
NETWORKS = ("Hospital", "Primary school", "Office", "High school", "Email-Eu", "CollegeMsg", "HT2009", "Copenhagen")
HORIZONS = tuple(range(4, 49, 2))
SEED = {"reference": 701, "validation": 702, "train": 703}
N_VAL, N_VAL_BP, N_TRAIN = 100, 50, 1000
# sd of 1/rank(exact) - 1/rank(MF) in the earlier pilot (outputs/pilot_two_axis), for the power rule
EARLIER_SD = {"CollegeMsg": 0.309, "Email-Eu": 0.277, "High school": 0.202, "Hospital": 0.168,
              "Office": 0.179, "Primary school": 0.284}
CONFIGS = {
    "BP": [{"damping": d} for d in (0.5, 0.7, 0.8, 0.9)],
    "SME": [{"width": w, "simulations": m} for w in (0.15, 0.25, 0.5) for m in (100, 300)],
    "Simulation posterior": [{"candidates": c, "simulations": m} for c in (50, 100) for m in (100, 300)],
    "LPSI": [{"alpha": a} for a in (0.3, 0.5, 0.7, 0.9)],
    **{g: [{"lr": lr, "epochs": e} for lr in (1e-3, 5e-3) for e in (15, 30)] for g in ("GCNSI", "Temporal GCN", "Arrival GNN")},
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


def draw(graph, horizon, seed, i):
    """Outbreak i of a set: any-start, rate uniform on [0.1, 0.9], 10% observers; its own seed."""
    for attempt in range(100):
        rng = np.random.default_rng([seed, i, attempt])
        rate = float(rng.uniform(0.1, 0.9))
        ob = simulate_outbreak(graph, rng, rate, horizon, 0.1, any_start=True)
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
    if method in ("GCNSI", "Temporal GCN", "Arrival GNN"):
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


def settings(name):
    """Stage-1 settings of a network: particles, grid, test outbreaks, tuned configurations."""
    s0 = json.loads((OUT / "stage0_summary.json").read_text())[name]
    st = dict(s0["stage 1"])
    if name in NO_CEILING:
        st["test outbreaks"] = N_NO_CEILING
    st["tuning"] = {m: v["config"] for m, v in s0["tuning"].items()}
    return st


def grid(st):
    """(number of start times or None for all, rates) of the grid the stage-0 rule chose."""
    return (None, FINE) if st["grid"] == "fine" else (8, PROBS)


def test_outbreak(graph, horizon, lookback, i):
    ob, rate = draw(graph, horizon, SEED["test"], i)
    return ob, rate, est.build_context(graph, ob, lookback)


def sparse(values, keep):
    idx = np.flatnonzero(keep)
    return {"i": idx.tolist(), "v": [float(f"{x:.6g}") for x in values[idx]]}


def done(prefix, key):
    """Keys of results that earlier runs already wrote (folder $PREVIOUS), so a top-up run skips them."""
    keys = set()
    folder = os.environ.get("PREVIOUS")
    if folder:
        for f in glob.glob(f"{folder}/**/{prefix}_*.jsonl", recursive=True):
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


def run_learned(name, method):
    """Train at the tuned configuration on the stage-0 training outbreaks; softmax of the logits on test."""
    import torch
    from localization.learned import predict, train_model

    torch.set_num_threads(2)
    graph, horizon, lookback = load(name)
    st = settings(name)
    c = st["tuning"][method]
    if len(done(f"learned_{tag(name)}_{tag(method)}", lambda row: row["outbreak"])) >= st["test outbreaks"]:
        return
    train = [est.build_context(graph, draw(graph, horizon, SEED["train"], i)[0], lookback) for i in range(N_TRAIN)]
    start = time.time()
    model = train_model(method, train, seed=0, epochs=c["epochs"], lr=c["lr"])
    trained = time.time() - start
    folder = OUT / "stage1"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"learned_{tag(name)}_{tag(method)}{PART}.jsonl").open("w") as h:
        for i in range(st["test outbreaks"]):
            ob, rate, ctx = test_outbreak(graph, horizon, lookback, i)
            logits = predict(method, model, ctx)
            p = np.exp(logits - logsumexp(logits))
            h.write(json.dumps({"network": name, "method": method, "outbreak": i, "source": int(ob.source),
                                "seconds training": trained, "prob": sparse(p, p > 1e-12)}) + "\n")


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
    else:
        stage0()
