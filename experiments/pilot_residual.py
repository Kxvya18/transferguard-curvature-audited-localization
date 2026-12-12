"""Pilot of the physics-informed correction to mean field (rule: docs/ieee_trans_review.md section 16).

Per network: 1,000 training outbreaks (rate drawn uniformly from the grid, never given) and 1,000
test outbreaks at the network's rate, as in the benchmark. Plus the two-axis pilot outbreaks
(seed 101, same order), whose exact-posterior ranks are in outputs/pilot_two_axis.

  SHARD=k/K python -m experiments.pilot_residual features <network>   MF features + baseline ranks
  python -m experiments.pilot_residual gnn <network> <model>           learned baselines, same training outbreaks
  python -m experiments.pilot_residual summary                         train the correction, test, apply the rule
  python -m experiments.pilot_residual contact <network>               MF + contact-start prior on the test outbreaks (16.2b)
With ANY_START=1 the source is anyone present at the start window (section 16.2a); results go to
outputs/pilot_residual_anystart.
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import sys
import time

import numpy as np
from scipy import stats

from experiments.benchmark_localization import DATASETS, PROJECT_ROOT, rank_of_source
from localization import estimators as est
from localization.spread import simulate_outbreak

PROBS = (0.1, 0.3, 0.5, 0.7, 0.9)
N_TRAIN, N_TEST, N_BP = 1000, 1000, 200
SEED = {"train": 501, "test": 502}
ANY_START = os.environ.get("ANY_START") == "1"
OUT = PROJECT_ROOT / "outputs" / ("pilot_residual_anystart" if ANY_START else "pilot_residual")
NETWORKS = ("Hospital", "Primary school", "Office", "High school", "Email-Eu", "CollegeMsg")
GAP = ("CollegeMsg", "Email-Eu", "High school", "Hospital")
COMPETITORS = ("MP", "BP", "SME", "Distance center", "GCNSI", "Temporal GCN", "Arrival GNN")
EXTRA = ("MF contact-start",)  # reported, not part of R2 (section 16.2b)


def tag(name):
    return name.replace(" ", "_")


def draw(graph, name, split, i):
    """Outbreak i of a split; its own seed, so any shard can draw it."""
    _, p, horizon, _ = DATASETS[name]
    for attempt in range(100):
        rng = np.random.default_rng([SEED[split], i, attempt])
        rate = p if split == "test" else float(rng.choice(PROBS))
        ob = simulate_outbreak(graph, rng, rate, horizon, 0.1, any_start=ANY_START)
        if ob is not None:
            return ob, rate
    raise RuntimeError(f"no outbreak: {name} {split} {i}")


def pilot_outbreaks(graph, name, count=40):
    """The two-axis pilot's outbreaks, drawn exactly as experiments/pilot_two_axis.py draws them."""
    _, p, horizon, _ = DATASETS[name]
    rng = np.random.default_rng(101)
    done = 0 if not ANY_START else count  # no exact reference in the any-start setting
    while done < count:
        ob = simulate_outbreak(graph, rng, p, horizon, 0.1)
        if ob is None:
            continue
        yield done, ob
        done += 1


def run_features(name):
    from localization.belief_propagation import bp_scores
    from localization.mean_field import message_passing_scores
    from localization.residual import features

    loader, p, horizon, lookback = DATASETS[name]
    graph = loader(101)
    shard, shards = map(int, os.environ.get("SHARD", "0/1").split("/"))
    folder = OUT / "features"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{tag(name)}_{shard}of{shards}.pkl"

    def todo():
        for i, ob in pilot_outbreaks(graph, name):
            if i % shards == shard:
                yield "pilot", i, ob, p
        for split, count in (("test", N_TEST), ("train", N_TRAIN)):
            for i in range(shard, count, shards):
                yield (split, i, *draw(graph, name, split, i))

    with path.open("wb") as h:
        for split, i, ob, rate in todo():
            ctx = est.build_context(graph, ob, lookback)
            rec = features(ctx)
            rec.update(network=name, split=split, index=i, rate=rate, source=int(ob.source), n_nodes=graph.n_nodes)
            if split == "test":
                s = ob.source
                rec["ranks"] = {
                    "MP": rank_of_source(message_passing_scores(ctx, prob_grid=PROBS, n_start_times=8), s),
                    "SME": rank_of_source(est.sme_posterior(ctx, np.random.default_rng([7, i]), est.pinto_style(ctx)).score, s),
                    "Distance center": rank_of_source(est.distance_center(ctx), s)}
                if i < N_BP:
                    rec["ranks"]["BP"] = rank_of_source(bp_scores(ctx, prob_grid=PROBS, n_start_times=8, damping=0.8), s)
            pickle.dump(rec, h)
            h.flush()
            print(split, i, rec.get("ranks", ""), round(rec["seconds_mf"], 2), flush=True)


def run_gnn(name, model_name):
    import torch
    from localization.learned import predict, train_model

    torch.set_num_threads(2)
    loader, p, horizon, lookback = DATASETS[name]
    graph = loader(101)
    train = (est.build_context(graph, draw(graph, name, "train", i)[0], lookback) for i in range(N_TRAIN))
    model = train_model(model_name, train, seed=0, epochs=15)  # same training outbreaks as the correction
    folder = OUT / "gnn"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{tag(name)}_{tag(model_name)}.jsonl").open("w") as h:
        for i in range(N_TEST):
            ob, _ = draw(graph, name, "test", i)
            ctx = est.build_context(graph, ob, lookback)
            h.write(json.dumps({"index": i, "rank": rank_of_source(predict(model_name, model, ctx), ob.source)}) + "\n")


def run_contact(name):
    from localization.mean_field import contact_start_scores

    loader, p, horizon, lookback = DATASETS[name]
    graph = loader(101)
    folder = OUT / "contact"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{tag(name)}_MF_contact-start.jsonl").open("w") as h:
        for i in range(N_TEST):
            ob, _ = draw(graph, name, "test", i)
            ctx = est.build_context(graph, ob, lookback)
            h.write(json.dumps({"index": i, "rank": rank_of_source(contact_start_scores(ctx, prob_grid=PROBS), ob.source)}) + "\n")
            h.flush()


def load_records():
    out = {}
    for path in sorted(glob.glob(str(OUT / "**" / "*.pkl"), recursive=True)):
        with open(path, "rb") as h:
            while True:
                try:
                    rec = pickle.load(h)
                except EOFError:
                    break
                out.setdefault(rec["network"], []).append(rec)
    return out


def paired(a, b):
    """Mean of a - b (reciprocal ranks) and its 95% t-interval."""
    d = np.asarray(a) - np.asarray(b)
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return {"diff": float(d.mean()), "low": float(d.mean() - half), "high": float(d.mean() + half), "n": int(len(d))}


def summary():
    import torch
    from localization.residual import score, train

    torch.set_num_threads(4)
    records = load_records()
    result, rows = {}, []
    for name in NETWORKS:
        recs = records.get(name, [])
        tr = [r for r in recs if r["split"] == "train"]
        te = sorted((r for r in recs if r["split"] == "test"), key=lambda r: r["index"])
        pi = sorted((r for r in recs if r["split"] == "pilot"), key=lambda r: r["index"])
        if not tr or not te:
            result[name] = {"missing": True, "train": len(tr), "test": len(te)}
            continue
        model, mean, std, fit = train(tr)
        gnn = {}
        for m in ("GCNSI", "Temporal GCN", "Arrival GNN", *EXTRA):
            path = next(iter(glob.glob(str(OUT / "**" / f"{tag(name)}_{tag(m)}.jsonl"), recursive=True)), None)
            if path:
                gnn[m] = {json.loads(l)["index"]: json.loads(l)["rank"] for l in open(path)}

        ranks, ratio = [], []
        for r in te:
            start = time.time()
            corrected = score(model, mean, std, r, r["n_nodes"])
            forward = time.time() - start
            mf = np.full(r["n_nodes"], est.INFEASIBLE)
            mf[r["cands"]] = r["base"]
            row = {"network": name, "index": r["index"], "Corrected": rank_of_source(corrected, r["source"]),
                   "MF": rank_of_source(mf, r["source"]), **r["ranks"]}
            for m, table in gnn.items():
                if r["index"] in table:
                    row[m] = table[r["index"]]
            ranks.append(row)
            ratio.append((r["seconds_mf"] + r["seconds_features"] + forward, r["seconds_mf"]))
        rows += ranks

        def compare(other):
            both = [x for x in ranks if other in x]
            return paired([1 / x["Corrected"] for x in both], [1 / x[other] for x in both]) if len(both) > 1 else None

        mrr = {k: float(np.mean([1 / x[k] for x in ranks if k in x])) for k in ("Corrected", "MF", *COMPETITORS, *EXTRA) if any(k in x for x in ranks)}
        net = {"fit": fit, "test outbreaks": len(te), "MRR": mrr,
               "vs": {k: compare(k) for k in ("MF", *COMPETITORS, *EXTRA)},
               "median seconds total / MF": float(np.median([a for a, _ in ratio]) / max(np.median([b for _, b in ratio]), 1e-9))}

        # gap to the exact posterior on the two-axis outbreaks
        exact = {}
        for path in glob.glob(str(PROJECT_ROOT / "outputs" / "pilot_two_axis" / f"{tag(name)}_shard*.jsonl")):
            for line in open(path):
                row = json.loads(line)
                exact[row["outbreak"]] = (row["rank Exact"], row["methods"]["MF"]["rank"])
        pairs = []
        for r in pi:
            if r["index"] not in exact:
                continue
            mf = np.full(r["n_nodes"], est.INFEASIBLE)
            mf[r["cands"]] = r["base"]
            pairs.append((rank_of_source(score(model, mean, std, r, r["n_nodes"]), r["source"]),
                          rank_of_source(mf, r["source"]), *exact[r["index"]]))
        if pairs:
            c, m, e, m_old = np.array(pairs, dtype=float).T
            gap = np.mean(1 / e) - np.mean(1 / m)
            net["two-axis outbreaks"] = {"n": len(pairs), "MRR corrected": float(np.mean(1 / c)), "MRR MF": float(np.mean(1 / m)),
                                         "MRR exact": float(np.mean(1 / e)), "share of gap closed": float((np.mean(1 / c) - np.mean(1 / m)) / gap) if gap > 0 else None,
                                         "MF rank matches the two-axis run": int(np.sum(np.isclose(m, m_old)))}
        result[name] = net

    done = [n for n in NETWORKS if not result.get(n, {}).get("missing")]
    better = lambda v: v is not None and v["low"] > 0
    worse = lambda v: v is not None and v["high"] < 0
    rule = {
        "R1": all(better(result[n]["vs"]["MF"]) for n in GAP if n in done) and not any(worse(result[n]["vs"]["MF"]) for n in done),
        "R2": {k: {"better on": sum(better(result[n]["vs"][k]) for n in done), "worse on": sum(worse(result[n]["vs"][k]) for n in done)} for k in COMPETITORS},
        "R3": None if ANY_START else float(np.mean([result[n]["two-axis outbreaks"]["share of gap closed"] for n in GAP if n in done and result[n].get("two-axis outbreaks")])) if done else None,
        "R4": max(result[n]["median seconds total / MF"] for n in done) if done else None,
        "R5": all(result[n]["fit"]["held-out log-loss corrected"] <= result[n]["fit"]["held-out log-loss MF"] for n in done),
        "networks complete": done,
    }
    rule["R2 pass"] = all(v["better on"] >= 5 and v["worse on"] == 0 for v in rule["R2"].values())
    needs_r3 = not ANY_START  # section 16.2: no exact reference in the any-start setting
    rule["pass"] = bool(rule["R1"] and rule["R2 pass"] and (not needs_r3 or (rule["R3"] or 0) >= 0.5) and (rule["R4"] or 99) <= 10 and rule["R5"] and len(done) == 6)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"rule": rule, "networks": result}, indent=1))
    with (OUT / "test_ranks.jsonl").open("w") as h:
        for row in rows:
            h.write(json.dumps(row) + "\n")
    print(json.dumps(rule, indent=1))
    for n in done:
        print(n, {k: round(v, 3) for k, v in result[n]["MRR"].items()}, result[n].get("two-axis outbreaks"))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "features":
        run_features(sys.argv[2])
    elif mode == "contact":
        run_contact(sys.argv[2])
    elif mode == "gnn":
        run_gnn(sys.argv[2], sys.argv[3])
    else:
        summary()
