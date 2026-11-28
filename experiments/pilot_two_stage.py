"""Two-stage localizer pilot (rule: docs/ieee_trans_review.md section 13). Start and rate unknown.
Outbreaks: the first <count> of the BP comparison (seed 101, true rate, 10% observers), so they pair
with the belief-propagation tables.

Run:  SHARD=i/n python -m experiments.pilot_two_stage <network> <count>
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from experiments.benchmark_localization import DATASETS, PROJECT_ROOT, rank_of_source
from localization import estimators as est
from localization.two_stage import two_stage
from localization.spread import simulate_outbreak

KS = (5, 10, 20)


def main(name, count):
    loader, p, horizon, lookback = DATASETS[name]
    graph = loader(101)
    rng = np.random.default_rng(101)
    shard, shards = map(int, os.environ.get("SHARD", "0/1").split("/"))
    folder = PROJECT_ROOT / "outputs" / "pilot_two_stage"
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
        ctx = est.build_context(graph, ob, lookback)
        start = time.time()
        r = two_stage(ctx, ks=KS, rng=np.random.default_rng(5000 + done))
        row = {"network": name, "outbreak": done, "Mean-field": rank_of_source(r["mean field"], ob.source),
               **{f"Two-stage k={k}": rank_of_source(r["scores"][k], ob.source) for k in KS},
               "source in top 20": bool(ob.source in r["top"]),
               "grid points re-ranked": r["grid points re-ranked"], "weight re-ranked": r["weight re-ranked"],
               "seconds MF": r["seconds MF"], "seconds PF (k=20)": r["seconds PF"], "seconds": time.time() - start}
        with path.open("a") as h:
            h.write(json.dumps(row) + "\n")
        print(done, row, flush=True)
        done += 1


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
