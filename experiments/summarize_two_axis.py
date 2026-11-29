"""Two-axis pilot summary against rule V/P2/P3 (docs/ieee_trans_review.md section 15). Usage: python experiments/summarize_two_axis.py <folder with jsonl>"""
import json, sys, glob, collections
import numpy as np
from scipy.stats import spearmanr, kendalltau
rows = [json.loads(l) for f in glob.glob(sys.argv[1] + "/**/*.jsonl", recursive=True) for l in open(f)]
by = collections.defaultdict(list)
for r in rows: by[r["network"]].append(r)
viol = sum(m["TV"] > m["bound"] + 1e-9 for r in rows for m in r["methods"].values())
total = sum(len(r["methods"]) for r in rows)
print(f"V: violations {viol}/{total}")
cells = []
taus = {}
for net, rs in by.items():
    mrr_ex = np.mean([1 / r["rank Exact"] for r in rs])
    labels = sorted(set.intersection(*[set(r["methods"]) for r in rs]))
    nb = np.mean([r["BP not converged (share of guesses)"] or 0 for r in rs])
    noise = {k: np.mean([r["noise (half 1 vs half 2)"][k] for r in rs]) for k in ("axis 1", "axis 2", "TV")}
    print(f"\n{net}: n={len(rs)} MRR exact {mrr_ex:.3f}  noise a1 {noise['axis 1']:.3f} a2 {noise['axis 2']:.3f} TV {noise['TV']:.3f}  BP nonconv {nb:.2f}")
    pred, loss = [], []
    for lab in labels:
        ms = [r["methods"][lab] for r in rs]
        a1, a2, tv = (np.mean([m[k] for m in ms]) for k in ("axis 1", "axis 2", "TV"))
        mrr = np.mean([1 / m["rank"] for m in ms])
        print(f"  {lab:34s} a1 {a1:.3f} a2 {a2:.3f} bound {a1+a2:.3f} TV {tv:.3f} MRR {mrr:.3f} loss {mrr_ex-mrr:+.3f}")
        pred.append(a1 + a2); loss.append(mrr_ex - mrr); cells.append((a1 + a2, mrr_ex - mrr))
    taus[net] = kendalltau(pred, loss)[0]
    print(f"  Kendall tau {taus[net]:.2f} over {len(labels)} localizers")
c = np.array(cells)
print(f"\nP2 Spearman over {len(c)} cells: {spearmanr(c[:,0], c[:,1])[0]:.3f}")
print("P3 networks with tau>=0.6:", sum(t >= 0.6 for t in taus.values()), "/", len(taus))
