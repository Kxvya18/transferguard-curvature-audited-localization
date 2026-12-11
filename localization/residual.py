"""Physics-informed correction to the mean-field posterior (docs/ieee_trans_review.md section 16).

For each feasible candidate s:  score(s) = MF log-posterior(s) + f(x_s).
x_s comes from mean field's own table over the (start, rate) guesses and from where s sits relative
to the infected observers. f is a small network whose last layer starts at zero, so an untrained
model is exactly mean field. f is trained with log-loss on simulated outbreaks only.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from scipy.special import logsumexp
from torch import nn

from localization import estimators as est
from localization.mean_field import mean_field_loglik

PROBS = (0.1, 0.3, 0.5, 0.7, 0.9)
N_STARTS = 8
FLOOR = -50.0  # stands in for log(0) inside features


def features(ctx) -> dict:
    """Feasible candidates, their MF log-posterior and feature rows, and the time each part took."""
    start = time.time()
    table = mean_field_loglik(ctx, prob_grid=PROBS, n_start_times=N_STARTS)  # (starts x rates, n)
    seconds_mf = time.time() - start
    total = logsumexp(table, axis=0)
    cands = np.flatnonzero(np.isfinite(total))
    t = table[:, cands].reshape(-1, len(PROBS), len(cands))  # (starts, rates, c)
    norm = logsumexp(total[cands])
    base = total[cands] - norm

    # where each candidate's own likelihood sits over the guesses
    own = np.exp(t - total[cands])  # sums to 1 over (start, rate) for each candidate
    by_rate = own.sum(axis=0)  # (rates, c)
    by_start = own.sum(axis=1)  # (starts, c)
    start_pos = np.linspace(0, 1, len(by_start))[:, None]
    rate_pos = np.linspace(0, 1, len(PROBS))[:, None]
    entropy = -(own * np.log(np.maximum(own, 1e-300))).sum(axis=(0, 1))
    peak = t.max(axis=(0, 1)) - total[cands]

    # position relative to the infected observers
    hop = ctx.hop[cands]
    finite = np.where(np.isfinite(hop), hop, np.nan)
    scale = max(np.nanmax(finite), 1.0) if np.isfinite(finite).any() else 1.0
    mean_hop = np.nan_to_num(np.nanmean(finite, axis=1), nan=scale) / scale
    min_hop = np.nan_to_num(np.nanmin(finite, axis=1), nan=scale) / scale
    reached = np.isfinite(hop).mean(axis=1)
    degree = np.array([ctx.static.degree(int(s)) if ctx.static.has_node(int(s)) else 0 for s in cands])

    ob = ctx.outbreak
    is_obs = np.isin(cands, ob.observers)
    times = dict(zip(ob.observers.tolist(), ob.observed_times.tolist()))
    first, span = ctx.infected_times.min(), max(ob.t_observe - ctx.infected_times.min(), 1)
    report = np.array([(times[s] - first) / span if s in times and times[s] < ob.t_observe else 1.0 for s in cands.tolist()])
    infected_obs = is_obs & (report < 1.0)

    X = np.column_stack([
        base,
        np.maximum(np.log(np.maximum(by_rate, 1e-300)), FLOOR).T,  # 5 columns
        (by_start * start_pos).sum(axis=0),  # expected start position, 0 = earliest guess
        (by_rate * rate_pos).sum(axis=0),  # expected rate position
        entropy, peak,
        mean_hop, min_hop, reached, np.log1p(degree),
        is_obs, infected_obs, report,
        np.full(len(cands), np.log(len(cands))),
    ]).astype(np.float32)
    return {"cands": cands, "base": base.astype(np.float32), "X": X,
            "seconds_mf": seconds_mf, "seconds_features": time.time() - start - seconds_mf}


class Correction(nn.Module):
    def __init__(self, d: int, width: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, base, x):
        return base + self.net(x).squeeze(-1)


def _target(rec) -> int | None:
    hit = np.flatnonzero(rec["cands"] == rec["source"])
    return int(hit[0]) if len(hit) else None


def log_loss(model, mean, std, records) -> float:
    """Mean negative log-probability of the true source (records whose source MF keeps)."""
    losses = []
    with torch.no_grad():
        for rec in records:
            k = _target(rec)
            if k is None:
                continue
            logits = model(torch.as_tensor(rec["base"]), torch.as_tensor((rec["X"] - mean) / std))
            losses.append(float(-torch.log_softmax(logits, 0)[k]))
    return float(np.mean(losses))


def train(records, seed: int = 0, max_epochs: int = 300, patience: int = 20, batch: int = 32, lr: float = 1e-3):
    """Fit f on 80% of the records, stop on the held-out 20%. Returns model, scaling, report."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    usable = [r for r in records if _target(r) is not None]
    order = rng.permutation(len(usable))
    cut = int(0.8 * len(usable))
    fit, held = [usable[i] for i in order[:cut]], [usable[i] for i in order[cut:]]
    stacked = np.concatenate([r["X"] for r in fit])
    mean, std = stacked.mean(axis=0), stacked.std(axis=0) + 1e-6
    model = Correction(stacked.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    mf_loss = log_loss(model, mean, std, held)  # untrained = mean field
    best, best_state, waited, epochs = mf_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0, 0
    for epochs in range(1, max_epochs + 1):
        for i in range(0, len(fit), batch):
            optimizer.zero_grad()
            loss = 0.0
            for j in rng.permutation(len(fit))[i:i + batch] if False else range(i, min(i + batch, len(fit))):
                rec = fit[j]
                logits = model(torch.as_tensor(rec["base"]), torch.as_tensor((rec["X"] - mean) / std))
                loss = loss - torch.log_softmax(logits, 0)[_target(rec)]
            (loss / batch).backward()
            optimizer.step()
        fit = [fit[i] for i in rng.permutation(len(fit))]
        current = log_loss(model, mean, std, held)
        if current < best - 1e-4:
            best, best_state, waited = current, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    return model, mean, std, {"held-out log-loss MF": mf_loss, "held-out log-loss corrected": best,
                              "epochs": epochs, "train outbreaks": len(fit), "held-out outbreaks": len(held),
                              "dropped (source ruled out by MF)": len(records) - len(usable)}


def score(model, mean, std, rec, n_nodes: int) -> np.ndarray:
    """Full score vector: corrected log-posterior on feasible candidates, INFEASIBLE elsewhere."""
    out = np.full(n_nodes, est.INFEASIBLE)
    with torch.no_grad():
        out[rec["cands"]] = model(torch.as_tensor(rec["base"]), torch.as_tensor((rec["X"] - mean) / std)).numpy()
    return out
