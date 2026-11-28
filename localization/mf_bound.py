"""Computable upper bound on the error of mean-field (MF) SI marginals and of the MF observation law.

Model (as `spread.spread`): discrete windows; every listed contact {a, c} in window r gives two
independent coins, a -> c and c -> a, each 1 with probability p. If a is infected by time r
(T_a <= r) and the coin a -> c is 1, c is infected by time r + 1. The source s has T_s = tau.
Equivalently: x is infected by time t iff there is a time-respecting path from (s, tau) to x
whose windows r_1 < r_2 < ... lie in [tau, t - 1] and whose coins are all 1.

Mean field: q_x(t + 1) = 1 - (1 - q_x(t)) prod_{c in window t, c ~ x} (1 - p q_c(t)).

Bound (docs/theory.md section 6; every step is checked by experiments/verify_mf_bound.py):
  e_x(t) = q_x(t) - P_x(t) >= 0 (Lemma 1), e(tau) = 0, and
  e_i(t + 1) <= Delta_i(t + 1) + e_i(t) + p * sum_{j ~ i in window t} e_j(t),      (propagation)
  Delta_i(t + 1) <= min(2 A_i, 2p sum_k B_k) + 2p sum_k C_k,                         (one-step covariance)
where, for the partners j_1..j_m of i in window t, Q_x(Z) = P(some all-ones path into (x, t) uses a
coin of Z), Z_i = L_i & (L_j1 | ... | L_jm), A_i = Q_i(Z_i), B_k = Q_jk(L_jk & L_i),
C_k = Q_jk(L_jk & (L_j1 | ... | L_j(k-1))), and L_x is the set of coins that can lie on a path into (x, t).
Each Q is bounded by
  Q_x(Z) <= sum_{coins z = (u -> v, window r) in Z} q_u(r) * p * H^{(v, r + 1)}_x(t),
with H^{(v, b)} the MF marginals of an outbreak started by v at time b (Lemma 1 again, and the
independence of coins in disjoint windows), and by q_x(t) (Q_x <= P_x(t) <= q_x(t)).
Membership: coin z is in L_x iff q_u(r) > 0 and H^{(v, r + 1)}_x(t) > 0 (time-respecting reachability).

Observation law: observer o reports V_o = min(T_o, t_obs). The MF model reports independently with
P~(V_o = y) = q_o(y) - q_o(y - 1) (y < t_obs) and P~(V_o = t_obs) = 1 - q_o(t_obs - 1). Then
  TV(exact joint law, MF product law) <= sum_k min(1, 2 Q_ok(L_ok & (L_o1 | ... | L_o(k-1))))  at t_obs - 1
                                        + sum_o min(1, sum_{y = tau}^{t_obs - 1} e_o(y)).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _contact_matrix(graph, t):
    c = graph.windows[t]
    if not len(c):
        return None
    n = graph.n_nodes
    rows, cols = np.r_[c[:, 0], c[:, 1]], np.r_[c[:, 1], c[:, 0]]
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def mf_marginals_from(graph, start: np.ndarray, b: int, t_end: int, p: float) -> np.ndarray:
    """MF marginals q[t - b, row, x] for t = b .. t_end, one outbreak per row of `start` (rows: 0/1
    initial states at time b, e.g. the identity for 'every node is a source'). Same recursion and
    same contacts as mean_field.mean_field_marginals."""
    q = start.astype(np.float64).copy()
    out = [q.copy()]
    for t in range(b, t_end):
        m = _contact_matrix(graph, t)
        if m is not None:
            q = 1.0 - (1.0 - q) * np.exp(np.asarray(np.log1p(-p * q) @ m))
        out.append(q.copy())
    return np.array(out)


def suffix_tables(graph, tau: int, t_last: int, p: float) -> dict:
    """H[b][t - b] = matrix [v, x] of MF marginals at time t for an outbreak started by v at time b,
    for b = tau + 1 .. t_last and t = b .. t_last (float32)."""
    n = graph.n_nodes
    return {b: mf_marginals_from(graph, np.eye(n), b, t_last, p).astype(np.float32) for b in range(tau + 1, t_last + 1)}


def _coins(graph, r):
    c = graph.windows[r]
    if not len(c):
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    return np.r_[c[:, 0], c[:, 1]], np.r_[c[:, 1], c[:, 0]]


def _coin_rows(graph, qs, H, tau, t, p):
    """Weights c_z = q_u(r) p and rows H^{(v, r+1)}(t)[v, :] for every coin z = (u -> v, r), tau <= r <= t - 1,
    keeping only coins with c_z > 0."""
    weights, rows = [], []
    for r in range(tau, t):
        u, v = _coins(graph, r)
        if not len(u):
            continue
        c = qs[r - tau][u] * p
        keep = c > 0
        if keep.any():
            weights.append(c[keep])
            rows.append(H[r + 1][t - (r + 1)][v[keep]])
    if not weights:
        return None, None
    return np.concatenate(weights), np.concatenate(rows).astype(np.float64)


def bound(graph, source: int, tau: int, t_obs: int, p: float, observers: np.ndarray, H: dict) -> dict:
    """Bound for one source started at tau. Returns the MF marginals qs[t - tau] (t = tau .. t_obs - 1),
    the bound E[t - tau] >= q - P on every node, and the bound eps on TV(exact observation law, MF law)."""
    n, t_last = graph.n_nodes, t_obs - 1
    start = np.zeros((1, n))
    start[0, source] = 1.0
    qs = mf_marginals_from(graph, start, tau, t_last, p)[:, 0, :]
    E = np.zeros_like(qs)
    for t in range(tau, t_last):  # states at t, Delta at t + 1
        delta = np.zeros(n)
        c = graph.windows[t]
        if len(c) and t > tau:
            w, R = _coin_rows(graph, qs, H, tau, t, p)
            if w is not None:
                W, Pm = w[:, None] * R, R > 0
                partners = {}
                for a, b in c:
                    partners.setdefault(int(a), []).append(int(b))
                    partners.setdefault(int(b), []).append(int(a))
                for i, js in partners.items():
                    if i == source:
                        continue  # S_s(t) = 0 for sure: no covariance
                    js = [j for j in js if j != source]  # partner s gives the constant factor 1 - p
                    if not js:
                        continue
                    union = Pm[:, js].any(axis=1)
                    A = min(W[union, i].sum(), qs[t - tau][i])
                    B = [min(W[Pm[:, i], j].sum(), qs[t - tau][j]) for j in js]
                    C, seen = [], np.zeros(len(w), dtype=bool)
                    for j in js:
                        C.append(min(W[seen, j].sum(), qs[t - tau][j]))
                        seen |= Pm[:, j]
                    delta[i] = min(1.0, min(2 * A, 2 * p * sum(B)) + 2 * p * sum(C))
        m = _contact_matrix(graph, t)
        spread_err = (p * (m @ E[t - tau])) if m is not None else 0.0
        E[t + 1 - tau] = np.minimum(qs[t + 1 - tau], delta + E[t - tau] + spread_err)
        E[t + 1 - tau, source] = 0.0  # q_s = P_s = 1
    # observation law
    joint = 0.0
    obs = [int(o) for o in observers if int(o) != source]
    w, R = _coin_rows(graph, qs, H, tau, t_last, p) if t_last > tau else (None, None)
    if w is not None and obs:
        W, Pm = w[:, None] * R, R > 0
        seen = np.zeros(len(w), dtype=bool)
        for o in obs:
            joint += min(1.0, 2 * min(W[seen, o].sum(), qs[-1][o]))
            seen |= Pm[:, o]
    marginal = sum(min(1.0, E[:, o].sum()) for o in obs)
    return {"q": qs, "E": E, "eps": min(1.0, joint + marginal), "eps joint": joint, "eps marginal": marginal}


def mf_observation_logprob(qs: np.ndarray, tau: int, t_obs: int, observers, reports) -> float:
    """log P~(reports) under the MF product law (no floor)."""
    total = 0.0
    for o, y in zip(observers, reports):
        y = int(y)
        if y < t_obs:
            hit = qs[y - tau][o] - (qs[y - 1 - tau][o] if y - 1 >= tau else 0.0)
        else:
            hit = 1.0 - qs[t_obs - 1 - tau][o]
        if hit <= 0:
            return -np.inf
        total += np.log(hit)
    return total


def dmp_marginals(graph, source: int, tau: int, t_end: int, p: float) -> np.ndarray:
    """Infection probabilities m[t - tau, x] (t = tau .. t_end) from dynamic message passing, one known
    source, with the same equations as mean_field.message_passing_loglik."""
    n = graph.n_nodes
    pairs = np.concatenate([graph.windows[t] for t in range(tau, t_end) if len(graph.windows[t])] or [np.zeros((0, 2), int)])
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    src, dst = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
    m = len(pairs)
    reverse = np.r_[np.arange(m, 2 * m), np.arange(m)]
    index = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(src, dst))}
    incoming = sp.csr_matrix((np.ones(2 * m), (np.arange(2 * m), dst)), shape=(2 * m, n))
    alive = np.ones(n)
    alive[source] = 0.0
    theta, phi = np.ones(2 * m), np.zeros(2 * m)

    def cavity(theta):
        log_theta = np.log(np.maximum(theta, 1e-300))
        log_in = np.asarray(log_theta @ incoming)
        return alive[src] * np.exp(log_in[src] - log_theta[reverse])

    ps = cavity(theta)
    phi += 1.0 - ps  # the source is infected at tau (as `live` in message_passing_loglik)
    out = []
    for t in range(tau, t_end + 1):
        log_theta = np.log(np.maximum(theta, 1e-300))
        out.append(1.0 - alive * np.exp(np.asarray(log_theta @ incoming)))
        if t == t_end:
            break
        c = graph.windows[t]
        if not len(c):
            continue
        edges = np.unique([index[(int(a), int(b))] for a, b in c] + [index[(int(b), int(a))] for a, b in c])
        theta[edges] -= p * phi[edges]
        phi[edges] *= 1.0 - p
        new_ps = cavity(theta)
        phi -= new_ps - ps
        ps = new_ps
    return np.array(out)
