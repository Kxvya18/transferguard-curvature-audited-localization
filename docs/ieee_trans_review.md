# Referee report, as for IEEE Transactions on Network Science and Engineering (2026-11-25)

Scope: everything finalised so far (results in `outputs/tables.json`, `docs/internal_review.md`),
excluding the four checks still running (BP damping, trivial Twitter baselines, selection
temperature, observer fraction). Written as a strict Transactions referee would, after reading
the closest prior work.

## 1. Summary of the submission (as it would be submitted)

Mean-field (MF) likelihood for single-source localization on temporal contact networks from
timed reports of a sparse set of observers, with the start time and spreading rate summed out
over a grid. Claims: near-exact; better than belief propagation (BP) on six real contact
networks at 30-1500x lower cost; makes active test selection and calibrated source sets
practical; finds the origin of real outbreaks (SARS 2003, H1N1 2009, Omicron clusters, Twitter).

## 2. Novelty: moderate, and at risk on three fronts

| Component | Closest prior work | Verdict |
|---|---|---|
| MF forward recursion on temporal contacts with test observations | Baker et al., PNAS 2021 (simple mean field and BP for risk inference from contact-tracing data); Lokhov et al., PRE 2014 (DMP for the origin, static network) | Not new. Must be cited as the engine; our use for source likelihood from timed reports is an adaptation |
| Summing out the unknown start time | Antulov-Fantulin et al., PRL 2015 (marginalise over start times, temporal networks); Sterchi et al., Sci Rep 2023 (source and start jointly unknown) | Not new as an idea; new only in being exact under MF and cheap |
| Active test selection | Sterchi et al. 2023 (same joint criterion, by simulation) | Our criterion ties theirs; the contribution is cost (0.9 s vs 611 s per pick), not a new criterion |
| Source sets with guaranteed coverage | Dawkins, Li and Xu, ICML 2021 (confidence sets for the source, finite-sample, any network, no calibration outbreaks needed) | **Serious.** Our split-conformal sets need exchangeable calibration outbreaks; theirs do not. Not compared, not cited. As it stands a referee calls C5 non-novel |
| Lemma 1 (MF upper-bounds SI marginals), Lemma 2 (safe pruning) | Classical MF/SI results; pruning by time-respecting reachability is standard | Correct but shallow; cannot carry the theory |

What is genuinely new: (i) the empirical finding that a cheap MF likelihood, used end to end with
unknown start and rate, beats BP on every real contact network tested; (ii) the explanation of
why (Section 3); (iii) the pre-registered real-outbreak evaluation with independently known
origins. A TNSE referee would rate novelty "incremental unless (ii) is made rigorous".

## 3. Technical depth: the mechanism claim is wrong as written

`docs/theory.md` §5 says MF beats BP because real networks are loopy and BP is exact only on
trees (7 networks, correlation with clustering). The project's own controlled data contradict
that:

- Told the true start and rate, BP is **better** than MF on High school (0.485 vs 0.378),
  Primary school (0.714 vs 0.281) and dense synthetic graphs (1.0 vs 0.83-0.90); MF is better
  only on Hospital (0.469 vs 0.407). (`outputs/mechanism/diagnostics*.jsonl`, 3-30 outbreaks each.)
- BP fails to converge on 83-100% of the (start, rate) grid points on the real networks, but
  on only 0-33% when told the truth.
- In the controlled synthetic grid, BP wins at degree 4 (more cycles) and loses at degree 16-32
  (fewer cycles): loop density does not order the gap.

So the supported mechanism is: **BP's Bethe evidence is unreliable at the wrong (start, rate),
where it does not converge, and that corrupts the sum over start and rate; MF's evidence is a
finite forward recursion and stays usable.** MF wins as an end-to-end estimator under parameter
uncertainty, not because its marginals are better. This is a sharper and more defensible
contribution, but it is currently based on 3-30 outbreaks per network and is not in the text.

Consequences:
- Claim C2 must be rephrased ("with unknown start and rate").
- A referee will ask for the obvious stronger BP baseline: BP whose (start, rate) weights come
  from a convergent evidence (for example MF weights, or dropping non-converged grid points).
  The repository's "hybrid" (MF weights, BP marginals) is exactly this and must be reported, not
  dropped; if it beats MF, the paper's hero changes.
- §5 of theory.md must be replaced.

## 4. Experimental evaluation

Strengths: identical outbreaks across methods; 200 outbreaks per network; paired bootstrap
intervals and Wilcoxon tests; pre-registered real test sets scored once; losses reported.

Weaknesses a referee will raise:

E1. Scale. Largest contact network 1,899 nodes; Twitter subgraphs at most 4,000 people. Memory
is O(K n) per grid point. TNSE expects 10^4-10^5 nodes or an honest bound. No scalability
experiment exists.

E2. Baseline coverage. Learned models (GCNSI, temporal GCN, Arrival GNN) were beaten on 6
networks (`outputs/mean_field_vs_learned`, 2 seeds, MF 0.46-0.53 vs best GNN 0.31-0.40), but
they are 2019-2022 models, are not on the 200-outbreak protocol, and the soft-margin estimator
of Antulov-Fantulin et al. (the standard temporal-network baseline) is run only on Growing PA.

E3. Confidence sets: no comparison to Dawkins et al. 2021 (see §2).

E4. Small effects. Office +0.043, Hospital +0.057, CollegeMsg +0.066 (Holm p = 0.048) in MRR;
top-1 differences are a few points. A referee asks for effect sizes in people (rank, set size),
not only MRR.

E5. Real outbreaks. Strongest evidence is n = 2 (SARS, H1N1) with a 2014 flight network for 2003
and 2009. Twitter is a tie in MRR. Single-country variants are a loss. Region-level variants win
(0.694 vs 0.424, chance 0.225) on 7 clusters. Together: suggestive, not conclusive; must be
presented as such.

E6. Single synthetic family. Growing PA is the only synthetic network; no SIR, no
heterogeneous rates, no reporting delays in the main simulations (the code has them).

## 5. Presentation risks (from the OJCS round)

- One naming table for methods (OJCS R2.7 was about this).
- All settings listed: grid sizes, floor 1e-4, temperature 2.0, 100-hypothesis cut, BP damping
  and priors (OJCS R2.2).
- Counts and seeds in one table (OJCS R2.4).
- Derived differences from unrounded values (OJCS R2.6): `make_tables.py` does this.

## 6. Recommendation

As the results stand: **major revision**. Publishable at Transactions level if (a) the mechanism
in §3 is established on enough outbreaks and becomes the central technical contribution,
(b) the stronger BP variant is reported, (c) the confidence-set comparison to Dawkins et al. is
added or the claim dropped, and (d) a scalability experiment is added. Without (a), a referee
will judge the paper an incremental, well-executed benchmark.

## 7. Required new executions

| # | Run | Why |
|---|---|---|
| X1 | MF vs BP told the true start and rate, with BP convergence rates, 200 outbreaks on Hospital, High school, Primary school, Office | Establish the mechanism (§3) at the same scale as the main table |
| X2 | Hybrid (MF weights, BP marginals) on the same 200 outbreaks | The stronger BP baseline a referee will demand |
| X3 | Dawkins et al. 2021 confidence sets vs our conformal sets (size, coverage), Hospital and Office | Novelty of C5 |
| X4 | Scalability: MF time and memory on a 10^4-10^5-node temporal network (e.g. SNAP sx-mathoverflow / wiki-talk temporal), with and without pruning | E1 |
| X5 | Soft-margin estimator (Antulov-Fantulin) and the learned models on the 200-outbreak protocol, at least 3 networks | E2 |
| X6 | SIR and heterogeneous-rate outbreaks on 2 networks (code exists) | E6 |

## 8. Outcomes of the four checks (2026-11-25), decided by rules fixed beforehand

| Check | Result | Rule fixed in advance | Decision |
|---|---|---|---|
| M1 BP damping (20 outbreaks each) | Damping 0.8 helps BP: Hospital 0.398 (0.5: 0.316), Office 0.574 (0.5: 0.534); Primary school stays poor at every damping (<= 0.155); BP fails to converge on 20-73% of runs at every damping | "If BP improves materially at another damping, rerun the BP table at that damping" | BP table rerun at damping 0.8 on all 6 real networks, same outbreaks (running). The main BP comparison uses whichever damping is better for BP |
| M3 Twitter trivial baselines (681 cascades) | "Infected followers" (count of a candidate's followers who retweeted) 0.531 / 0.526 vs mean field 0.518 / 0.506; difference -0.013 [-0.039, +0.012] and -0.020 [-0.044, +0.004] | "If the trivial follower baselines match mean field, the Twitter section is cut" | **Twitter removed as evidence for the claim.** The fitted model has no spread between ordinary users, so it reduces to follower counting. Kept, if at all, as one sentence in limitations |
| M4 Selection temperature 1 / 2 / 4 | Our criterion 0.507-0.551 (Hospital), 0.629-0.660 (Email-Eu); joint criterion 0.537-0.674 | none | Robust within +/-0.04; report T = 2 with this range |
| M5 Observer fraction 5% / 20% (40 each) | MF >= BP in 5/6 settings (Office 5%: -0.008, tie); significant on High school only | none | Supports C2 directionally; reported as robustness |

### 8.1 BP table rerun at damping 0.8 (200 outbreaks per network, same outbreaks, all methods recomputed; GitHub run 45626125350)

Damping 0.8 is better for BP on every network (e.g. Email-Eu 0.320 -> 0.392, High school 0.315 -> 0.401),
so by the rule above it is the main BP baseline. Mean field minus BP (MRR, bootstrap 95%):

| Network | MF | BP (0.8) | MP | MF - BP (0.8) |
|---|---|---|---|---|
| Hospital | 0.298 | 0.266 | 0.297 | +0.032 [-0.004, +0.068] |
| Primary school | 0.366 | 0.196 | 0.371 | **+0.170 [+0.117, +0.224]** |
| Office | 0.459 | 0.448 | 0.477 | +0.011 [-0.024, +0.045] |
| High school | 0.434 | 0.401 | 0.442 | +0.033 [-0.010, +0.077] |
| Email-Eu | 0.443 | 0.392 | 0.440 | **+0.051 [+0.004, +0.098]** |
| CollegeMsg | 0.395 | 0.405 | 0.448 | -0.010 [-0.057, +0.039] |

**Verdict change, caused by this new evidence:** claim C2 "MF beats BP on all six real networks" no
longer holds against BP at its best damping. What holds: MF is never significantly worse than
BP, is clearly better on 2/6 (Primary school large, Email-Eu), is directionally better on 3 more,
needs no damping tuning, and is 30-1500x cheaper. BP's accuracy moves by up to 0.09 MRR with
damping; MF has no such setting. Message passing (our likelihood with a DMP engine) is the best
of the three on CollegeMsg and Office. The headline must become "matches or beats tuned BP at a
fraction of the cost, with no tuning", and the mechanism section must say that damping that makes
BP converge more often closes most of the gap, which is consistent with the non-convergence mechanism.

## 9. Outcomes of X1-X6 (GitHub run 45619114205; `outputs/trans_runs_summary.txt`, `experiments/summarize_trans_runs.py`)

X1/X2 and X6 ran BP at damping 0.5 (launched before 8.1). The told-the-truth comparison is not
affected by damping much (BP converges when told: 76-99%), but end-to-end BP numbers in X1/X6
are for damping 0.5 and are quoted as such.

| Item | Result | Decision |
|---|---|---|
| X1 mechanism, 200 outbreaks x 4 networks | Told the true start and rate, BP and MF **tie** on all four (BP - MF: -0.009, +0.002, -0.004, +0.002; all intervals across 0). BP fails to converge at some grid point in 78-98% of outbreaks, but only 1-24% when told. MF's end-to-end advantage sits in the outbreaks where BP failed somewhere on the grid (High school +0.148, Office +0.068); where BP converged everywhere the gap is gone (n small) | **Mechanism established, with a correction:** the earlier small-sample finding "BP is better than MF when told" (3-30 outbreaks) does not hold at 200; the marginals are equally good. The whole end-to-end difference comes from BP's evidence at the wrong (start, rate). Verdict change caused by the larger sample |
| X2 hybrid (MF weights, BP marginals) | Ties MF on all four (+0.006, +0.018, -0.001, -0.004) and beats plain BP | Confirms the mechanism: give BP reliable weights and its loss disappears. MF stays the method (same accuracy, 30-1500x cheaper); hybrid reported as the strongest BP variant |
| X3 Dawkins et al. sets (true rate given to Dawkins, 90%) | Hospital: Dawkins 20.7 people, coverage 0.92, 133 s/outbreak vs ours 25, 0.92. Office (187 of 200, run hit the time limit): Dawkins 33, coverage 0.99 (over-covers), 993 s vs ours 18, 0.92 | Comparable, and Dawkins needs no calibration outbreaks. **By the rule, the conformal-set contribution is dropped**; Dawkins sets are cited, and MF is reported as a usable test statistic for them |
| X4 scalability | sx-mathoverflow, all 24,759 users: 29 s, 9.4 GB; 10,000 users 4.5 s, 1.5 GB; sx-askubuntu 20,000 users 17 s, 6.1 GB; 50,000 and 157,222 users fail (out of memory on a 16 GB runner). MF beats distance center at every size | Time scales well, memory does not: all candidates are propagated at once (candidates x n per step). Fix: propagate candidates in batches (memory ~ batch x n). Until then, the stated limit is ~25k nodes on 16 GB |
| X5 baselines, 180 outbreaks x 4 networks | MF beats SME (Antulov-Fantulin 2015) everywhere by +0.14 to +0.28. Against learned models: MF better on High school (+0.15/+0.16) and Office (+0.08/+0.10); tie with Temporal GCN on Hospital (-0.050 [-0.107, +0.008]) and with Arrival GNN on Email-Eu (-0.014 [-0.068, +0.040]) | Replaces the 2-seed claim "MF beats the learned models on 6 networks" with: better on 2/4, tie on 2/4, with no training (the GNNs train on 600 outbreaks of the same network and rate) |
| X6 SIR / uneven rates, 100 each x 4 networks | MF >= BP (damping 0.5) in 8/8, significant in 5; MF >> time-respecting TOA in 8/8 (+0.12 to +0.36); MF = message passing | Robustness to model error supported; BP column to be quoted as damping 0.5 |

### Claim after X1-X6 and 8.1 (stable from here unless new evidence)

Under unknown start time and rate, a mean-field likelihood localizes the source as well as or
better than belief propagation at its best damping, at 30-1500x lower cost and with nothing to
tune, because what decides end-to-end accuracy is the reliability of the evidence used to sum
out (start, rate), not the accuracy of the marginals: told the truth both are equally accurate,
BP's evidence breaks where BP does not converge (78-98% of outbreaks), and giving BP mean-field
weights removes its entire loss. Mean field is within noise of the exact likelihood on 3 of 4
networks (particle-filter reference).

Remaining before writing: (1) batched candidates for X4 (memory), (2) the theorem in theory.md
replacing section 5, (3) Biazzo et al. 2022 cited and, if feasible, compared, (4) X1/X6 BP at
damping 0.8 for consistency (optional; the told comparison does not depend on it).

## 10. X4 rerun after the memory fix (GitHub run 45744233371)

Fix: pruning by a backward latest-departure pass (observers x n instead of n x n) and candidates
propagated in batches (memory ~ batch x n). Results are bit-identical to the old code
(checked on Hospital, High school, Email-Eu, Office).

| Network | Users | Contacts | Outbreaks | Median time | Peak memory | MF - distance center (RR, 95% CI) |
|---|---|---|---|---|---|---|
| sx-mathoverflow top 1,000 | 1,000 | 128,820 | 20 | 0.4 s | 5 MB | +0.236 [+0.066, +0.422] |
| sx-mathoverflow top 5,000 | 5,000 | 228,753 | 20 | 4.1 s | 37 MB | +0.135 [+0.002, +0.295] |
| sx-mathoverflow, all | 24,759 | 294,293 | 20 | 30 s | 183 MB (was 9.4 GB) | +0.111 [-0.064, +0.294] |
| sx-askubuntu top 50,000 | 50,000 | 386,134 | 10 | 55 s | 369 MB (was out of memory) | -0.110 [-0.394, +0.151] |
| sx-askubuntu, all | 157,222 | 549,914 | 10 | 286 s | 695 MB (was out of memory) | -0.078 [-0.238, +0.071] |
| sx-superuser, all | 192,409 | 857,643 | 10 | 571 s | 856 MB | **-0.322 [-0.592, -0.070]** |
| wiki-talk-temporal, all | ~1.1M | - | 0 | - | - | runner shut down after 41 min (most likely out of memory loading or propagating; not diagnosed) |

Decision:
- **Cost: closed.** Memory now grows linearly in n; mean field runs on 1.9 x 10^5 nodes in
  under 1 GB and about 10 minutes per outbreak on one core. The stated limit becomes
  ~2 x 10^5 nodes; 10^6 (wiki-talk) is not shown and is not claimed.
- **Accuracy at this scale: a new negative result, recorded as is.** With 1% observers on
  10^5-node Q&A networks, outbreaks have only 3-4 infected observers. Mean field beats distance
  center on sx-mathoverflow (significant at 1k and 5k), ties on sx-askubuntu, and is
  significantly worse on sx-superuser (n = 10, so the size of the gap is uncertain but its
  sign is not). The earlier sentence "MF beats distance center at every size" (section 9,
  20k users) does not hold beyond ~25k nodes and is withdrawn.
- For the paper: the scalability section reports cost (time, memory) at every size and accuracy
  only with this caveat. Before writing, one check is worth doing: 50 outbreaks on
  sx-superuser and sx-askubuntu, to tell whether the loss is a sparse-observation regime
  (3 infected observers) or something specific to these networks.

### 10.1 Check of the large-network accuracy drop (rules fixed before running)

Design: sx-superuser (all) and sx-askubuntu (all), observers 1% and 10%, 50 outbreaks per cell
(5 shards x 10, seeds 1300-1304 for 1%, 1400-1404 for 10%). Each row also holds mean field told
the true start and rate ("MF, told"). Paired bootstrap 95% intervals on reciprocal rank.

- R1 (observation regime): if at 10% observers MF - distance center has an interval that is not
  below 0 on both networks, the 1% loss is a sparse-observation regime; the paper states the
  regime (few infected observers) as a limit. If MF is still significantly worse at 10%, the
  loss is network-specific and must be diagnosed before the scalability section is written.
- R2 (where the loss comes from): if MF, told - MF has an interval above 0 and MF, told is not
  below distance center, the loss comes from summing out (start, rate) on these daily-binned
  networks; otherwise it is the likelihood itself (mean-field independence on these graphs).
- Both rules are also reported stratified by number of infected observers (3, 4-5, 6+).

### 10.2 Result of the check (GitHub run 45757095913, 50 outbreaks per cell)

| Network, observers | Infected observers (median, range) | MRR MF / MF told / distance | MF - distance | MF told - MF |
|---|---|---|---|---|
| sx-superuser, 1% | 3 (3-5) | 0.203 / 0.311 / 0.137 | +0.067 [-0.025, +0.160] | +0.108 [+0.032, +0.193] |
| sx-superuser, 10% | 4 (3-13) | 0.367 / 0.524 / 0.238 | +0.128 [-0.007, +0.261] | +0.157 [+0.063, +0.253] |
| sx-askubuntu, 1% | 3 (3-5) | 0.287 / 0.443 / 0.157 | **+0.130 [+0.004, +0.254]** | +0.155 [+0.063, +0.254] |
| sx-askubuntu, 10% | 4 (3-11) | 0.392 / 0.539 / 0.187 | **+0.205 [+0.111, +0.302]** | +0.147 [+0.065, +0.231] |

Decision (rules of 10.1):
- **The loss in 10 does not replicate.** On 50 fresh outbreaks at the same setting (1%, all
  users), MF is ahead of distance center on both networks (significant on sx-askubuntu,
  +0.067 with an interval across 0 on sx-superuser). The 10-outbreak result (-0.322 on
  sx-superuser) was a small-sample result: reciprocal rank is heavy-tailed, and 10 outbreaks
  were too few. **Correction to 10:** the sentence "the size of the gap is uncertain but its
  sign is not" was wrong and is withdrawn; so is "a new negative result". Verdict change caused
  by the larger sample, as in X1.
- R1: at 10% observers MF - distance is not below 0 on either network (significant on
  sx-askubuntu). There is no network-specific loss to diagnose.
- R2: MF told beats MF by +0.11 to +0.16 in all four cells (all intervals above 0), and MF told
  beats distance center everywhere. So on these daily-binned networks, summing out the start and
  rate costs 0.11-0.16 MRR. This is the first term of Theorem 1 (theory.md §5): the cost of not
  knowing (start, rate) is in the weights. It is reported as a limit, not hidden.
- For the paper: X4 reports cost at every size (§10 table) and accuracy from these 50-outbreak
  cells (pooled with nothing; the 10-outbreak runs are kept in outputs/scalability for the
  record and described as too small). Statement: up to 1.9 x 10^5 nodes, MF ranks the source
  ahead of or level with distance center, with significant gains on sx-askubuntu; knowing the
  start and rate would add 0.11-0.16.

## 11. Biazzo et al. 2022 (autoregressive neural network), rules fixed before running

Paper: Biazzo, Braunstein, Dall'Asta, Mazza, "A Bayesian generative neural network framework for
epidemic inference problems", Sci. Rep. 12:19673 (2022). Code: github.com/ocadni/annfore
(commit ee39c69) and github.com/ocadni/annfore-results. Their patient-zero setting: start time
and rate known, full final snapshot, N ~ 100, T = 15, 10,000 annealing steps x 10,000 samples,
on a GPU (their batch scripts allow 25 h per 5 instances). Reported on their hospital network:
patient zero found in 74% of instances vs 54% for SIB.

Our runs (localization/ann_biazzo.py, experiments/compare_ann.py): their library and default
settings, told the true start and rate (it needs them), our sparse timed reports (10% observers),
on GitHub Actions CPUs.

- Stage A, conversion check: 20 tiny temporal graphs (5-7 people, 4-5 windows, 5-7 contacts),
  exact source posterior by enumerating every transmission coin. **Pass if mean TV(exact, ANN)
  <= 0.05 at 1000 x 1000** (it is meant to be near-exact on tiny graphs). If it fails, the
  conversion or the budget is wrong, and no comparison is run until that is fixed. Mean field
  (told) TV is reported alongside for reference.
- Stage B, budget: Hospital, 8 outbreaks (seed 101) at 100, 300 and 1000 annealing steps x 1000
  samples, for time and accuracy. Main budget = the largest at which 40 outbreaks per network fit
  in the Actions time limit; the MRR at a third of that budget is reported as a saturation check.
- Stage C, comparison: Hospital and Office, 40 outbreaks each, seed 101 (the same outbreaks as the
  belief-propagation tables). Paired bootstrap 95% intervals on reciprocal rank:
  ANN told vs MF told (same information) and ANN told vs MF (not told).
- Decision: if ANN told beats MF told (interval above 0), the paper says so: the network is more
  accurate given the start and rate, at its measured cost, and needs both (or its own EM for the
  rate, start still given). If they tie, MF matches it with no training at a fraction of the
  cost. Biazzo et al. is cited in either case.

### 11.1 Stages A and B (GitHub runs 45777152246, 45778422738)

- **Stage A passes.** 20 tiny graphs: mean TV(exact, ANN) = 0.006 (max 0.056), same top person as
  the exact posterior in 20/20; mean field told 0.015 (max 0.197). The conversion to annfore
  (time convention, observations, no recovery) is correct.
- **Stage B, Hospital, 8 outbreaks (1000 samples per step):**

| Annealing steps | MRR ANN told | MRR MF told | MRR MF | Median s per outbreak (ANN) |
|---|---|---|---|---|
| 100 | 0.266 | 0.461 | 0.323 | 152 |
| 300 | 0.266 | 0.461 | 0.323 | 406 |
| 1000 | 0.385 | 0.461 | 0.323 | 1210 |

  Not saturated (0.266 -> 0.385 from 300 to 1000 steps). By the rule, no comparison until the
  budget saturates: next, 3000 x 1000, 1000 x 3000 and 1000 x 10000 (their sample count) on the
  same 8 outbreaks. In most outbreaks where ANN misses, it ranks the source 40-70 of 75 (no mass
  on it), i.e. the trained network concentrates on other explanations; whether more training
  fixes this is what the next budgets show.

### 11.2 Budget pilot result (GitHub run 45788043645) and stage C budget

Hospital, same 8 outbreaks (MF told 0.461, MF 0.323):

| Steps x samples | 100x1000 | 300x1000 | 1000x1000 | 3000x1000 | 1000x3000 | 1000x10000 |
|---|---|---|---|---|---|---|
| MRR ANN told | 0.266 | 0.266 | 0.385 | 0.410 | 0.364 | 0.342 |
| Median min per outbreak | 3 | 7 | 20 | 45 | 50 | 210 |

- Saturated from 1000 steps: more samples (their 10,000 included) do not help; 3x more steps
  adds 0.025. **Stage C budget = 3000 x 1000** (best and affordable); the third of it
  (1000 x 1000) is within 0.025, which is the saturation check of section 11.
- The misses are not under-training: in outbreaks 0, 1, 4 the source ranks 40-66 of 75 at every
  budget, and half-integer ranks show ties at zero mass. Training minimizes the reverse KL, which
  is mode-seeking: the network settles on a few explanations and puts no samples on the rest,
  the true source included. (On the tiny graphs of stage A the posterior is concentrated enough
  for this not to matter.) This is a property of the method, reported as such.

### 11.3 Stage C result (GitHub runs 45869047451, 45924550199; 40 outbreaks per network, seed 101)

ANN at 3000 steps x 1000 samples, told the true start and rate. Reciprocal rank, paired
bootstrap 95% intervals.

| Network | MRR ANN told | MRR MF told | MRR MF | ANN told - MF told | ANN told - MF | Median time ANN / MF |
|---|---|---|---|---|---|---|
| Hospital | 0.355 | 0.427 | 0.318 | **-0.072 [-0.135, -0.021]** | +0.037 [-0.069, +0.143] | 44 min / 0.07 s |
| Office | 0.442 | 0.622 | 0.535 | **-0.179 [-0.274, -0.090]** | -0.093 [-0.216, +0.030] | 2.3 h / 0.12 s |

Top-1: Hospital ANN 0.28, MF told 0.30, MF 0.20; Office 0.33, 0.50, 0.40.

Decision (rule of section 11): ANN told does not beat MF told; MF told is ahead on both networks
(intervals below 0). Even MF without the start and rate is level with ANN given them. Paper
statement: "On our sparse timed reports, the autoregressive-network method of Biazzo et al.,
run with its authors' code and given the true start time and rate, ranks the source worse than
mean field given the same information (Hospital -0.07, Office -0.18 MRR, both significant) and
is level with mean field that is not given them, at 2x10^4 to 7x10^4 times the cost. Its
training (reverse KL) puts zero mass on the source in a fifth to a third of outbreaks; on its
own setting (full final snapshot) it is reported to beat belief propagation."
Notes: one Office job hit the 6 h limit; its outbreaks 20-23 were rerun alone (same outbreaks,
same seeds). ANN runs are not bit-reproducible on CPU (2 of the 8 pilot outbreaks changed rank
on rerun, both among zero-mass ties).

## 12. Theory as the centre: Step 2 pilot, rules fixed before running (2026-11-28)

Decision with the user: the theory becomes the centre of the paper. The chain is
(1) MF likelihood = exact likelihood of a product (independent-observer) model;
(2) a computable bound on MF's error, per network and per outbreak (localization/mf_bound.py);
(3) posterior/ranking guarantee: E[TV(exact posterior, MF posterior) | A] <= 2 TV(J_A, J~_A)
    <= 3 eps / P(A), and loss in top-1 accuracy or MRR <= 2 x that TV.
Known parts and their sources: Lemma 1 (MF >= exact for SI, Harris/FKG; Cator & Van Mieghem 2014
for SIS; their SIR claim is disputed, Rodriguez et al. 2018, so we state SI only); message passing
exact on trees / on temporal networks without time-respecting non-backtracking cycles
(Wilkinson & Sharkey 2014; Koher et al. 2019); NIMFA error rates on large static networks
(Horvath & Keliger 2022; Keliger & Rath 2024). New: a finite, per-instance, computable bound on
temporal networks, and its use for a guarantee on source localization.

Pilot (experiments/verify_mf_bound.py, experiments/pilot_mf_bound.py; GitHub Actions):
- Tiny graphs, exact enumeration, 2 x 300 instances: every inequality of the chain checked.
- Real networks: Hospital, Primary school, Office, High school, Email-Eu, CollegeMsg; first 20
  outbreaks of the BP comparison (seed 101); true start and rate given (isolates model error).

Rules:
- **Validity (any failure: stop, find the error, nothing else proceeds):** V1 zero failures of
  L1/B1/B2/P1 on the tiny graphs; V2 on real networks, zero violations of the marginal bound and of
  Lemma 1 beyond 4 Monte Carlo standard errors, and mean TV(MF, exact) <= mean posterior bound
  + mean particle-filter noise, per network.
- **Usefulness (decides whether the bound carries the paper):** U1 median (bound / true max
  marginal error) <= 3 on at least 4 of 6 networks; U2 median posterior bound < 0.25 (ranking-loss
  bound < 0.5) on at least 4 of 6; U3 the bound orders the 6 networks as the true error does
  (Spearman >= 0.8). Pass = U1, U2 and U3.
- The rule stated to the user said "for the better of mean field and message passing": the
  bound exists so far for mean field only. Message passing's true error is measured here; if MF
  fails U1-U3 and message passing's error is much smaller, the next step is the message-passing
  bound (non-backtracking cycles), not a weaker claim.
- If it fails: the bound is kept as a correct but loose result, and the user is told before the
  paper is built around it.

### 12.1 Ranking-theorem pilot, rule fixed before running (2026-11-28)

Partial Step 2 result (6 outbreaks; the full rerun is running): the MF bound is valid (0 failures
in 600 exact tiny instances; 0 violations on real data) but vacuous on real networks (bound = 1;
true MF marginal error 0.01-0.62, message passing 0.006-0.43), while MF ranks the source exactly
as the exact posterior in every outbreak. Hypothesis: MF's likelihood error is largely common to
all candidate sources, so it cancels in the posterior. Theorem 1(b) turns that into a bound:
TV(exact posterior, MF posterior) <= tanh(Delta / 4), Delta = spread of the log-likelihood errors
across candidates; trimmed form (localization/ranking_bound.py) for candidates outside the main
posterior mass. A theorem bounding Delta would be the new result; this pilot decides whether to
attempt it.

Measured (experiments/pilot_ranking.py): tiny graphs, exact enumeration (2 x 400 instances); real
networks from the Step 2 rerun (exact = particle filter, its noise from a second run).
- **Validity:** trimmed bound >= true TV in every tiny instance (exact). Any failure: stop.
- **Promise (attempt the proof only if all hold):** on at least 4 of 6 real networks,
  (P1) median trimmed bound <= 0.25, and (P2) median Delta_S / max|eps|_S <= 0.3 (the error is
  mostly common to the main candidates), and (P3) the trimmed bound for MF is no more than twice
  the trimmed bound between the two particle-filter runs plus 0.05 (it is not just noise).
- If not: no ranking theorem is claimed; the paper keeps Lemma 1, Theorem 1 (tight), the
  computable bound as a minor correct result, DMP exactness on forests, and the measured mechanism.

### 12.2 Results of Step 2 (full) and of the ranking pilot (GitHub runs 46159667666, 46160292706)

Step 2, 20 outbreaks x 6 networks, true start and rate given:

| Network | MF max marginal error (median) | MP | bound / true error | posterior bound | TV(MF, exact post.) | TV(MP, exact) | PF noise | MRR MF / exact (told) |
|---|---|---|---|---|---|---|---|---|
| CollegeMsg | 0.401 | 0.125 | 2.5 | 4.9 | 0.392 | 0.407 | 0.118 | 0.552 / 0.761 |
| Email-Eu | 0.202 | 0.115 | 4.0 | 9.3 | 0.249 | 0.243 | 0.088 | 0.703 / 0.717 |
| High school | 0.505 | 0.342 | 2.0 | 3.7 | 0.301 | 0.262 | 0.082 | 0.513 / 0.556 |
| Hospital | 0.134 | 0.105 | 7.4 | 3.5 | 0.129 | 0.123 | 0.017 | 0.588 / 0.661 |
| Office | 0.447 | 0.293 | 2.2 | 4.5 | 0.146 | 0.099 | 0.035 | 0.734 / 0.770 |
| Primary school | 0.213 | 0.153 | 4.8 | 3.1 | 0.469 | 0.453 | 0.133 | 0.270 / 0.528 |

- Validity: the marginal bound held everywhere except 1 cell (Email-Eu); "Lemma 1 violations" were
  flagged in 14-226 cells per network. Both use a noise test with se from P_hat, which is 0 when all
  (or no) runs are infected, so they may be Monte Carlo artefacts; Lemma 1 holds exactly on 1,200
  enumerated tiny instances. **Under check** (experiments/check_lemma1_mc.py, exact binomial test,
  retest with 200,000 runs, Bonferroni). Nothing about Lemma 1 is claimed until it reports.
- Usefulness U1-U3: **fail** (U2: posterior bound > 1 on every network). The bound is kept only as
  a correct (pending the check above) but loose result.

Ranking pilot (rule 12.1): validity passed (800 exact tiny instances, trimmed bound >= TV always,
median bound / TV = 1.09). Real networks: median trimmed bound 0.10 (Hospital), 0.21 (Office),
0.42-0.78 elsewhere (P1: 2 of 6, needs 4); Delta_S / max|eps|_S = 0.68-1.12 (P2: 0 of 6).
**Fail: MF's likelihood error is not common to the candidates.** No ranking theorem is claimed.

**New evidence that changes a verdict:** told the true start and rate, MF ranks the source clearly
worse than the exact likelihood on CollegeMsg (0.552 vs 0.761) and Primary school (0.270 vs
0.528), and somewhat worse on Hospital (0.588 vs 0.661); 20 outbreaks each, candidates restricted to
people with a contact at the true start. The earlier pilot (40 outbreaks, told; all candidates)
gave Hospital 0.473 vs 0.447, Office 0.558 vs 0.580, Primary school 0.391 vs 0.432, High school
0.485 vs 0.590. So "MF is near-optimal" holds on Hospital, Office and Email-Eu, not on Primary
school, High school or CollegeMsg. The headline "near-optimal" is withdrawn as a general claim.
Consequence: there is accuracy to gain above MF on some networks, from better per-grid-point
posteriors (term 2 of Theorem 1(a)); MF's weights (term 1) remain the reliable part (X1/X2).

## 13. Two-stage localizer pilot, rule fixed before running (2026-11-28)

Method (localization/two_stage.py): mean field gives the weights over (start, rate) and the
per-grid-point posteriors; for the grid points holding 90% of the weight (at most 8) and the k
people with the highest mean-field score, the per-grid-point posterior within the top k is replaced
by the exact likelihood (particle filter, 1000 particles); the weights are never taken from the
particle filter. Motivation: Theorem 1(a); X1/X2 (MF weights reliable); 12.2 (MF per-grid
posteriors trail the exact likelihood on Primary school, CollegeMsg, High school).

Pilot: start and rate unknown; first 40 outbreaks of the BP comparison (seed 101) on all 6 real
networks; k = 10 is the method (k = 5, 20 reported as sensitivity, same particle-filter runs).
Paired bootstrap 95% intervals on reciprocal rank against MF (same run) and against BP at damping
0.8 (main table, same outbreaks).

Rule:
- **Gain (G):** on the networks where told MF trails the exact likelihood (Primary school,
  CollegeMsg, High school), two-stage minus MF has its interval above 0 on at least 2 of 3, and the
  mean over the 3 is at least +0.05.
- **No harm (H):** on Hospital, Office, Email-Eu, each two-stage minus MF interval has lower end
  >= -0.05.
- **Cost (C):** median seconds per outbreak below BP's median (main table) on at least 4 of 6.
- Pass = G and H and C: the two-stage localizer becomes the paper's method, with MF as its first
  stage. Otherwise MF stays the method and the two-stage result is reported as a measured
  negative (or as an optional refinement if only C fails).

### 12.3 Lemma 1 on real networks: confirmed (GitHub run 46163845297)

Exact binomial test of every (node, time) cell, true source, 20 outbreaks x 6 networks (828,240
cells): 17 cells with p < 1e-3, all retested with 200,000 fresh runs, none significant (smallest
retest p = 0.18; Bonferroni threshold 0.01 / cells). **Zero violations of Lemma 1.** The 14-226
"violations" in 12.2 were an artefact of the noise test there (standard error from P_hat, 0 when
all or no runs are infected). The marginal bound's single flagged cell (Email-Eu) used the same
test and is treated the same way: no claim of a violation.

### 13.1 Two-stage pilot result (GitHub run 46164090554; 40 outbreaks x 6 networks, start and rate unknown)

Mean-field ranks in this run equal the main table's on every outbreak (sanity check).

| Network | MRR MF | Two-stage k=5 / 10 / 20 | k=10 - MF (95%) | BP (0.8) | Median s: two-stage / BP / MF |
|---|---|---|---|---|---|
| Primary school | 0.406 | 0.376 / 0.378 / 0.379 | -0.028 [-0.098, +0.044] | 0.208 | 3.5 / 446 / 0.18 |
| CollegeMsg | 0.399 | 0.374 / 0.409 / 0.408 | +0.010 [-0.059, +0.079] | 0.396 | 180 / 93 / 6.5 |
| High school | 0.463 | 0.505 / 0.516 / 0.510 | **+0.053 [+0.004, +0.109]** | 0.421 | 9.8 / 129 / 0.20 |
| Hospital | 0.318 | 0.347 / 0.371 / 0.371 | **+0.054 [+0.016, +0.101]** | 0.312 | 5.6 / 53 / 0.07 |
| Office | 0.535 | 0.544 / 0.542 / 0.539 | +0.006 [-0.043, +0.060] | 0.504 | 9.0 / 58 / 0.12 |
| Email-Eu | 0.506 | 0.514 / 0.520 / 0.523 | +0.015 [-0.035, +0.068] | 0.419 | 30 / 194 / 0.95 |

Rule of section 13:
- G (gain on Primary school, CollegeMsg, High school): interval above 0 on 1 of 3 (needs 2); mean
  +0.012 (needs +0.05). **Fail.** On Primary school, where told MF trailed the exact likelihood
  most, the two-stage localizer is not better end to end.
- H (no harm elsewhere): lower ends +0.016, -0.043, -0.035, all >= -0.05. Pass.
- C (cost below BP on 4 of 6): 5 of 6 (not CollegeMsg). Pass.
- **Decision: G fails, so mean field stays the method.** The two-stage result is reported as a
  measured negative: exact re-ranking of mean field's shortlist gains on High school and Hospital
  (+0.05, significant) but not on the networks chosen in advance as having the most room, so no
  general claim is made. It is not promoted to "optional refinement" (the rule allowed that only
  if cost alone failed).

## 14. Information-limit pilot, rule fixed before running (2026-11-28)

Question: when the start and rate are unknown (the paper's setting), how far is mean field from the
exact posterior under the same model and grid, and how much accuracy does not knowing the start
and rate cost even the exact posterior? Earlier evidence (pilot_exact_is, 40 outbreaks, 200
particles) suggests the second is larger than the first.

Run (experiments/pilot_bayes_limit.py): first 40 outbreaks of the BP comparison (seed 101) on all
6 networks; exact = particle filter on every feasible candidate x every grid point (8 starts x 5
rates), 2 independent halves of 500 particles (average = 1000-particle estimate; halves give its
noise); exact told = particle filter at the true start and rate; MF untold and told.

Scope stated in advance: "exact" means the exact posterior under the model and grid mean field
uses (uniform prior over grid points and feasible people). It is the best ranking that model can
give; it is not a guaranteed ceiling for outbreaks generated with a different start-time prior.

Rule (paired bootstrap 95% intervals on reciprocal rank):
- **A (MF reaches the model's limit):** MF - Exact has lower end >= -0.03 on at least 4 of 6
  networks.
- **B (information loss dominates):** (Exact told - Exact) - (Exact - MF) has its interval above 0 on
  at least 4 of 6 networks.
- Noise check: |MRR(half 1) - MRR(half 2)| reported per network; if it exceeds 0.03 on a network,
  that network's A and B are reported but not counted.
- Pass = A and B: the paper's second pillar becomes "mean field reaches the exact posterior under
  unknown start and rate; what remains is information the reports do not contain", and the
  decomposition is developed as theory. If A fails: no near-optimality claim of any kind. If only B
  fails: A is reported, with no information-loss claim.

### 14.1 Information-limit pilot result (GitHub run 46167619857)

40 outbreaks per network (CollegeMsg 34: 4 jobs hit the 6 h limit). Exact = particle filter,
1000 particles, every feasible candidate x 40 grid points. MRR; paired bootstrap 95%.

| Network | MF | Exact | Exact told | MF - Exact | (told - exact) - (exact - MF) | Halves differ | Exact s / outbreak |
|---|---|---|---|---|---|---|---|
| Hospital | 0.318 | 0.366 | 0.457 | -0.048 [-0.102, +0.003] | +0.043 [-0.063, +0.154] | 0.000 | 62 |
| Primary school | 0.406 | 0.377 | 0.486 | +0.030 [-0.055, +0.119] | **+0.139 [+0.007, +0.271]** | 0.012 | 785 |
| Office | 0.535 | 0.537 | 0.671 | -0.002 [-0.056, +0.053] | **+0.131 [+0.018, +0.244]** | 0.014 | 198 |
| High school | 0.463 | 0.523 | 0.632 | **-0.060 [-0.124, -0.001]** | +0.049 [-0.068, +0.165] | 0.023 | 306 |
| Email-Eu | 0.506 | 0.616 | 0.663 | **-0.110 [-0.195, -0.029]** | -0.064 [-0.217, +0.087] | 0.013 | 2128 |
| CollegeMsg | 0.370 | 0.446 | 0.514 | -0.075 [-0.190, +0.032] | -0.007 [-0.207, +0.182] | 0.018 | 7651 |

- A (MF - Exact lower end >= -0.03 on 4 of 6): 0 of 6. **Fail.** No near-optimality claim of any kind.
- B (information loss dominates, interval above 0 on 4 of 6): 2 of 6. **Fail.** No information-loss claim.
- Noise check passed everywhere (halves differ by <= 0.023).
- **Correction to what was said before the pilot:** the earlier 200-particle reference understated
  the exact posterior; with 1000 particles the exact posterior beats MF significantly on High school
  and Email-Eu and by 0.05-0.08 on Hospital and CollegeMsg (intervals across 0). The statement
  "MF is within 0.07 of the exact posterior or level, once start and rate are unknown" is withdrawn.
- New fact: the exact posterior beats BP (damping 0.8, same outbreaks: 0.312, 0.208, 0.504, 0.421,
  0.419, 0.396) on every network, by +0.03 to +0.20, at 1-80x BP's time.

## 15. Two-axis framework pilot, rule fixed before running (2026-11-29)

Idea: every localizer gives weights over (start, rate) guesses and, within each guess, a posterior
over people. Theorem 1(a) bounds the distance to the exact posterior by axis 1 (weights) + axis 2
(people within a guess). Hypothesis: where a method's error sits on these two axes explains all the
findings (BP's non-convergence = axis 1; MF's loss to the exact posterior = axis 2; two-stage fixes
axis 2 only within the top 10; Biazzo's mode-seeking = extreme axis 2) and predicts accuracy.
Literature check: no prior decomposition of localization error across methods found (Altarelli et
al. 2014 and Lokhov et al. 2014 discuss Bethe evidence and the product approximation separately;
the small-coupling dynamic cavity of 2023 is a related Bayesian mean-field method, to be cited).

Pilot (experiments/pilot_two_axis.py, localization/axes.py): start and rate unknown; first 40
outbreaks of the BP comparison (CollegeMsg: 20, cost); exact = particle filter (2 x 500 particles)
on every feasible person x 40 guesses. Localizers: MF, MP, BP (damping 0.8), and five built by
mixing their two parts (hybrid, swap, MF weights + exact people, exact weights + MF people,
two-stage). Biazzo et al. is not included (no per-guess table; cost); it stays a qualitative example.

Rule (cells = localizer x network, 8 x 6 = 48):
- **V (validity):** TV(P, P~) <= axis 1 + axis 2 in every outbreak and localizer. Any failure: stop.
- **P2 (prediction across cells):** Spearman correlation between mean (axis 1 + axis 2) and measured
  MRR loss (MRR exact - MRR localizer) >= 0.8.
- **P3 (ordering within networks):** Kendall tau between the predicted and measured order of the 8
  localizers >= 0.6 on at least 5 of 6 networks ("ranks the methods correctly" made precise).
- Pass = V, P2, P3: the two-axis framework becomes the paper's unifying contribution. The
  attributions (BP axis 1 > MF axis 1; MF axis 2 > MF axis 1) are reported, and claimed only where
  they hold on at least 5 of 6 networks. If P2 or P3 fails, the framework is not claimed.
- Noise: the particle filter's own axis values (half 1 vs half 2) are reported per network.

### 15.1 Two-axis pilot result (run 46224786707; 40 outbreaks per network, CollegeMsg 18 of 20)

Final update: CollegeMsg finished with 18 outbreaks (one job hit the 6 h limit). Over all 6
networks: V 0 violations; P2 Spearman 0.56 over 48 cells; P3 2 of 6 (CollegeMsg tau -0.07). The
verdict is unchanged. The figures below were first computed on 5 networks.
Summary: `python experiments/summarize_two_axis.py outputs/pilot_two_axis`.

- **V: passes.** 0 violations in 1,600 (outbreak, localizer) pairs; Theorem 1(a) holds as proved.
- **P2: fails so far.** Spearman 0.61 over 40 cells (needs >= 0.8).
- **P3: fails, already decided.** Kendall tau: Email-Eu 0.79, High school 0.64, Hospital 0.50,
  Primary school 0.36, Office 0.07, so 2 of 5 networks reach 0.6. At most 3 of 6 can, and the rule
  needs 5.
- **Verdict: the two-axis framework is not claimed as the paper's unifying contribution.** The bound
  is valid but does not predict accuracy well enough. The main reason: TV to the exact posterior
  and MRR measure different things. Mixed localizers can have a large TV and still rank the source
  well. For example, on Hospital, Hybrid has TV 0.52 and MRR 0.364, while MF has TV 0.15 and MRR
  0.318.
- **Attributions (descriptive, 5 of 5 networks so far):** BP's axis 1 > MF's axis 1 (BP 0.30-0.89 vs
  MF 0.14-0.32), and MF's axis 2 > MF's axis 1 on every network. MP sits on top of MF on both axes.
  Particle-filter noise: axis 1 0.01-0.07, axis 2 0.03-0.14 (Email-Eu has the most noise).
- **Side finding:** replacing MF's people with the exact ones (MF weights + exact people; two-stage)
  gives no MRR gain on Primary school or Office, and +0.06 (High school) or +0.025 (Email-Eu). The
  remaining loss to the exact posterior is spread over both axes, which is consistent with section 13.1.

## 16. Physics-informed correction to mean field, rule fixed before running (2026-12-11)

Idea: keep mean field as the physics and learn only its error. For each feasible candidate s,
score(s) = MF log-posterior(s) + f(x_s), where x_s are features computed from MF's own table over the
40 (start, rate) guesses plus the candidate's position relative to the infected observers, and f is
a small network whose last layer starts at zero (training starts exactly at MF). f is trained with
log-loss on outbreaks simulated from the model only; the rate of each training outbreak is drawn
uniformly from MF's grid, so the rate is never given. Theory to be written only if the pilot passes:
(A) the optimum of log-loss on the simulations is the exact posterior (proper scoring rule);
(B) excess log-loss = expected KL to the exact posterior, which bounds TV (Pinsker) and so MRR loss
(Theorem 1(c)); (C) the model contains MF (f = 0).

Not claimed: guaranteed source sets (dropped in X3, Dawkins et al. comparable); they may appear only
as Dawkins sets with this score as the test statistic, in a later stage.

Pilot (experiments/pilot_residual.py, localization/residual.py), networks Hospital, Primary school,
Office, High school, Email-Eu, CollegeMsg:
- 1,000 training outbreaks per network (rate uniform on the grid; 20% held out for early stopping)
  and 1,000 test outbreaks at the network's rate (10% observers, as the benchmark). BP (damping 0.8)
  on the first 200 test outbreaks (cost).
- Competitors on the same test outbreaks: MF, MP, BP, SME, distance center, and GCNSI, Temporal GCN,
  Arrival GNN retrained on the SAME 1,000 training outbreaks (15 epochs, as X5).
- Also the two-axis pilot outbreaks (seed 101; 40 per network, CollegeMsg 18), whose exact-posterior
  ranks are in outputs/pilot_two_axis.
Comparisons use the paired difference in reciprocal rank with a 95% t-interval (as X5).

Rule:
- **R1 (gain where there is room):** better than MF (interval above 0) on CollegeMsg, Email-Eu, High
  school and Hospital; not significantly worse (interval not entirely below 0) on Office and
  Primary school.
- **R2 (competitors):** against each of MP, BP, SME, distance center, GCNSI, Temporal GCN and Arrival
  GNN: significantly better on at least 5 of 6 networks and never significantly worse.
- **R3 (gap to exact):** on the two-axis outbreaks, (MRR corrected - MRR MF) / (MRR exact - MRR MF),
  averaged over the 4 networks with a gap, >= 0.5.
- **R4 (cost):** median test time per outbreak (MF table + features + network) <= 10x median MF time,
  on every network.
- **R5 (nesting check):** held-out log-loss of the corrected score <= MF's on every network.
- Pass = R1-R5: the correction becomes the method. A failure is reported; the method may change and
  is then re-tested under this same rule on fresh outbreaks (new seeds); the rule does not change.

### 16.1 Result (run 48832577177): passes as written, verdict withheld pending 16.2

All six networks complete. R1 passes (vs MF: Hospital +0.060, Office +0.050, High school +0.041,
Email-Eu +0.059, CollegeMsg +0.044, all significant; Primary school +0.001, n.s.). R2 passes (better
than MP 5/6, BP 5/6, SME 6/6, distance center 6/6, GCNSI 6/6, Temporal GCN 5/6, Arrival GNN 6/6; never
worse). R3 = 0.91. R4 = 1.02x MF time. R5 passes (held-out log-loss lower on all 6).

**Referee check, so no claim yet:** on the two-axis outbreaks the corrected score beats the exact
posterior on Hospital (MRR 0.421 vs 0.366) and Office (0.592 vs 0.537). Under the same prior an exact
posterior cannot be beaten on average, so the correction must be using information the exact
posterior does not have. The obvious candidate is the simulator's source prior: the source is
always a person with a contact in the start window (the "contact-start prior", dropped earlier as
a benchmark artifact). The correction can learn that from activity features, and the exact
posterior (uniform prior) does not have it. R3 is unreliable for the same reason: it is above 1 on
Hospital (2.15) and Office (27.8), and 0.30 / 0.33 / 0.85 on High school, Email-Eu and CollegeMsg.

## 16.2 Artifact check, rule fixed before running (2026-12-12)

(a) The same pilot with any_start=True for training AND test outbreaks: the source is anyone
present at the start window, so the contact-start prior carries no information.
(b) In the original setting, add MF with the contact-start prior (contact_start_scores) as a
competitor on the same 1,000 test outbreaks.
Rule: the correction is the method only if R1 and R2 of section 16 pass in (a) (R3 does not
apply: no exact reference there; R4 and R5 must pass). (b) is reported: if the correction does not
beat MF + contact-start prior in the original setting, the original-setting gains are attributed to
the prior and not claimed.

### 16.3 Artifact check result (run 48939624452): the correction FAILS the rule

(b) Original setting: MF with the contact-start prior beats the correction significantly on 5 of 6
networks (Hospital -0.042, Primary school -0.030, Office -0.028, High school -0.042, CollegeMsg
-0.060; Email-Eu -0.009 n.s.). So the gains in 16.1 are mostly the simulator's source prior, as
suspected. **16.1's gains are not claimed.**

(a) Any-start setting (no prior to learn), 1,000 test outbreaks:
- vs MF: Hospital +0.032, Office +0.032, Email-Eu +0.061, CollegeMsg +0.031 (all significant);
  Primary school -0.003 and High school -0.004 (n.s.). **R1 fails** (High school needed a gain).
- vs MP: better on 3 of 6 (Hospital, Office, Email-Eu), never worse (High school -0.016
  [-0.033, +0.001], CollegeMsg +0.015 [-0.001, +0.031]). **R2 fails** (needed 5 of 6).
- Better than BP, SME, distance center, GCNSI, Temporal GCN and Arrival GNN on 6 of 6, never worse.
- R4 1.01x MF time; R5 passes (held-out log-loss lower on all 6).
- **Verdict: by the rule, the correction is not the method.** What holds: without the artifact it
  is never significantly worse than anything, and it is significantly better than MF on 4 of 6
  networks and better than every non-MF competitor on 6 of 6. Per section 16, the method may be
  changed and re-tested under this same rule on fresh seeds.

## 17. Route A: fast exact posterior by a steered particle filter, rule fixed before running (2026-12-12)

Idea: the exact posterior is the best possible answer; only its cost (localization/exact_is.py, hours
per outbreak on CollegeMsg) stops it being the method. The current filter forces the observers but
lets everyone else spread as in the model, so most particles drift away from the reports and die.
The steered filter (localization/steered_is.py) changes only the proposal: each person who could
be infected in a window is infected with a tilted probability q' = q L / (q L + 1 - q), where L
says how much that infection raises the chance of reaching the observers still to be infected in
time, and lowers the chance of reaching those reported healthy. L comes from a backward pass over
the contacts (computed once per outbreak and rate). Each choice is corrected in the weight by q/q'
or (1-q)/(1-q'), so the estimate of the likelihood stays unbiased whatever L is (importance sampling;
controlled/twisted SMC: Guarniero, Johansen & Lee 2017; Heng et al. 2020). Only speed is at stake.

Pilot (experiments/pilot_steered.py):
- **U (correctness, exact):** 300 tiny temporal graphs where every transmission coin is enumerated.
  For one drawn report vector per graph, the steered estimator with 1 particle (no resampling, the
  hardest case) is run 4,000 times; z = (mean - exact likelihood) / standard error. Pass: |z| <= 3.9
  on every instance (Bonferroni over 300 at 1%). The current filter is checked the same way. Any
  failure: stop, it is a bug.
- **S (speed-up):** 6 networks x 20 outbreaks (the two-axis outbreaks, seed 101 order). Cells per
  outbreak: the true source and MF's top 4 other candidates, each at the grid point nearest the truth
  and 2 other grid points drawn at random (up to 15 cells). Per cell, 10 independent runs of the
  current filter (1,000 particles) and of the steered filter (50 particles). Efficiency =
  1 / (variance of log-likelihood x seconds per run); seconds include the steered filter's backward
  pass, shared over all feasible candidates x 8 start times at that rate. A method with -inf in some
  runs and finite values in others has infinite variance; cells where both methods give -inf in all
  runs are dropped (likelihood 0). Speed-up = efficiency steered / efficiency current.
  Pass: median speed-up >= 50 on at least 5 of 6 networks.
- Pass = U and S: the steered filter is the method, and the end-to-end run (full posterior on many
  outbreaks vs every competitor) is fixed in a new section before it runs. If S fails, the measured
  speed-up is reported (route C), and the rule does not change.

### 17.1 Route A result (run 48979634779): FAILS

The summary step crashed (an int64 that json could not write), so the numbers below were computed
from the run artifacts with the same definitions.
- **S fails.** The steered filter is less efficient than the current one on every network. Median
  speed-up: Email-Eu 0.81, Office 0.33, High school 0.17, Primary school 0.13, Hospital 0.05,
  CollegeMsg 0.04 (needed >= 50). Per particle the steered filter is noisier: variance of the
  log-likelihood at 50 particles is 20-160x that of the current filter at 1,000, against the 20x
  expected from the particle count alone. The mean-field look-ahead over-rewards infections, which
  makes the weights uneven.
- **U, current filter: passes.** 0 real failures in 300 tiny instances (largest |z| 2.12). This
  validates the exact reference used in sections 14-16. The script also flagged 88 cases, but in
  each the estimate is deterministic and differs from the exact value only by floating-point
  rounding (around 1e-16). A tolerance of 1e-9 removes them.
- **U, steered filter: 8 real failures in 300** (for example 0.12504 against 0.125). The cause: when
  the tilt is extreme, the tilted probability rounds to exactly 1 in floating point, so the "not
  infected" branch is never sampled. A cap would fix it, but S already decides the verdict.
- **Verdict:** route A is not the method. The current particle filter is kept as the exact
  reference. It is fast enough per likelihood (0.04 s on Hospital, 0.8 s on CollegeMsg at 1,000
  particles) to be used at decision points.

## 18. Sequential localization with a stopping rule, rule fixed before running (2026-12-12)

Idea (literature check 2026-12-12: no stopping-rule localizer for network sources with timed
observers found; closest: QuickStop, SIGMETRICS 2019, detects misinformation but does not locate a
source; Spinelli et al. WWW 2017, online placement, no stopping). Reports arrive over time. After
each check the localizer has a posterior over people (start and rate summed out) and stops the
first time its top-K people hold at least 1 - alpha of the posterior; they are then tested or
isolated. Under the model, if the posterior is the exact one, P(source not in the set at stopping)
<= alpha (the posterior mass outside the set is the conditional error, at any stopping time).
Mean field is reported overconfident in a new comparative study (Brack, Sterchi, Hilfiker,
Bernstein, arXiv:2611.23175); if so, a mean-field stopping rule breaks alpha, and only a calibrated
(exact) posterior keeps it.

Pilot (experiments/pilot_sequential.py), K = 5, alpha = 0.1:
- Outbreaks with no prior to exploit: source anyone present at the start window (any_start), rate
  drawn uniformly from the grid (0.1-0.9), 10% observers, each network's benchmark horizon.
  Networks: Hospital, Primary school, Office, High school (100 outbreaks each), Email-Eu (40, cost).
  CollegeMsg left out (exact posterior too costly per check).
- Checks every 2 windows from the window after the first report to the horizon; at each check the
  reports known by then are used (observers infected later look healthy).
- Posteriors: exact (particle filter, 300 particles, every feasible person x 8 start times x 5 rates,
  uniform prior) and MF (same grid). If a rule never stops, it acts at the last check.
- Fixed-time baseline: act at the same offset after the first report in every outbreak, using the
  exact posterior's top 5; the earliest offset whose error over the outbreaks is <= 0.10 (chosen on
  the test outbreaks themselves, which favours the baseline).

Rule:
- **C (calibration):** the exact stopping rule's error (source not in the 5 at stopping) has a 95%
  Clopper-Pearson interval whose lower end is <= 0.10, on all 5 networks.
- **E (earlier action):** the exact stopping rule's mean stopping offset is significantly earlier
  (one-sample t, 5%) than the fixed-time baseline's offset, on at least 4 of 5 networks.
- Reported, not part of the pass: MF's error at its own stopping time; "MF is overconfident" is
  claimed only where the lower end of its 95% interval is above 0.10.
- Pass = C and E: sequential localization becomes the method; theory (stopping-time bound in terms
  of the network) and the end-to-end comparison are fixed in a new section before they run.

### 18.1 Result (run 48982004341): FAILS as written

- **C fails on 4 of 5 networks.** Error of the exact stopping rule (95% interval): Hospital 0.22
  [0.14, 0.31], Primary school 0.32 [0.23, 0.42], Office 0.27 [0.19, 0.37], High school 0.20
  [0.13, 0.29]; passes only on Email-Eu, 0.12 [0.04, 0.27].
- **Why:** most outbreaks never reach 90% in the top 5 before the horizon (forced to act at the
  last check: 79%, 69%, 56%, 51%, 53%). Their error is the error at the horizon, not the stopping
  rule's. The data are not informative enough for a top-5 set at alpha = 0.1 within the horizon.
- **E is uninformative.** It passes on 5/5 (p < 1e-15), but no fixed offset reached error <= 0.10
  on any network, so the baseline fell back to the last check; the comparison is not the one the
  rule intended. It is not counted as a success.
- **Verdict:** sequential localization is not the method. Not rescued by changing K, alpha or the
  horizon after seeing results.

Diagnostic, reported, not part of any pass (computed from the run files):
- When the exact rule does stop, its error is within alpha: 11 of 164 stops (6.7%; per network
  1/21, 5/31, 3/44, 2/49, 0/19). This is the guarantee working as theory says.
- MF stops wrongly twice as often: 27 of 190 stops (14.2%; Primary school 12/42 = 29%, Office 6/47,
  High school 6/59, Hospital 2/19, Email-Eu 1/23).
- At the horizon, MF's top-5 mass exceeds its hit rate on 4/5 networks (Office 0.81 vs 0.69,
  Primary school 0.70 vs 0.66, High school 0.83 vs 0.76, Email-Eu 0.83 vs 0.82); the exact
  posterior's mass is at or below its hit rate on 4/5 (Office 0.77 vs 0.73 the exception).
- Use: direct evidence that MF is overconfident and the exact posterior is calibrated, for the
  comparison paper (route C). Per check, exact costs 13 s (Hospital) to 713 s (Email-Eu); MF 0.04-1.1 s.

## 19. Route C: comparison paper against the exact posterior, plan and rules fixed before running (2026-12-12, rewritten the same day before any run)

Working title: "How far are source localizers from the Bayes posterior? Sparse timed observers on
temporal contact networks." Type: comparison/benchmark paper. Targets: Physical Review E, Journal
of Complex Networks, Applied Network Science (not IEEE Transactions). Nearest prior work: Brack,
Sterchi, Hilfiker, Bernstein, arXiv:2611.23175 (full SIR snapshot at a known time, known duration,
methods ranked against each other). Here: sparse observers with infection times, start and rate
unknown, every method measured against a validated exact posterior, and a bridge experiment in
their observation model.

Principle: a comparison paper claims findings, not wins. Each finding is written into the paper
only if its test below holds; otherwise the measured result is reported without the claim. No
setting, method or network is dropped after results are seen. Within each finding, p-values over
methods x networks are Holm-corrected at 5% (intervals reported are then the matching
Bonferroni-adjusted intervals).

### 19.1 Fixed design
- **Networks (8).** Hospital, Primary school, Office, High school (SocioPatterns, Netzschleuder),
  Email-Eu, CollegeMsg (SNAP), plus two added open networks: HT2009 conference (Netzschleuder
  sp_hypertext, 113 people, 15-minute windows) and Copenhagen Networks Study Bluetooth
  (Netzschleuder copenhagen/bt, 692 people, 1-hour windows, a contact = a scan with RSSI >= -80 dBm,
  rows without a partner dropped). For the two added networks the horizon is set by a rule, before
  any localizer runs: the smallest horizon in {4, 6, 8, ..., 48} windows at which the median share
  of people infected at rate 0.5 (any-start) lies in [0.3, 0.5]; if none, the one closest to 0.4.
  Lookback = 2 x horizon, as for the others.
- **Outbreaks.** SI; source anyone present at the start window (any-start); start window uniform;
  **rate drawn continuously, uniform on [0.1, 0.9]** (so it is almost never a grid value); 10%
  observers; at least 3 infected observers. Seeds fixed in the scripts. Outbreak count per network
  set by the power rule (19.3).
- **Reference.** Exact posterior by the particle filter (validated: section 17.1, 0 failures in 300
  tiny instances). Default grid: 8 start times x 5 rates (0.1-0.9), uniform prior, 300 particles.
  Its grid and Monte Carlo error are tested in stage 0 (19.3), with fixed consequences.
- **Methods (13).** MF, MP (DMP), BP (sib), SME, simulation posterior, distance center, Jordan
  center, LPSI, GCNSI, Temporal GCN, Arrival GNN, annfore (Biazzo et al. 2022; told start and rate,
  compared against exact told, because its grid sum is too costly; it takes 1,500-13,000 s per
  outbreak on the 75-person Hospital network, so it runs only on the three smallest networks,
  Hospital, Office and HT2009, at the setting validated earlier (section 19.8), and the Backtracking Network
  (Ru et al., AAAI 2023), ported from public code (the Brack et al. Zenodo release) with its
  architecture unchanged and observer times as input features. If it cannot be ported without
  architecture changes, the paper says so and reports only what could be run.
- **Learned methods.** 1,000 training outbreaks per network from the same outbreak distribution as
  the test set; the tuning protocol (19.2) picks their settings.
- **Metrics.** MRR, top-1 and top-5 hit, log-loss (proper scoring rule; methods without
  probabilities get a softmax of their score with temperature fitted on the validation outbreaks),
  90% credible-set size and coverage, reliability of top-5 mass vs hit rate, seconds per outbreak.
- **Statistics.** Paired differences in reciprocal rank over outbreaks with t-intervals; coverage
  by Clopper-Pearson.

### 19.2 Equal tuning protocol
Every method with settings gets the same budget: at most 6 configurations, fixed below, chosen by
MRR on 100 validation outbreaks per network (seeds separate from test; BP on 50 for cost); ties go
to the first listed. Methods with nothing to tune use the fixed grid above.
- BP damping {0.5, 0.7, 0.8, 0.9}.
- SME width {0.15, 0.25, 0.5} x simulations {100, 300}.
- Simulation posterior candidates {50, 100} x simulations {100, 300}.
- LPSI alpha {0.3, 0.5, 0.7, 0.9}.
- GCNSI, Temporal GCN, Arrival GNN, Backtracking Network: learning rate {1e-3, 5e-3} x epochs {15, 30}.
- annfore: not tuned (cost); the setting validated earlier (outputs/ann_comparison) is used.
- MF, MP, exact, distance center, Jordan center: no settings beyond the fixed grid.

### 19.3 Stage 0 (runs first; its results fix stage 1 by rules written now)
On 20 outbreaks per network (seed 701):
- **Monte Carlo rule.** Two independent exact runs (A, B). Pass: |MRR(A) - MRR(B)| <= 0.01 and the
  same top-1 person in >= 19 of 20 outbreaks, on every network. On a network that fails, stage 1
  uses 1,000 particles there, and the check is repeated; if it still fails, that network is
  reported without a ceiling.
- **Grid rule.** Exact on the default grid vs exact on a fine grid (every start window x rates
  0.1, 0.2, ..., 0.9). Pass: |MRR(default) - MRR(fine)| <= 0.02 on every network. On a network that
  fails, stage 1 uses the fine grid there for exact and for MF, MP, BP. Mean total-variation
  distance between the two posteriors is reported.
- **Power rule.** sd = the larger of (stage-0 sd of 1/rank(exact) - 1/rank(MF)) and the earlier pilot's
  sd on that network (outputs/pilot_two_axis: 0.17-0.31). Test outbreaks per network
  n = max(200, ceil((1.96 sd / 0.03)^2)), capped at 500 for cost. Where the cap binds, the
  near-optimal band in F1 becomes the half-width actually achieved, stated per network.
- Tuning (19.2) also runs in stage 0.

### 19.4 Findings and their tests (stage 1 unless stated)
- **F1 Gap to the ceiling.** For every method and network: MRR, top-5 and log-loss gap to exact,
  with intervals. "X is near-optimal on N" only if the MRR-gap interval lies inside [-0.03, 0.03]
  (or the band set by the power rule).
- **F2 Calibration.** "X is overconfident on N" only if its 90% set coverage interval lies below
  0.90, or its mean top-5 mass exceeds its top-5 hit rate with the paired interval excluding 0.
  "The exact posterior is calibrated" only if its 90% coverage interval contains 0.90 on at least
  7 of 8 networks.
- **F3 Prior artifact in learned methods (stage 2).** Each learned method is also trained under
  contact-start (the simulator default: the source has a contact at the start) and tested under
  contact-start (matched) and any-start (shifted). Drop = MRR(matched) - MRR(shifted). Exact's
  drop is computed the same way (uniform prior). "X exploits the simulator's source prior" only if
  X's drop exceeds exact's, interval excluding 0, on at least 5 of 8 networks.
- **F4 Where the error comes from.** Exact told the true start and rate vs exact with them unknown
  vs MF. "Unknown timing costs more than approximation" only if the timing gap exceeds the
  approximation gap, interval excluding 0, on at least 5 of 8.
- **F5 Bridge to Brack et al. (stage 2).** Their observation model on the same networks: full
  snapshot of states at a known time, known start. Same methods where they apply, exact as
  reference. Reported: the method ranking in each observation model. "The ranking changes between
  observation models" only if some pair of methods has paired MRR intervals of opposite sign in the
  two models on at least 4 of 8 networks; otherwise "the ranking carries over".
- **F6 Robustness (stage 3).** On the six smaller networks: observer fraction 5% and 20%; SIR with
  recovery (mean 5 windows), with the exact filter extended to SIR only if it passes the same tiny
  unbiasedness check (else SIR is reported without a ceiling); report delays of 0-2 windows that
  the models ignore; heterogeneous transmission (each person's rate x a lognormal factor,
  sigma 0.5) that the models ignore. Each as a gap-to-ceiling table; claims as in F1/F2.
- **F7 Sequential use (stage 3).** From section 18.1, on the stage-1 outbreaks: "exact stopping is
  reliable" only if its error-when-stopped interval upper end <= 0.15; "MF stops wrongly more
  often" only if the paired difference interval excludes 0.

### 19.5 Scope, real data, theory, reproducibility
- **Scope.** The exact reference is affordable up to about 2,000 people. One larger open network
  (SNAP wiki-talk-temporal, restricted to its largest 20,000 people by activity) runs only MF, MP,
  distance center, SME and the GNNs, labelled clearly as having no ceiling.
- **Real-data proxy.** The real-cascade experiment (experiments/real_cascades.py) is reported as a
  proxy with its limits stated: no open outbreak has a known source, timed observers and a known
  network.
- **Theory section.** Only standard, checkable statements, each proved in an appendix: (1) the exact
  posterior minimizes expected log-loss and maximizes expected top-k hit among all localizers using
  the same data and prior; (2) the KL-Pinsker bound from Theorem 1(c) linking posterior error to
  MRR loss; (3) stopping when the posterior top-k mass reaches 1 - alpha gives error <= alpha at
  stopping. Each is checked against the code, and each number against files, before it is shown.
- **Reproducibility.** Code and data-download scripts released with a Zenodo DOI; one command
  rebuilds every table and figure from the summary files.

### 19.6 Order and budget (GitHub Actions, CPU)
Stage 0 (Monte Carlo, grid, power, tuning, horizons of the added networks) -> stage 1 (F1, F2, F4)
-> stage 2 (F3, F5) -> stage 3 (F6, F7, scope network). Estimated 800-1,000 CPU-hours in total.
Writing starts only after stage 3; every number in the paper comes from a summary file.

### 19.7 Stage 0 result (run 49003315519)
76 of 89 jobs finished; 13 hit the 6-hour limit (all CollegeMsg and Copenhagen reference jobs,
BP tuning on Primary school, CollegeMsg and Copenhagen). Their partial files were kept: CollegeMsg
11 of 20 reference outbreaks, Copenhagen 6 of 20; BP tuning on 30, 38 and 6 of the 50 outbreaks.
Horizons set by rule for the added networks: HT2009 16 windows, Copenhagen 40.

| Network | MC rule (MRR A-B, top-1 agree) | Grid rule (MRR default-fine, TV) | n by power rule | Stage 1 setting |
|---|---|---|---|---|
| Hospital | pass (-0.003, 19/20) | FAIL (+0.051, 0.13) | 200 | 300 particles, fine grid |
| Primary school | pass (-0.004, 19/20) | FAIL (+0.043, 0.14) | 345 | 300, fine |
| Office | pass (0.000, 20/20) | pass (+0.006, 0.07) | 226 | 300, default |
| High school | FAIL (-0.026, 18/20) | FAIL (-0.111, 0.14) | 200 | 1000, fine |
| Email-Eu | FAIL (+0.030, 18/20) | FAIL (-0.039, 0.12) | 328 | 1000, fine |
| CollegeMsg (11) | FAIL (-0.081, 8/11) | FAIL (-0.086, 0.12) | 453 | 1000, fine |
| HT2009 | pass (0.000, 19/20) | pass (0.000, 0.09) | 300 | 300, default |
| Copenhagen (6) | FAIL (-0.001, 4/6) | FAIL (-0.235, 0.34) | 242 | 1000, fine |

Reading: the 8 x 5 grid is not a safe approximation of the Bayes posterior when the true rate is
continuous; on 6 of 8 networks the fine grid changes MRR by 0.04-0.24. This is itself a finding
for the paper (it applies equally to MF: MF default vs fine differs by up to 0.29 on Copenhagen).
The Monte Carlo rule must be re-checked at 1,000 particles on the four networks that failed.

Tuning picks (validation MRR) are in outputs/routec/stage0_summary.json.

**Budget problem, found by stage 0 and not by results.** At 1,000 particles on the fine grid, one
exact posterior costs about 26,000 s on CollegeMsg (more than one 6-hour job), about 9,700 s on
Copenhagen and 3,100 s on Email-Eu. Stage 1 would need about 3,300 CPU-hours for CollegeMsg
alone and about 4,300 in total, against the 800-1,000 planned. A decision on CollegeMsg is
recorded below before stage 1 runs.

### 19.8 Stage 1 settings, fixed before stage 1 runs (2026-12-13)
Decided from stage-0 cost, not from any method's results.
- **CollegeMsg moves to the no-ceiling group** (user decision, 2026-12-13): every method except
  exact runs on 200 test outbreaks; it is reported with the scope network (19.5), clearly
  labelled as having no exact reference. Seven networks keep the ceiling.
- **Monte Carlo re-check at 1,000 particles** (rule 19.3) is built into stage 1: on High school,
  Email-Eu and Copenhagen, the first 20 test outbreaks get a second independent exact run, and the
  19.3 rule is applied to it. A network that fails is reported without a ceiling.
- **BP stays on the default 8 x 5 grid everywhere**: on the fine grid it would cost about 18 times
  more (about 18 hours per outbreak on Copenhagen). MF and MP run on both grids; their main results
  use the grid the 19.3 rule chose for each network, and the default-vs-fine difference is reported
  for MF, MP and exact (a finding, 19.7).
- **annfore**: the setting validated against exact enumeration on tiny graphs (outputs/ann_comparison,
  validate_1000x1000: 1,000 beta steps x 1,000 samples; the 3,000-step runs take about 12,000 s per
  outbreak on Office), told the true start and rate, on the first 50 test outbreaks of Hospital,
  Office and HT2009; compared with exact told on the same outbreaks.
- **Backtracking Network**: ported separately (stage 1b); not in this run.
- **Log-loss**: every method's probabilities are mixed with the uniform distribution,
  p' = 0.999 p + 0.001 / n, so a zero on the true source does not give an infinite loss; the same
  for all methods. Distance center, Jordan center and LPSI give scores only: softmax of score / T
  with T fitted by log-loss on the 100 validation outbreaks. GNNs: softmax of their logits. BP:
  its combined score is a log posterior up to a constant (softmax, T = 1).
- **Seeds**: test outbreaks 704 (stage 0 used 701, validation 702, training 703).
- **Exact runs** are split into one task per (outbreak, rate) to fit the 6-hour job limit.
- **Budget**: about 1,700 CPU-hours (exact about 1,100, of which Copenhagen about 700; BP about
  450; the rest about 150), above the 800-1,000 planned; this is wall time on free runners.

### 19.9 Stage-1 run 1 and the top-up run (written before any stage-1 metric was computed)

Run 49076619837 (13 December 2026) stopped for two reasons. No ranking, coverage or gap was computed from it before this section was written.

1. **A bug in message passing.** `message_passing_loglik` could not take the fine grid (`n_start_times=None`), so every methods job crashed on its first test outbreak. It now uses the same `_start_times` helper as mean field. Nothing else in the method changed.
2. **The exact posterior cost far more than the stage-0 estimate.** The measured cost per (outbreak, rate) task was about 9 s for Hospital, 200 s for High school, 1,000 s for Email-Eu and 16,000 s for Copenhagen. The Copenhagen tasks use 1,000 particles and the fine grid, so its ceiling would take about 12,000 CPU-hours. Stage 0 timed 300 particles on fewer start windows, which is why the estimate was low.

Decisions, fixed before any results were seen:

- **Copenhagen joins CollegeMsg in the no-ceiling group.** It has 200 test outbreaks and no exact posterior. Its tests are the method-versus-method comparisons and the scope findings of section 19.5.
- **Six networks keep the ceiling:** Hospital, Primary school, Office, HT2009, High school and Email-Eu. Every rule of section 19.4 that needs the exact posterior is applied to these six. Its threshold keeps the same share of networks, rounded up:
  - F2's "7 of 8" becomes 6 of 6.
  - F3's and F4's "5 of 8" becomes 4 of 6.
  - F5's "4 of 8" becomes 3 of 6.

  Comparisons that need no ceiling, such as method against method, keep all 8 networks and their original thresholds.
- **The top-up run resumes from run 1.** It downloads run 1's results and runs only the (outbreak, rate, run) tasks, outbreaks and models that are missing. Seeds are per task, so a task gives the same result in either run. Lines cut off at a time limit are ignored and run again. The summary takes the union of the runs. If a task somehow appears twice, the summary keeps the copy from the earlier run.
- **Equal tuning is unchanged.** Every method keeps its stage-0 configuration.

### 19.10 Stage-1 statistics, fixed before the summary is first run

`python -m experiments.routec summary` computes every stage-1 number. The procedures below were written before it first ran on any stage-1 data.

- **Per-outbreak metrics**, for each method:
  - reciprocal rank, with ties sharing the average rank;
  - top-1 and top-5 hit;
  - mixed log-loss, using p' = 0.999 p + 0.001/n;
  - size of the smallest set holding 90% of the probability, and whether it contains the source;
  - top-5 mass;
  - seconds.

  Ranks use each method's own score:
  - exact: its log posterior;
  - BP: its combined score;
  - centers and LPSI: their raw scores;
  - every other method: its probabilities.
- **Exact posterior.** For each rate the run stores the log of the likelihood summed over start times. These are combined with a uniform prior over (start, rate) and normalised over the candidates. Exact told uses only the true start and rate. An outbreak has an exact posterior only if every rate task of run A finished.
- **Monte Carlo re-check (19.8)** is applied on the first 20 outbreaks that have both runs A and B. It passes if |MRR(A) − MRR(B)| ≤ 0.01 and the top-1 person is the same in at least 19 of 20 outbreaks. A network that fails is reported without a ceiling.
- **Temperatures** for distance center, Jordan center and LPSI are chosen from 101 values spaced logarithmically from 0.01 to 1000. The chosen value minimises the mean mixed log-loss on the 100 validation outbreaks.
- **Paired differences** are taken over the outbreaks both methods share, with a 95% t-interval and a two-sided t-test p-value.
- **F1, near-optimal.** This is tested with two one-sided t-tests (TOST) for the MRR gap lying inside the band. "Near-optimal" holds only if the TOST p-value passes Holm's correction at familywise level 0.025 across all (method, network) pairs. For a single comparison this is the same as the 95% interval lying inside the band. "Differs from exact" uses two-sided p-values with Holm's correction at 0.05 across the same family.
- **F2, overconfidence.** "Coverage below 0.90" uses a one-sided binomial test, P(X ≤ k | 0.9). "Top-5 mass above top-5 hit" uses a one-sided paired t-test. Each is Holm-corrected at 0.05 across all (method, network) pairs. Coverage is reported with Clopper-Pearson 95% intervals. "Exact is calibrated" holds if its 90% coverage interval contains 0.90 on at least 6 of the 6 ceiling networks (19.9).
- **F4.** The paired difference per outbreak is (RR exact told − RR exact) − (RR exact − RR MF), with MF on the network's main grid. The claim holds if this difference is positive and passes Holm's correction at 0.05 across the ceiling networks, on at least 4 of 6.
- **No-ceiling networks** (CollegeMsg, Copenhagen) report each method's paired MRR difference against MF.
- **Grid effect.** For MF and MP, the main grid's RR minus the other grid's RR, paired.
- **Outputs:** `outputs/routec/stage1_summary.json` and per-outbreak `outputs/routec/stage1_metrics.csv.gz`.

### 19.11 Stage 1b (fairness fixes) and stage 2 (F3, F5): settings and rules, fixed before they run (2026-12-15)

These fix five gaps a referee would find in stage 1. All runs are in `.github/workflows/routec_stage2.yml`. Unless stated, the statistics are those of section 19.10. None of these results had been seen when this section was written.

**Gap 1: BP was on a coarser grid.** BP now also runs on the fine grid (all start windows × rates 0.1 to 0.9):
- Hospital: the first 200 test outbreaks.
- Primary school: the first 100 test outbreaks, because the fine grid costs about 2.7 CPU-hours per outbreak there.

These are the two ceiling networks where section 19.3 chose the fine grid and the cost is affordable. On those outbreaks, BP on the fine grid replaces BP on the default grid in F1. On High school and Email-Eu, BP stays on the default grid, and the paper also reports MF and MP on the default grid so that the comparison is like for like there. The paper states this as a limitation.

**Gap 2: GNNs had one training seed.** Each learned model is trained with seeds 0 to 4 at its tuned configuration, on the same training outbreaks. Seed 0 is the stage-1 run.
- The main result for a learned method is the mean over the 5 seeds of each per-outbreak metric, which is the expected performance of one trained model. Paired tests use this mean.
- The spread is reported as the standard deviation across seeds of the network-level MRR.

**Gap 3: the Backtracking Network was missing.** BN (Ru et al., AAAI 2023) is in `localization/learned.py`, built from the two open re-implementations: Sterchi et al. (arXiv 2512.20657, eq. 15–16) and Brack et al. (arXiv 2611.23175, section IV-G).
- Every static edge carries an activity vector, and the edge state starts as that vector.
- Each of L layers updates edges, e ← ReLU(W1 [e ‖ h_sender]), then nodes, h ← ReLU(W2 h) + the sum of incoming e.
- A linear readout gives one score per node, followed by a softmax over nodes and a cross-entropy loss.
- L = 5, hidden size 128, no dropout, as in Brack et al. The original paper could not be read, because its publisher page blocks automated access.

Adapted to our observation model:
- Node inputs are the same six features the other models get, since our observers are sparse and timed rather than a full snapshot.
- The activity vector has 8 time bins over the lookback, as in the Temporal GCN.
- BN uses the same training loop as the other GNNs (AdamW, one outbreak per step) and the same tuning grid: learning rate {1e-3, 5e-3} × epochs {15, 30}, with the 15-epoch setting evaluated inside the 30-epoch run. Tuning is on the 100 validation outbreaks, and the setting is picked by the stage-0 rule. Then 5 seeds, as for gap 2.

**Gap 4: our own baseline implementations.** `docs/baseline_fidelity.md` lists, for each method:
- the source paper;
- what our implementation matches;
- every deviation and the reason for it;
- whether the original code was used (sib for BP, the annfore package).

**Gap 5: model match** is addressed in stage 3 (F6) and is not part of this run.

**F3, prior artifact.** Each learned method (the 3 GNNs and BN, 5 seeds each) is also trained on 1,000 contact-start outbreaks: seed 703, where the source has a contact at the start. It is then tested on two sets:
- matched: a contact-start test set, seed 707, with 200 outbreaks on Hospital, Primary school, Office and HT2009, and 100 on High school and Email-Eu, for cost;
- shifted: the stage-1 any-start test set.

Exact, with its uniform prior over everyone present, runs on the matched set with the network's stage-1 grid and particle count.

The test statistic is D = drop(X) − drop(exact), where drop = MRR(matched) − MRR(shifted). Written out, D = [mean over matched of (RR_X − RR_exact)] − [mean over shifted of (RR_X − RR_exact)]. Each bracket is paired. The two brackets come from independent sets, so the standard error is sqrt(se_matched² + se_shifted²), with Welch degrees of freedom.

"X exploits the simulator's source prior" holds if D > 0 with Holm correction at 0.05 across (learned method × ceiling network), on at least 4 of the 6 ceiling networks (19.9).

**F5, bridge to Brack et al.'s observation model.** Each network gets 200 test outbreaks (seed 708) and 1,000 training outbreaks (seed 709).
- Same SI model, any-start, rate drawn from U[0.1, 0.9].
- Everyone's state (infected or not) is seen at t_observe, not when they were infected.
- The start time is known; the rate is not.

Methods:
- MF, MP and BP in status-only form at the known start, over rates 0.1 to 0.9;
- distance center, Jordan center and LPSI;
- the 4 learned methods, retrained on snapshot outbreaks at their stage-0 configuration, 5 seeds each.

The simulation posterior is left out, because it compares simulated and reported times. SME is included. *Correction made before any F5 result was seen:* an earlier draft of this section left SME out too, but SME's published form (Antulov-Fantulin et al., 2015) uses only who is infected, so it is a snapshot method. In F5 its candidates are screened by distance center, because with every report time equal, the stage-1 time-of-arrival screen is flat. SME runs in `routec_stage2b.yml`.

Exact is not used as a reference in F5. The guided filter conditions on reported times, and a snapshot version would need its own unbiasedness check (17.1). So F5 reports rankings only, which is the claim F5 makes.

"The ranking changes between observation models" holds if some pair of methods has 95% paired MRR intervals that both exclude 0 and have opposite signs in stage 1 versus F5, on at least 4 of the 8 networks (19.4). Otherwise "the ranking carries over". Learned methods use the seed-mean metrics.

**Also in this run:** the Email-Eu exact tasks left over from stage 1 (4 jobs).

### 19.12 Summary details for stage 1b and stage 2, fixed before either summary runs

- **F1 entries.** Each learned method's F1 entry is its 5-seed mean (19.11). Its spread across seeds is reported as "seed spread". On Hospital and Primary school, the F1 entry "BP" is BP on the fine grid over its outbreaks. "BP default grid" is reported beside it.
- **F5 entries.** The stage-1 side of F5 uses the same entries as F1: MF and MP on the network's main grid, and BP as above. The snapshot side ranks each method by its own score.
- **Two summary modes.** `summary` writes stage 1 (`stage1_summary.json`, `stage1_metrics.csv.gz`). `summary2` writes F3 and F5 (`stage2_summary.json`).

### 19.13 Exact tasks too slow for one job, fixed before their results are seen

Some Email-Eu stage-1 tasks have hit the 6-hour job limit three times. Each task is one (outbreak, rate) over every candidate source. The candidates are estimated independently of each other, so such a task can be split without changing what it estimates.

- **Splitting.** Still-missing tasks are split into equal chunks of candidates (`exact-chunks` mode). Each chunk uses its own random stream, with seed [base, outbreak, rate + 1, 1000 + chunk].
- **When a split task counts.** It counts only once all its chunks are there. Its candidates and values are then joined, and it is used exactly like an unsplit task.
- **Unbiasedness.** Every chunk is an independent run of the same unbiased filter (17.1), so the joined result is unbiased too.
- **Order.** The split runs come before any summary result is used. The summary reports how many outbreaks per network have a complete exact posterior.
- **Bias rule.** If some outbreaks still cannot finish, they are reported as missing, with their outbreak size compared with the completed ones. The paper then states that leaving them out makes the reference look easier on that network.


### 19.14 Copenhagen fill-in (16 Dec 2026)

The first summary had 192 of 200 Copenhagen test outbreaks for every non-learned method. Outbreaks 88, 93, 94, 97 and 160-163 never ran in any methods job, and no crash was logged. With those filled in, BP showed its own gap: outbreaks 59, 61, 62, 69 and 170-173. Neither gap depended on any result. Both were filled by `.github/workflows/routec_fill.yml` (runs 49762719553 and 49778773004), which reran only the outbreaks missing from the collected results, with unchanged code and settings. One job (outbreak 173) lost its runner and was rerun. Copenhagen now has 200 of 200 for every method. Copenhagen MRR moved by at most 0.009, and F1-F5 are unchanged.

### 19.15 Stage 3: F6, F7 and the scope network, settings and rules fixed before anything runs (16 Dec 2026)

Code: `experiments/routec3.py`; the extended exact filter is `localization/exact_general.py`. Stages 1 and 2 are not changed.

**The exact reference under departures (refines 19.4 F6).** F6 compares every method with the Bayes posterior of the model that actually made the data. The localizers still assume plain SI with exact report times. Each departure has a known law, and the exact filter uses that law:
- SIR: after each window in which an infected person is infectious, they recover with probability 0.2 (mean 5 windows).
- Report delays: an infected observer reports D windows late, with D uniform on {0, 1, 2}. A report that would fall at or after the observation time reads "healthy".
- Uneven rates: each person's transmission probability is p × f, with f lognormal (mean 1, sd of log f = 0.5), capped at 0.99.

The filter draws each person's latent state (recovery, factor f) from the model and weights only the observed events. With no departure it is the stage-1 filter's algorithm.

**Tiny unbiasedness check, run first.** It covers four conditions (none, SIR, uneven rates, report delays), with 100 tiny graphs each (`verify_mf_bound.random_graph`). For each graph:
- one report vector is drawn from the model;
- the filter is run 4,000 times with 1 particle and 2,000 times with 5 particles (to cover resampling);
- the likelihood is estimated by brute force from 200,000 forward simulations;
- z = (filter mean − brute force) / combined standard error.

Pass: |z| ≤ 4.2 in every case (Bonferroni over 800 at 1%). Every F6 job waits for this check. A failure means a bug: nothing runs until it is fixed and the whole check passes again.

**F6 conditions (seed 711, any-start, rate uniform on [0.1, 0.9]):**
- observers 5%;
- observers 20%;
- SIR (10% observers);
- report delays (10%);
- uneven rates (10%).

**F6 setup:**
- Networks: Hospital, Primary school, Office, High school, Email-Eu, HT2009.
- Outbreaks: 100 per network and condition, 50 on Email-Eu (for cost).
- High school has no ceiling, because it failed the stage-1 Monte Carlo re-check. It is reported against MF only.
- The exact filter uses each network's stage-1 grid and particle count.
- Candidates: MF's feasible set, which has the same support as the true model. Under report delays MF would drop true sources, so there the candidates are everyone who can reach every infected observer by its report time.

**F6 Monte Carlo re-check.** A second exact run (B) covers the first 20 outbreaks (10 on Email-Eu) of the three conditions with latent states. It uses the same rule as stage 1: |MRR(A) − MRR(B)| ≤ 0.01 and the same top-1 person in at least 95% of the outbreaks. A cell that fails is reported without a ceiling.

**F6 methods.** All run unchanged and unaware of the departure:
- MF and MP on the stage-1 grid;
- BP (sib) on the default grid with the tuned damping;
- SME and the simulation posterior at their tuned settings;
- distance center, Jordan center and LPSI, with their stage-1 temperatures;
- GCNSI, Temporal GCN, Arrival GNN and Backtracking Network: the stage-1 seed-0 model, retrained identically on the clean training set. One seed only, for cost.
- annfore is not run in F6.

**F6 claims**, the same as F1/F2, with Holm across every (network, condition, method):
- "X is near-optimal on N under C": TOST in [−0.03, 0.03] at 0.025.
- "X differs from exact": two-sided test at 0.05.
- "X is overconfident": coverage or top-5 mass, at 0.05.

**F7 setup:**
- Outbreaks: the first 100 stage-1 test outbreaks (50 on Email-Eu) on the five ceiling networks.
- Checks: every 2 windows from the first report plus 1, and at the observation time (as in section 18).
- At each check, the exact posterior (stage-1 filter, grid and particles) and MF are computed from the reports known so far.
- A rule stops at the first check where its top 5 hold at least 90% of its posterior. Reaching that at the last check counts as a stop, as in 18.1. It is wrong if the source is not in its top 5 there.
- Every check must be complete for an outbreak to count.

**F7 claims, pooled over the five networks** (per-network counts reported):
- "Exact stopping is reliable" only if the Clopper–Pearson upper end of its wrong-stop rate among its stops is at most 0.15.
- "MF stops wrongly more often" only if the paired t-interval of (MF wrong stop − exact wrong stop) over outbreaks lies above 0.

**Scope network.** SNAP wiki-talk-temporal, restricted to its 20,000 most active people, in day windows. A probe job first measures cost: horizon by the stage-0 rule, then seconds per outbreak for drawing, context, MF, MP and SME at 1% and 10% observers. The scope run's settings (observer fraction, outbreak counts, which GNNs) are fixed in 19.16 from the probe's costs only, before any localization result on this network is computed. The probe computes no rank.

**Real-data proxy.** `experiments/real_cascades.py` results are reported as they stand, with the limits from 19.5. Nothing new is run.
