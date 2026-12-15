# Baseline fidelity (route C, gap 4 of docs/ieee_trans_review.md section 19.11)

For every compared method this file lists:
- the source;
- what our code matches;
- every deviation, with its reason;
- whether the original authors' code is used.

Facts about our code are read from the files named in each section. Facts about the original methods come from the cited papers, or from the open re-implementations where the paper itself could not be read.

## Common setting (all methods)

- **What every method sees.** Every method sees the same thing: the contact log up to the observation time, a sparse observer set (10%), and each observer's infection time or the fact that it is still healthy. The start time and the rate are unknown. The source can be anyone present at the start.
- **No method is told the start or rate,** except annfore and "exact told", which are labelled as such.
- **Tuning.** Every method is tuned with at most 6 configurations, on the same 100 validation outbreaks (seed 702), by validation MRR. Ties go to the earlier configuration (section 19.2).
- **Training data.** Learned methods use the same 1,000 training outbreaks (seed 703) and the same training loop (`localization/learned.py:train_model`). That loop is AdamW with weight decay 1e-4, one outbreak per step and a cross-entropy loss over nodes. Each learned method is run with 5 training seeds.

## Methods using the original authors' code

| Method | Code | Our wrapper | Deviation |
|---|---|---|---|
| BP (Altarelli et al., 2014) | `sib`, commit 5b762da | `localization/belief_propagation.py` | The start and rate are unknown, so BP runs on a (start, rate) grid. Each cell's score is its Bethe log-likelihood plus the log of each person's seed marginal, and the cells are combined by log-sum-exp. Damping is tuned over {0.5, 0.7, 0.8, 0.9}. The grid is the default 8 × 5 everywhere, plus the fine grid on Hospital and Primary school (19.11). |
| annfore (Biazzo et al., 2022) | `annfore`, commit ee39c69 | `localization/ann_biazzo.py` | It is told the true start and rate, and is compared only with exact told. Setting: 1,000 β steps × 1,000 samples, checked against exact enumeration on tiny graphs (`outputs/ann_comparison`). It is not tuned on our validation set, because one outbreak takes 1,500–13,000 s (19.8). |

## Methods implemented by us from the papers

| Method | Source | What matches | Deviations and reasons |
|---|---|---|---|
| Mean field (MF) | Individual-based mean field on temporal contacts, as in Koher et al. (2019) | Each contact is an independent chance p per window, and infection probabilities are propagated forward. | Summed over a (start, rate) grid with a uniform prior, because the start and rate are unknown. |
| Message passing (MP) | Dynamic message passing (Lokhov et al., 2014), run on the evolving contacts | Messages on directed contacts remove the echo between pairs. | Same grid as MF. |
| Distance center | Hop distance on the aggregated static graph | Standard. | Distances are to infected observers only, since observers are sparse. |
| Jordan center | Zhu and Ying (2016) | Minimises the largest hop distance. | Same as the distance center. |
| LPSI | Wang et al. (AAAI 2017) | Label propagation of +1 (infected) and −1 (healthy), with normalised adjacency and α tuned over {0.3, 0.5, 0.7, 0.9}. | Labels exist only on observers; the original uses everyone's state. For a single source we rank by score instead of taking local maxima, which the original uses for multiple sources. |
| SME | Antulov-Fantulin et al. (PRL 2015) | Soft margin on the Jaccard similarity of infected sets, exp(−(1−J)²/a²). Width a ∈ {0.15, 0.25, 0.5} and simulations ∈ {100, 300} are tuned. | Jaccard on observers only. The top 50 candidates are screened by a time-of-arrival fit (Pinto et al., 2012) in stage 1, and by distance center in F5. Start and rate are drawn uniformly in the simulations. |
| GCNSI | Dong et al. (CIKM 2019) | A GCN over the static graph whose inputs include LPSI smoothings. 3 layers, hidden size 64, dropout 0.1. | Six inputs: observer, infected, healthy, how early, and LPSI at α = 0.5 and 0.9. The original stacks several LPSI variants of a full snapshot. Same training loop as all learned methods. |
| Backtracking Network | Ru et al. (AAAI 2023), as specified by Sterchi et al. (arXiv 2512.20657, eq. 15–16) and Brack et al. (arXiv 2611.23175, section IV-G) | Edge activity vectors; alternating edge and node updates with ReLU; linear readout with a softmax over nodes; cross-entropy loss. 5 layers, hidden size 128, no dropout, as in Brack et al. | The six node inputs above rather than one-hot snapshot states, because our observers are sparse and timed. Activity in 8 time bins. AdamW (weight decay 1e-4) with one outbreak per step, rather than Adam with weight decay 5e-4 and batch 128 (Brack et al.), so that every learned method shares one loop. The original paper could not be read: its publisher page blocks automated access, so the two open specifications are used. |

## Our own baselines (not published methods; labelled as such in the paper)

| Method | What it is |
|---|---|
| Temporal GCN | One GCN layer per time bin (8 bins), chained by a GRU. A generic temporal GNN. |
| Arrival GNN | A residual GCN with time-respecting arrival features. It was proposed in an earlier version of this project and is reported as our baseline, not as a contribution. |
| Simulation posterior | Simulations per screened candidate, with a Boltzmann kernel on the absolute difference in report times; the temperature is set by marginal likelihood. |
| Exact posterior (reference) | A guided particle filter. Its unbiasedness is checked in section 17.1, and stage 1 repeats it with a second independent run (19.8). |

## Not yet done (stated as a limitation unless done before submission)

- **No check against the original papers' reported numbers.** None of our own implementations has been checked by reproducing a setting and a number from its original paper. For GCNSI, LPSI, SME and the centers, the open benchmark of Sterchi et al. (github.com/martinSter/gnn-source-detection) has static-network settings that could serve as a check.
