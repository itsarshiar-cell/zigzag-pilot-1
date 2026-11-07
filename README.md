# Zigzag Pilot 1: Static vs. Dynamic Topological Scoring on Synthetic Data

## Research question

Dataset pruning has two parts: a **scoring operator** that grades each training example's importance, and a **selection rule** that uses those scores to choose a subset. This project compares two topology-based scoring operators:

- **Static:** persistent homology (PH) and differentiable persistent homology (DPH) on the embeddings from the final training checkpoint.
- **Dynamic:** zigzag persistence across embeddings from several checkpoints, tracking how relationships between points change over training.

**Question:** does dynamic topology detect important examples that static topology misses?

## What Pilot 1 is (and is not)

Pilot 1 tests the **scoring operators alone**, cheaply, before any real model training. There are no images and no model: NumPy generates "pretend embeddings" directly, so we know exactly which points are special (ground truth by construction).

- **It asks:** if a signal exists only over time, can zigzag detect it when final-checkpoint topology cannot?
- **It does not ask:** whether real training runs contain such points, or whether keeping or removing them improves a pruned dataset. Later pilots with real models answer that.

Detection is necessary but not sufficient. If zigzag cannot find planted signals in clean, controlled data, the expensive real-model experiments are not worth running.

## Synthetic data

- **Shape:** `data` has shape `(T, N, 2)`: T = 6 checkpoints, N points, 2D coordinates. Points are rows and coordinates are columns, the layout expected by scikit-learn, SciPy and GUDHI.
- **Labels:** `labels` has shape `(N,)` and records each point's type, in the same order as `data`. Labels are assigned first; each point's behavior is then generated from its label.
- **Views:** 5 views stand in for 5 training runs with different seeds. Two random generators:
  - `layout_rng` (fixed seed): cluster centers, starting positions, outlier locations, which points are planted. **Identical across views.**
  - noise generator (seeded by view number): jitter and wanderer movement. **Different in each view.**
- **Design rule:** each planted type differs from ordinary points in **exactly one way**.

### Point types

| Type | Scenario | Behavior | Differs from ordinary points in |
|---|---|---|---|
| Ordinary | S1, S2 | In a cluster; fixed start position plus small jitter at each checkpoint | — |
| Wanderer | S1 | Starts in a cluster, makes a large excursion, and returns; on the final checkpoint it is statistically indistinguishable from an ordinary point | Movement over time only |
| Outlier | S1 | Far from every cluster, with the **same** jitter as ordinary points | Position only |
| Bridge | S2 | In the gap between two clusters | Position (between clusters) |

Wanderers carry signal **only over time**; outliers carry signal **only in position**. The wanderers return to their cluster on purpose: wanderers whose steps simply accumulate would also end up far from their cluster, so final-checkpoint methods could detect them by position alone, and the comparison would be confounded.

### Settings (to be fixed before any scoring)

| Setting | Value |
|---|---|
| T (checkpoints) | 6 |
| Embedding dimension d | 2 (kept as a setting; `data` has shape `(T, N, d)`) |
| Number of clusters | TBD |
| Points per cluster | TBD |
| Cluster spread | TBD |
| Jitter size | TBD |
| Number of wanderers / outliers / bridges | TBD |
| Wanderer excursion size | TBD |
| Outlier distance from clusters | TBD |
| Layout seed | TBD |

## Scoring operators

Each operator takes only `data`, **never `labels`**, and returns one score per point, with **higher meaning more special**.

| Operator | Checkpoints used | Type |
|---|---|---|
| Zigzag persistence (fixed scale c, tested at several values) | All | Dynamic, topological |
| PH | Final | Static, topological |
| DPH | Final | Static, topological |
| PH-std: PH at each checkpoint, then each point's standard deviation over time | All | Dynamic, topological |
| Displacement: total distance moved between consecutive checkpoints | All | Dynamic baseline |
| kNN sparsity: mean distance to the k nearest neighbors | Final | Static baseline |

## Metrics

- **AUROC** (scikit-learn): the probability that a randomly chosen planted point scores higher than a randomly chosen ordinary point. 0.5 = chance, 1.0 = perfect, 0.0 = perfectly inverted. Computed separately for each planted type and each view; reported as mean ± sd over the 5 views.
- **Stability:** mean Spearman correlation (SciPy) between score rankings for every pair of views (10 pairs).
- **Scale sensitivity:** zigzag AUROC as a function of c.
- **Runtime:** as a function of N.

## Protocol

1. All settings are fixed before any scoring is run.
2. Predictions, including what outcome would change the plan, are written down and committed to Git **before** each scenario is run.
3. Operators are not added or changed after results are seen.
4. **Sanity checks:** by construction, displacement should detect wanderers but not outliers, and kNN sparsity should detect outliers but not wanderers. If the baselines fail these checks, treat it as a bug in the generator or metric code before interpreting the topology results.

## Outputs

- AUROC table (operators × planted types, mean ± sd) for each scenario
- Stability for each operator
- Plots: zigzag AUROC vs. c; runtime vs. N; the 6 checkpoints of the generated data
- Predictions compared with results

## Limitations

- 2D embeddings; real embeddings have hundreds of dimensions.
- Planted trajectories are stylized. Real training dynamics are messier.
- Detection is not value: unstable examples may be helpful (hard or ambiguous) or harmful (mislabeled). Pilot 1 measures only whether they can be detected.

## Open decisions

- **Additional operators** (decide before running):
  - Neighbor-change baseline: how much each point's k nearest neighbors change between consecutive checkpoints. A non-topological control for "relationships change over time."
  - Random scores: an empirical floor for chance-level AUROC.
- How PH, DPH and zigzag outputs are converted into per-point scores.
- **Wanderer path shape:** wanderers are defined by their property (ordinary on the final checkpoint, unusual movement before it). Whether the path is a smooth excursion or a random walk constrained to return is an implementation choice.
- **Drifters (optional compound type):** points whose steps accumulate, so they differ in both movement and final position. This breaks the one-difference rule on purpose, to test whether dynamic methods add anything when static methods also have signal. If included, it is labeled as a compound type and not used for the main static-vs-dynamic claim.
- **Dimension extension (optional, only after 2D works):** keep the same structure but add noise in extra dimensions (e.g. d = 10, 50) to test whether distance concentration hides the planted signals. Decide before running whether it is part of Pilot 1.

## Workflow and status

1. **S1 generator** in `generators.py`; check the shape and plot all 6 checkpoints. ← *current step*
2. Displacement and kNN sparsity; AUROC and stability.
3. PH, then zigzag (GUDHI).
4. Repeat for S2.

## Setup

Windows, Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```
