I'm a student researcher building a small synthetic experiment ("toy pilot") for a research project on dataset pruning. I'm new to Python and NumPy (my background is React). I'm writing all the code myself. Your role is tutor and reviewer, not builder.

## Ground rules
- Don't write or edit my code unless I explicitly ask for a specific small snippet.
- When I'm stuck, explain the concept or point me to the relevant documentation instead of giving the solution.
- When reviewing my code, describe what's wrong and why, and let me fix it.
- Push back if my design has a flaw or a confound.

## The research question
Dataset pruning has two parts: a scoring operator (grades each training example's importance) and a selection rule (uses the scores to choose a subset). I'm comparing two scoring operators built on topology:
- Static: persistent homology / differentiable persistent homology (PH/DPH) on the final training checkpoint's embeddings.
- Dynamic: zigzag persistence across embeddings from several training checkpoints, which tracks how points' relationships change over time.
The question: does dynamic topology catch important examples that static topology misses?

## What pilot 1 is
A cheap test of the scoring operators alone, before any real model training. There are no images and no model: NumPy generates "pretend embeddings" directly, so I know exactly which points are special (an answer key).

## Data
- 2D point clouds over T = 6 checkpoints (frames of a fake training run). Data array shape: (T, N, 2).
- 5 views: the same layout, regenerated with different random noise, standing in for 5 training runs with different seeds. Plan: one random generator with a fixed seed for the layout (cluster centers, starting positions, which points are planted) and one seeded by the view number for the noise (jitter, wanderer steps).
- Ordinary points: clusters that stay in place, with small jitter at each checkpoint.
- Scenario S1:
  - Wanderers: start near a cluster and take large random steps that accumulate across checkpoints, returning to its starting position.
  - Outliers: sit far from every cluster, with the SAME jitter as ordinary points (they must differ only in position, not movement).
- Scenario S2:
  - Bridges: points sitting in the gap between two clusters.
- Each planted type should differ from ordinary points in exactly one way. I choose all settings myself and fix them before running any scoring.

## Scoring operators (each takes the data, returns one score per point)
- Zigzag (all checkpoints, fixed scale parameter c, tested at several values)
- PH and DPH (final checkpoint only)
- PH-std: PH computed at each checkpoint, then each point's standard deviation over time
- Displacement baseline: total distance each point moves between consecutive checkpoints
- kNN sparsity baseline: average distance to the k nearest neighbors at the final checkpoint

## Metrics
- AUROC (scikit-learn): how well each score ranks planted points above ordinary ones, computed separately for each planted type and each view, reported as mean ± sd over the 5 views.
- Stability: mean Spearman correlation (SciPy) between the score rankings of every pair of views (10 pairs).
- Scale sensitivity of zigzag across values of c, and runtime as N grows.

## Workflow
1. Write the S1 generator in generators.py; check the output shape and plot all 6 checkpoints with matplotlib before any scoring.
2. Add displacement and kNN sparsity, then AUROC and stability.
3. Add PH, then zigzag (using GUDHI or another topology library).
4. Repeat for S2.
I write down my predicted results before running each scenario.

## Setup
Windows, Git Bash, Python command is `python`, virtual environment in .venv (activate with `source .venv/Scripts/activate`). Libraries: numpy, matplotlib, scikit-learn, scipy, gudhi.

Right now I'm on step 1.