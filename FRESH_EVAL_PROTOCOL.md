# Fresh-Scenario Evaluation Protocol (fixed before running `fresh_eval.py`)

**Study:** Evaluating Reinforcement Learning for Product Backlog Prioritisation (ICETE2027, submission 7881)
**Author:** Bhimarjun Subedi (MIT250661)
**Purpose:** Respond to Reviewer 2, comments 7, 12 and 23, using the existing retrained models only. No training, tuning or code changes to the environment.
**Status:** This file and `fresh_eval.py` are committed to Git **before** `fresh_eval.py` is run. The commit timestamp is the evidence that the protocol came first.

## 1. What is evaluated
- **Learned policy:** the eight policies retrained in the corrected environment with w3 = 1.0 (`models_fixed/ppo_seed10..17.zip`, from commit 808d50c), with capacity-aware decoding (rank items by the policy's probability of Now, fill Now up to capacity, others with probability > 0.3 to Next). This is the configuration reported as 13.64 in the paper.
- **Prespecified heuristic baseline:** reward gain per story point (immediate gain of an item divided by its story points, same capacity fill). It was devised post hoc in the earlier analysis; it is fixed here as a baseline *before* seeing any fresh-scenario result.
- **Other baselines:** RICE-based and WSJF-based scoring rules (unchanged), and a random ranking with the same capacity fill (random generator seed 1000 + training seed).
- **Secondary, descriptive only:** deterministic per-item decoding of the same policies, and the per-sprint (myopic) knapsack comparator.

## 2. Scenarios and settings
- **Fresh scenarios:** seeds 3000 to 3099 (100 scenarios), not used in any earlier notebook in this repository.
- Corrected environment (`FixedBacklogEnv`), 30 items, 12 cycles, shock probability 0.20, starting capacity 20, test reward w1 = 1.0, w2 = 0.5, w3 = 1.0, w4 = 0.3. All settings unchanged from the follow-up protocol.
- **Sanity check, run first:** on the original scenarios 200 to 214 the script must reproduce the reported means (capacity-aware 13.64, RICE 18.26, WSJF 16.59, gain per story point 20.07, to two decimals). If any differs, the script stops and nothing on the fresh set is run.

## 3. Hypotheses and analysis (fixed in advance)
- **Unit of analysis:** the mean reward of each training seed over the scenario set (8 values).
- **H1 (primary):** the capacity-aware PPO policies differ from the gain-per-story-point baseline. Exact two-sided Wilcoxon signed-rank test of the 8 seed means against the baseline mean. The same test is run against RICE-based and WSJF-based means. Holm adjustment across these three tests, alpha 0.05.
- **H2:** the trained ranking beats random ranking with the same capacity fill. Paired exact two-sided Wilcoxon over the 8 seeds.
- **Uncertainty (two-way bootstrap):** 10,000 resamples (generator seed 42) drawing training seeds and scenarios independently with replacement. Statistic: mean PPO reward minus mean baseline reward over the resampled scenarios (for random ranking, the paired difference). Percentile 95% intervals. Computed on both the fresh set and the original 15 scenarios.

## 4. Reporting rules
- Every seed and every scenario is reported in `fresh_eval_results.json`.
- Results are reported whatever their direction.
- The script is run once. Any analysis not listed here is labelled exploratory.
- Earlier results are not changed.
