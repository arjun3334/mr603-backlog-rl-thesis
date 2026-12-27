"""Fresh-scenario evaluation for ICETE2027 submission 7881 (see FRESH_EVAL_PROTOCOL.md).

Run from the repository folder, after committing FRESH_EVAL_PROTOCOL.md and this file:
    python fresh_eval.py
Uses the environment code from Revision_Experiments_v2.ipynb (Cell 1) unchanged.
No training. Writes fresh_eval_results.json.
"""
import os, sys, json, time
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import torch
from scipy import stats
torch.set_num_threads(1)

SMOKE = "--smoke" in sys.argv          # quick code test on throwaway seeds; never used for results
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

# ---- 1. Environment, baselines and settings: executed unchanged from the revision notebook (Cell 1)
nb = json.load(open("Revision_Experiments_v2.ipynb", encoding="utf-8"))
code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
cell1 = "".join(code_cells[1]["source"])
assert "class BacklogPrioritisationEnv" in cell1 and "def wsjf_score" in cell1
exec(cell1, globals())          # also recomputes RICE/WSJF on scenarios 200 to 214

from stable_baselines3 import PPO


class FixedBacklogEnv(BacklogPrioritisationEnv):
    """Copied unchanged from the revision notebook (Part B): reset() restores starting capacity."""
    def __init__(self, n_items=30, capacity_points=20, seed=None):
        super().__init__(n_items=n_items, capacity_points=capacity_points, seed=seed)
        self.initial_capacity = capacity_points
    def reset(self, *, seed=None, options=None):
        self.capacity_points = self.initial_capacity
        return super().reset(seed=seed, options=options)


# ---- 2. Helpers copied unchanged from the revision notebook (Cell 2)
def get_now_probabilities(model, obs):
    obs_tensor = torch.as_tensor(obs).float().unsqueeze(0)
    with torch.no_grad():
        dist = model.policy.get_distribution(obs_tensor)
        return np.array([d.probs[0, 2].item() for d in dist.distribution])

def fill_by_score(env, scores, next_threshold=None):
    n = len(env.items)
    action = np.zeros(MAX_ITEMS, dtype=int)
    used = 0
    for idx in np.argsort(-np.asarray(scores[:n]), kind="stable"):
        item = env.items[idx]
        if used + item.effort_raw <= env.capacity_points:
            action[idx] = 2; used += item.effort_raw
        elif next_threshold is not None and scores[idx] > next_threshold:
            action[idx] = 1
    return action

def item_gain(item):
    g = W1_VALUE * item.business_value
    if item.dependency_count > 0: g -= W2_DEPENDENCY
    if item.urgency > URGENCY_THRESHOLD: g += W4_URGENCY * item.urgency
    return g

def oracle_action(env):
    items = env.items; cap = int(env.capacity_points)
    gains = [item_gain(it) for it in items]
    best = np.zeros(cap + 1); keep = np.zeros((len(items), cap + 1), dtype=bool)
    for i, it in enumerate(items):
        w = it.effort_raw
        if gains[i] <= 0: continue
        for c in range(cap, w - 1, -1):
            if best[c - w] + gains[i] > best[c]:
                best[c] = best[c - w] + gains[i]; keep[i, c] = True
    action = np.zeros(MAX_ITEMS, dtype=int); c = cap
    for i in range(len(items) - 1, -1, -1):
        if keep[i, c]:
            action[i] = 2; c -= items[i].effort_raw
    return action

def run_total(decide, seed):
    env = FixedBacklogEnv(n_items=30, capacity_points=CAPACITY, seed=seed)
    obs, info = env.reset(seed=seed)
    total = 0.0
    for cycle in range(N_CYCLES):
        obs, reward, term, trunc, info = env.step(decide(env, obs))
        total += reward
        if term or trunc: break
    return total

def static_rule(score_fn):
    def decide(env, obs):
        tiers, _ = assign_tiers(env.items, score_fn, env.capacity_points)
        return policy_action_from_tiers(env, tiers)
    return decide

def ppo_capacity_aware(model):
    return lambda env, obs: fill_by_score(env, get_now_probabilities(model, obs), next_threshold=0.3)
def ppo_deterministic(model):
    return lambda env, obs: model.predict(obs, deterministic=True)[0]
gain_per_sp = lambda env, obs: fill_by_score(env, [item_gain(it) / it.effort_raw for it in env.items])
knapsack = lambda env, obs: oracle_action(env)

def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i])); adj[i] = running
    return adj.tolist()

def wilcoxon_p(diffs):
    diffs = np.asarray(diffs, float)
    return float(stats.wilcoxon(diffs, method="exact").pvalue) if np.any(diffs != 0) else 1.0


# ---- 3. Evaluate one scenario set
SEEDS = [10, 11, 12, 13, 14, 15, 16, 17]
W3_CAPACITY = 1.0; SHOCK_PROBABILITY = 0.20
models = {s: PPO.load(f"models_fixed/ppo_seed{s}", device="cpu") for s in SEEDS}

def evaluate(scen, with_secondary):
    t0 = time.time()
    out = {"scenarios": list(scen)}
    out["rice"] = [run_total(static_rule(rice_score), sc) for sc in scen]
    out["wsjf"] = [run_total(static_rule(wsjf_score), sc) for sc in scen]
    out["gain_per_sp"] = [run_total(gain_per_sp, sc) for sc in scen]
    out["ppo_capacity_aware"] = [[run_total(ppo_capacity_aware(models[s]), sc) for sc in scen] for s in SEEDS]
    rr = []
    for s in SEEDS:
        rng = np.random.default_rng(1000 + s)
        rr.append([run_total(lambda env, obs: fill_by_score(env, rng.random(len(env.items))), sc) for sc in scen])
    out["random_ranking"] = rr
    if with_secondary:
        out["knapsack"] = [run_total(knapsack, sc) for sc in scen]
        out["ppo_deterministic"] = [[run_total(ppo_deterministic(models[s]), sc) for sc in scen] for s in SEEDS]
    print(f"  evaluated {len(scen)} scenarios in {(time.time() - t0) / 60:.1f} min")
    return out

def two_way_bootstrap(M, b=None, R=None, n_boot=10000, seed=42):
    """M: seeds x scenarios. Baseline b: per-scenario vector, or R: seeds x scenarios (paired)."""
    rng = np.random.default_rng(seed); M = np.asarray(M); ns, nc = M.shape; d = []
    for _ in range(n_boot):
        si = rng.integers(0, ns, ns); ci = rng.integers(0, nc, nc)
        if R is not None:
            d.append(float((M[np.ix_(si, ci)] - np.asarray(R)[np.ix_(si, ci)]).mean()))
        else:
            d.append(float(M[np.ix_(si, ci)].mean() - np.asarray(b)[ci].mean()))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

def analyse(out):
    M = np.asarray(out["ppo_capacity_aware"]); seed_means = M.mean(axis=1)
    res = {"means": {k: float(np.mean(v)) for k, v in out.items() if k != "scenarios"},
           "ppo_capacity_aware_seed_means": seed_means.tolist(),
           "random_ranking_seed_means": np.asarray(out["random_ranking"]).mean(axis=1).tolist()}
    raw = {k: wilcoxon_p(seed_means - np.mean(out[k])) for k in ["gain_per_sp", "rice", "wsjf"]}
    adj = holm(list(raw.values()))
    res["H1"] = {k: {"baseline_mean": float(np.mean(out[k])), "raw_p": raw[k], "holm_p": a,
                     "two_way_ci95": two_way_bootstrap(M, b=out[k])} for k, a in zip(raw, adj)}
    R = np.asarray(out["random_ranking"])
    res["H2_vs_random"] = {"p": wilcoxon_p(seed_means - R.mean(axis=1)),
                           "two_way_ci95": two_way_bootstrap(M, R=R)}
    if "ppo_deterministic" in out:
        res["deterministic_seed_means"] = np.asarray(out["ppo_deterministic"]).mean(axis=1).tolist()
    return res


if __name__ == "__main__":
    results = {"protocol": "FRESH_EVAL_PROTOCOL.md"}
    print("Sanity check on original scenarios 200 to 214 ...")
    orig = evaluate(list(range(200, 215)), with_secondary=False)
    expected = {"ppo_capacity_aware": 13.64, "rice": 18.26, "wsjf": 16.59, "gain_per_sp": 20.07}
    got = {k: round(float(np.mean(orig[k])), 2) for k in expected}
    print("  reproduced:", got)
    if got != expected:
        print("STOP: sanity check failed. Do not run the fresh set; report this output."); sys.exit(1)
    results["original_200_214"] = {"raw": orig, "analysis": analyse(orig)}

    fresh_seeds = list(range(9000, 9002)) if SMOKE else list(range(3000, 3100))
    print(f"Fresh scenarios {fresh_seeds[0]} to {fresh_seeds[-1]} ...")
    fresh = evaluate(fresh_seeds, with_secondary=True)
    results["fresh"] = {"raw": fresh, "analysis": analyse(fresh)}

    out_file = "smoke_test_results.json" if SMOKE else "fresh_eval_results.json"
    with open(out_file, "w") as f: json.dump(results, f, indent=1)
    a = results["fresh"]["analysis"]
    print("\nFresh-set means:", {k: round(v, 2) for k, v in a["means"].items()})
    for k, r in a["H1"].items():
        print(f"  PPO vs {k}: Holm p={r['holm_p']:.4f}, two-way 95% CI of difference {r['two_way_ci95']}")
    print(f"  PPO vs random ranking: p={a['H2_vs_random']['p']:.4f}, CI {a['H2_vs_random']['two_way_ci95']}")
    print(f"Saved {out_file}. Send it back for the paper.")
