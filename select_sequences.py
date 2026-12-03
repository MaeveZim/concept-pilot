"""Pick fixed item sequences for the pilot, using the Bayesian learner (rr.py).

For each SHJ type (I, IV, VI):
  1. generate candidate sequences: 3 blocks, each block = the 8 items in a random order (24 trials)
  2. run the model on each sequence; at the probe trials (every 4th trial) record
     normative closeness and running accuracy (both measured before that trial's feedback)
  3. keep the sequences where the two measures disagree most
Writes sequences.json (for the experiment) and model_predictions.csv (for analysis).
"""
import csv
import json
import sys

import numpy as np

sys.path.insert(0, ".")
import rr

TYPES = ["I", "IV", "VI"]
N_BLOCKS, N_ITEMS = 3, 8
N_TRIALS = N_BLOCKS * N_ITEMS
PROBES = list(range(4, N_TRIALS + 1, 4))          # 1-based trial numbers: 4, 8, ..., 24
N_CANDIDATES, N_KEEP = 150, 2
LAM, EPS, THETA = 1.0, 0.1, 0.9

rng = np.random.default_rng(2026)
ext, n_lit, rules = rr.build_hypotheses(3)


def run_sequence(seq, labels, normative_at, n_sims):
    """Run the learner on a fixed item sequence; measures are recorded before each trial's feedback.
    Returns per-trial arrays (index t-1 = trial t)."""
    lp = rr.log_prior(n_lit, LAM)
    out = {k: [] for k in ["normative", "entropy", "top_p", "p_yes", "model_correct"]}
    for t, i in enumerate(seq, start=1):
        out["normative"].append(rr.normative_closeness(lp, ext, EPS, THETA, rng, n_sims)
                                if t in normative_at else np.nan)
        out["entropy"].append(rr.entropy_bits(lp))
        out["top_p"].append(np.exp(lp.max()))
        p = rr.predict_yes(lp, ext, i, EPS)
        out["p_yes"].append(p)
        out["model_correct"].append((p > 0.5) == labels[i])
        lp = rr.normalize(lp + rr.log_lik_one(ext, i, labels[i], EPS))
    out = {k: np.array(v, dtype=float) for k, v in out.items()}
    out["running_acc"] = rr.running_accuracy(out["model_correct"])
    return out


def make_sequence():
    return [int(i) for _ in range(N_BLOCKS) for i in rng.permutation(N_ITEMS)]


selected, rows = {}, []
for typ in TYPES:
    labels = rr.shj_labels(typ, 3)
    cands = []
    for _ in range(N_CANDIDATES):
        seq = make_sequence()
        res = run_sequence(seq, labels, set(PROBES), n_sims=100)
        idx = [t - 1 for t in PROBES]
        cands.append((seq, res["normative"][idx], res["running_acc"][idx]))

    # standardize both measures across all candidates' probes, then score disagreement
    N = np.array([c[1] for c in cands])
    A = np.array([c[2] for c in cands])
    zN = (N - N.mean()) / N.std()
    zA = ((1 - A) - (1 - A).mean()) / (1 - A).std()     # low accuracy = "far" for the heuristic
    div = ((zN - zA) ** 2).mean(axis=1)
    best = np.argsort(-div)[:N_KEEP]
    print(f"Type {typ}: divergence of kept sequences {div[best].round(2)}, candidate median {np.median(div):.2f}")

    selected[typ] = []
    for rank, b in enumerate(best):
        seq = cands[b][0]
        seq_id = f"{typ}-{rank + 1}"
        selected[typ].append({"seq_id": seq_id, "items": seq})
        res = run_sequence(seq, labels, set(range(1, N_TRIALS + 1)), n_sims=400)   # full predictions
        for t in range(1, N_TRIALS + 1):
            rows.append({"seq_id": seq_id, "shj_type": typ, "trial": t, "item": seq[t - 1],
                         "true_label": int(labels[seq[t - 1]]), "is_probe": int(t in PROBES),
                         "normative": round(res["normative"][t - 1], 3),
                         "model_running_acc": round(res["running_acc"][t - 1], 3),
                         "entropy_bits": round(res["entropy"][t - 1], 3),
                         "top_p": round(res["top_p"][t - 1], 4),
                         "model_p_yes": round(res["p_yes"][t - 1], 4)})

meta = {"labels": {t: [int(x) for x in rr.shj_labels(t, 3)] for t in TYPES},
        "probe_trials": PROBES, "params": {"lambda": LAM, "eps": EPS, "theta": THETA},
        "item_coding": "item k = bits (dim1, dim2, dim3) of k, dim1 most significant",
        "sequences": selected}
json.dump(meta, open("sequences.json", "w"), indent=1)
with open("model_predictions.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote sequences.json and model_predictions.csv,", len(rows), "rows")
