import itertools
import numpy as np

# ---------------------------------------------------------------
# 1. Stimulus space
# ---------------------------------------------------------------
FEATURES = [("color", ["red", "green"]),
            ("shape", ["circle", "square"]),
            ("size",  ["small", "big"]),
            ("border", ["none", "bold"])]


def make_items(n_features):
    """All items as tuples of 0/1 feature values. 3 features -> 8 items."""
    return list(itertools.product([0, 1], repeat=n_features))


def item_name(item):
    return " ".join(FEATURES[f][1][v] for f, v in enumerate(item))


# ---------------------------------------------------------------
# 2. Hypothesis space + prior  (Rational-Rules-style DNF)
# ---------------------------------------------------------------
def build_hypotheses(n_features, max_terms=4):
    """Enumerate DNF rules (OR of up to max_terms ANDs of literals like color=red).

    Two rules that label every item the same way are the same concept for the
    learner, so we key hypotheses by their *extension* (which items are 'yes')
    and keep the shortest rule (fewest literals) for each extension.

    Returns: ext (n_hyp x n_items bool), n_literals (n_hyp,), rule strings.
    """
    items = make_items(n_features)
    n_items = len(items)

    # Every conjunction: each feature is either required = 0, required = 1, or absent.
    conjs = []
    for spec in itertools.product([None, 0, 1], repeat=n_features):
        mask = 0
        for i, it in enumerate(items):
            if all(s is None or it[f] == s for f, s in enumerate(spec)):
                mask |= 1 << i
        conjs.append((mask, sum(s is not None for s in spec), spec))

    # Dynamic programming over bitmask extensions: best[m] = fewest literals to express m.
    INF = 10 ** 6
    size = 1 << n_items
    best = np.full(size, INF, dtype=np.int64)
    best[0] = 0                                 # empty OR = "nothing is in the concept"
    how = {0: []}
    for _ in range(max_terms):
        reachable = np.nonzero(best < INF)[0]
        new_best = best.copy()
        for mask, cost, spec in conjs:
            cand = best[reachable] + cost
            target = reachable | mask
            better = cand < new_best[target]
            for t, src, c in zip(target[better], reachable[better], cand[better]):
                if c < new_best[t]:
                    new_best[t] = c
                    how[int(t)] = how[int(src)] + [spec]
        best = new_best

    exts = np.nonzero(best < INF)[0]
    ext = np.array([[(m >> i) & 1 for i in range(n_items)] for m in exts], dtype=bool)
    n_lit = best[exts]
    rules = [rule_string(how[int(m)]) for m in exts]
    return ext, n_lit, rules


def rule_string(terms):
    if not terms:
        return "FALSE"
    out = []
    for spec in terms:
        lits = [FEATURES[f][1][v] for f, v in enumerate(spec) if v is not None]
        out.append(" AND ".join(lits) if lits else "TRUE")
    return " OR ".join(f"({t})" if " AND " in t and len(terms) > 1 else t for t in out)


def log_prior(n_lit, lam):
    lp = -lam * n_lit.astype(float)
    return lp - np.logaddexp.reduce(lp)


# ---------------------------------------------------------------
# 3. Likelihood + posterior
# ---------------------------------------------------------------
def log_lik_one(ext, item_idx, label, eps):
    """log P(label | h, item) for every h: 1-eps if h agrees with label, eps otherwise."""
    agrees = ext[:, item_idx] == label
    return np.where(agrees, np.log(1 - eps), np.log(eps))


def normalize(lp):
    return lp - np.logaddexp.reduce(lp, axis=-1, keepdims=True)


# ---------------------------------------------------------------
# 4. "Knowing" and the closeness measures
# ---------------------------------------------------------------
def knows(log_post, theta):
    return np.exp(log_post.max(axis=-1)) >= theta


def entropy_bits(log_post):
    p = np.exp(log_post)
    return -(p * log_post).sum(axis=-1) / np.log(2)


def predict_yes(log_post, ext, item_idx, eps):
    """Posterior predictive P(label = yes | item)."""
    p = np.exp(log_post)
    p_in = p[ext[:, item_idx]].sum()
    return p_in * (1 - eps) + (1 - p_in) * eps


def normative_closeness(log_post, ext, eps, theta, rng, n_sims=200, max_steps=60):
    """Expected number of additional examples until the learner knows the concept.

    1. sample a 'true' concept from the learner's current posterior
    2. sample future items uniformly (with replacement) and noisy labels from it
    3. update until max_h P(h|D) >= theta, count steps
    4. average over simulations
    Runs n_sims simulations in parallel as rows of a matrix.
    """
    n_hyp, n_items = ext.shape
    p = np.exp(log_post)
    true_h = rng.choice(n_hyp, size=n_sims, p=p / p.sum())
    lp = np.tile(log_post, (n_sims, 1))
    steps = np.zeros(n_sims)
    done = knows(lp, theta)
    log1e, loge = np.log(1 - eps), np.log(eps)
    for t in range(1, max_steps + 1):
        if done.all():
            break
        items = rng.integers(n_items, size=n_sims)
        labels = ext[true_h, items] ^ (rng.random(n_sims) < eps)   # noisy label
        agrees = ext[:, items].T == labels[:, None]                 # n_sims x n_hyp
        lp = normalize(lp + np.where(agrees, log1e, loge))
        newly = ~done & knows(lp, theta)
        steps[newly] = t
        done |= newly
    steps[~done] = max_steps                                        # censored
    return steps.mean()


# ---------------------------------------------------------------
# 5. Shepard, Hovland & Jenkins (1961) concept types, 3 binary features
# ---------------------------------------------------------------
# Items are (color, shape, size) bits; these are the 4 'yes' items of each type.
SHJ = {
    "I":   [(0,0,0), (0,0,1), (0,1,0), (0,1,1)],
    "II":  [(0,0,0), (0,0,1), (1,1,0), (1,1,1)],
    "III": [(0,0,0), (0,0,1), (0,1,0), (1,0,1)],
    "IV":  [(0,0,0), (0,0,1), (0,1,0), (1,0,0)],
    "V":   [(0,0,0), (0,0,1), (0,1,0), (1,1,1)],
    "VI":  [(0,0,0), (0,1,1), (1,0,1), (1,1,0)],
}


def shj_labels(type_name, n_features):
    """True labels for every item. Extra features (e.g. border) are irrelevant."""
    yes = set(SHJ[type_name])
    return np.array([it[:3] in yes for it in make_items(n_features)])


# ---------------------------------------------------------------
# 6. Run the learner on one training sequence
# ---------------------------------------------------------------
def run_learner(true_labels, ext, n_lit, lam, eps, theta, n_trials, rng,
                n_sims=200, label_noise=0.0, compute_normative=True):
    """Show one random item per trial, learner predicts, gets feedback, updates.
    Records every closeness measure *before* each trial's feedback."""
    n_items = ext.shape[1]
    lp = log_prior(n_lit, lam)
    rec = {k: [] for k in ["normative", "entropy", "top_p", "correct", "known"]}
    for t in range(n_trials):
        rec["normative"].append(normative_closeness(lp, ext, eps, theta, rng, n_sims)
                                if compute_normative else np.nan)
        rec["entropy"].append(entropy_bits(lp))
        rec["top_p"].append(np.exp(lp.max()))
        rec["known"].append(bool(knows(lp, theta)))
        i = rng.integers(n_items)
        label = true_labels[i] ^ (rng.random() < label_noise)
        rec["correct"].append((predict_yes(lp, ext, i, eps) > 0.5) == true_labels[i])
        lp = normalize(lp + log_lik_one(ext, i, label, eps))
    return {k: np.array(v, dtype=float) for k, v in rec.items()}, lp


def running_accuracy(correct, window=8):
    """Past performance: accuracy over the last `window` trials (before trial t)."""
    out = np.full(len(correct), np.nan)
    for t in range(1, len(correct)):
        out[t] = correct[max(0, t - window):t].mean()
    return out
