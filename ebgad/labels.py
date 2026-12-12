"""Using a few labels.

The pipeline is label-free: it ends with a bank of scores and one selected score. When some nodes are labeled
(1 anomaly, 0 normal), the labels are used to fit alternatives, and as evidence in the choice between them and
the label-free selection:

    the default        the score the label-free selection picked
    stack              a logistic regression on the ranks of the whole bank, fitted on the labeled nodes
    stack+features     the same with the node features added (when ``features`` is given)
    forest             a random forest (scikit-learn's defaults) on the ranks of the bank, the node features and
                       their one- and two-hop neighbor means (when ``features`` and ``edge_index`` are given)

The rule. The default is kept unless the labeled nodes hold at least ``min_labeled`` anomalies and
``min_labeled`` normal nodes and an alternative has a cross-validated AUROC on them that exceeds the default's
by a margin whose one-sided lower confidence bound at level ``alpha`` is positive. The bound uses the paired
DeLong variance of the AUROC difference (both scores are evaluated on the same nodes) and a Student-t quantile
with min(anomalies, normals) - 1 degrees of freedom, with a Bonferroni correction when there is more than one
alternative. Every alternative is judged on its out-of-fold predictions, so on nodes it was not fitted on; the
one that wins is refitted on every labeled node.

The evidence bar. ``alpha = 0.5`` is the default: with one alternative the default is replaced as soon as the
out-of-fold estimate is better, with three the estimate has to be ahead by about one standard error. In the
studies of docs/partial_labels.md this is where the labels help most at small budgets while the result stays
at or above the label-free score on average, on every graph and at every label share measured.
``alpha = 0.05`` is the strict reading, "override only on strong evidence": a false replacement then has about
the probability of the level, and fewer labels are used (a 5% test cannot pass with a handful of labeled
anomalies, whatever its form). Use it when a replacement must be defensible on its own.

Why a rule at all: with a handful of labeled anomalies a fitted model is mostly noise, and where the label-free
selection is already good, using the labels without any check makes things worse (docs/partial_labels.md).

``members=True`` adds every other bank member, read upward or downward ("-name"), to the alternatives. A member
keeps its closed-form null distribution, which a fitted model does not have, at the price of a correction over
many more candidates.

``use_labels`` is the entry point; ``run_ebgad.py --label-frac`` calls it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import rankdata, t as student_t


LABEL_MIN = 5      # labeled anomalies, and labeled normal nodes, needed before labels may override the default
LABEL_ALPHA = 0.5  # level of the one-sided bound an alternative has to clear (0.05: only on strong evidence)


def auc_components(S: np.ndarray, y: np.ndarray):
    """AUROC of every column of S on labeled nodes, with DeLong's structural components.

    S : (L, K) scores of the labeled nodes; y : (L,) with 1 for anomaly and 0 for normal.
    Returns (auc (K,), V10 (m, K), V01 (n, K)): V10[i, k] is the share of normal nodes that anomaly i outranks
    under score k (ties count one half), V01[j, k] the share of anomalies that outrank normal node j. Both
    average to the AUROC.
    """
    S = np.asarray(S, dtype=np.float64)
    if S.ndim == 1:
        S = S[:, None]
    pos, neg = y == 1, y == 0
    m, n = int(pos.sum()), int(neg.sum())
    if m == 0 or n == 0:
        raise ValueError("both classes are needed among the labeled nodes")
    r_all = rankdata(S, axis=0)
    r_pos = rankdata(S[pos], axis=0)
    r_neg = rankdata(S[neg], axis=0)
    V10 = (r_all[pos] - r_pos) / n
    V01 = 1.0 - (r_all[neg] - r_neg) / m
    return V10.mean(axis=0), V10, V01


def paired_auc_difference(V10_c, V01_c, V10_d, V01_d):
    """AUROC(candidate) - AUROC(default) and its DeLong variance, for scores evaluated on the same nodes.

    Components of candidates are (m, C) and (n, C); those of the default are (m,) and (n,).
    """
    d10 = V10_c - V10_d[:, None]
    d01 = V01_c - V01_d[:, None]
    m, n = d10.shape[0], d01.shape[0]
    delta = d10.mean(axis=0)
    var = d10.var(axis=0, ddof=1) / m + d01.var(axis=0, ddof=1) / n
    return delta, var


@dataclass
class Candidate:
    name: str
    auc: float            # AUROC on the labeled nodes (cross-validated for the stacked models)
    delta: float          # AUROC minus the default's
    se: float             # standard error of delta (paired DeLong)
    lower: float          # one-sided lower confidence bound of delta

    def as_dict(self) -> Dict:
        return {"name": self.name, "auc": self.auc, "delta": self.delta, "se": self.se, "lower": self.lower}


@dataclass
class LabelResult:
    score: np.ndarray                    # (n,) final score of every node, larger = more anomalous
    choice: str                          # name of the chosen candidate
    default: str
    switched: bool
    reason: str
    n_anomalies: int
    n_normal: int
    default_auc: float                   # AUROC of the default on the labeled nodes (NaN without both classes)
    critical: float                      # Student-t quantile used for the bounds (NaN when the guard did not run)
    candidates: List[Candidate] = field(default_factory=list)   # best first, by lower bound
    extras: Dict[str, np.ndarray] = field(default_factory=dict)  # unguarded readings, for analysis

    def as_dict(self, top: int = 5) -> Dict:
        return {"choice": self.choice, "default": self.default, "switched": self.switched, "reason": self.reason,
                "n_anomalies": self.n_anomalies, "n_normal": self.n_normal, "default_auc": self.default_auc,
                "critical": self.critical, "candidates": [c.as_dict() for c in self.candidates[:top]]}


def _ranks01(M: np.ndarray) -> np.ndarray:
    """Column-wise ranks scaled to (0, 1]; uses no label."""
    M = np.nan_to_num(np.asarray(M, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return rankdata(M, axis=0) / M.shape[0]


def _standardize(M: np.ndarray) -> np.ndarray:
    M = np.nan_to_num(np.asarray(M, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    sd = M.std(axis=0)
    return (M - M.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def _fit_logistic(X: np.ndarray, y: np.ndarray):
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    model.fit(X, y)
    return model


def neighbor_means(x: np.ndarray, edge_index) -> np.ndarray:
    """One- and two-hop neighbor means of the node features, side by side: (n, 2 d).

    The graph is read as undirected and unweighted; a node without neighbors gets zeros. No parameter is fitted.
    """
    import scipy.sparse as sp
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    ei = np.asarray(edge_index)
    A = sp.coo_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    P = sp.diags(1.0 / np.maximum(deg, 1.0)) @ A
    h1 = P @ x
    return np.column_stack([h1, P @ h1])


def _forest_proba(X: np.ndarray, rows: np.ndarray, y_rows: np.ndarray, predict: np.ndarray, seed: int, n_jobs):
    """Anomaly probability of the nodes ``predict`` from a default random forest fitted on ``rows``."""
    from sklearn.ensemble import RandomForestClassifier
    if len(np.unique(y_rows)) < 2:
        return np.zeros(len(predict))
    model = RandomForestClassifier(random_state=seed, n_jobs=n_jobs)
    model.fit(X[rows], y_rows)
    out = np.empty(len(predict))
    for start in range(0, len(predict), 500_000):          # bounded memory on graphs with millions of nodes
        block = predict[start:start + 500_000]
        out[start:start + len(block)] = model.predict_proba(X[block])[:, 1]
    return out


def forest_scores(X: np.ndarray, labeled: np.ndarray, y_labeled: np.ndarray, folds: int = 5, seed: int = 0,
                  n_jobs=None):
    """Random forest on the rows ``labeled`` of X, in the form of ``stacked_scores``.

    Returns (scores of all nodes from the fit on every labeled node, cross-validated scores of the labeled
    nodes). The second is None when a class has fewer members than folds.
    """
    from sklearn.model_selection import StratifiedKFold
    full = _forest_proba(X, labeled, y_labeled, np.arange(X.shape[0]), seed, n_jobs)
    if min(int((y_labeled == 1).sum()), int((y_labeled == 0).sum())) < max(folds, 2):
        return full, None
    oof = np.zeros(len(y_labeled))
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(labeled, y_labeled):
        oof[test] = _forest_proba(X, labeled[train], y_labeled[train], labeled[test], seed, n_jobs)
    return full, oof


def stacked_scores(X: np.ndarray, labeled: np.ndarray, y_labeled: np.ndarray, folds: int = 5, seed: int = 0):
    """Logistic regression on the rows ``labeled`` of X.

    Returns (scores of all nodes from the fit on every labeled node, cross-validated scores of the labeled
    nodes). The second is None when a class has fewer members than folds.
    """
    from sklearn.model_selection import StratifiedKFold
    Xl = X[labeled]
    full = _fit_logistic(Xl, y_labeled).decision_function(X)
    if min(int((y_labeled == 1).sum()), int((y_labeled == 0).sum())) < max(folds, 2):
        return full, None
    oof = np.zeros(len(y_labeled))
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(Xl, y_labeled):
        oof[test] = _fit_logistic(Xl[train], y_labeled[train]).decision_function(Xl[test])
    return full, oof


def use_labels(
    scores: Dict[str, np.ndarray],
    default: str,
    labeled: Sequence[int],
    y_labeled: Sequence[int],
    features: Optional[np.ndarray] = None,
    alpha: float = LABEL_ALPHA,
    min_labeled: int = LABEL_MIN,
    allow_flip: bool = True,
    stack: bool = True,
    members: bool = False,
    folds: int = 5,
    seed: int = 0,
    edge_index=None,
    forest: bool = True,
    n_jobs=None,
) -> LabelResult:
    """Choose the final score given a few labeled nodes; see the module docstring for the rule.

    scores      {name: (n,) score}, larger = more anomalous; the bank of the label-free run
    default     name of the label-free selection
    labeled     indices of the labeled nodes; y_labeled their labels (1 anomaly, 0 normal)
    features    optional (n, d) node features for the "stack+features" candidate
    edge_index  optional (2, E) edges; with ``features`` it adds the "forest" candidate (``forest=False`` leaves
                it out), which also sees the neighbor means of the features
    alpha       level of the one-sided bound, before the Bonferroni correction (0.5 by default, 0.05 = strict)
    min_labeled minimum number of labeled anomalies, and of labeled normal nodes, for any override
    members     also consider every other bank member, in either direction (``allow_flip``), as an alternative
    n_jobs      parallel jobs of the forest (the result does not depend on it)
    """
    if default not in scores:
        raise KeyError(f"default score {default!r} is not in the bank")
    min_labeled = max(2, int(min_labeled))      # a variance needs two nodes of each class
    names = list(scores)
    labeled = np.asarray(labeled, dtype=np.int64)
    y_labeled = np.asarray(y_labeled, dtype=np.int64)
    if labeled.shape != y_labeled.shape:
        raise ValueError("labeled and y_labeled must have the same length")
    if len(labeled) and not np.isin(y_labeled, (0, 1)).all():
        raise ValueError("labels must be 0 (normal) or 1 (anomaly)")
    S = np.column_stack([np.nan_to_num(np.asarray(scores[k], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
                         for k in names])
    d = names.index(default)
    m, n = int((y_labeled == 1).sum()), int((y_labeled == 0).sum())

    def result(choice, vec, switched, reason, default_auc=float("nan"), critical=float("nan"), cands=(), extras=None):
        return LabelResult(score=vec, choice=choice, default=default, switched=switched, reason=reason,
                           n_anomalies=m, n_normal=n, default_auc=default_auc, critical=critical,
                           candidates=list(cands), extras=extras or {})

    if m == 0 or n == 0:
        return result(default, S[:, d], False, "the labeled nodes do not hold both classes")

    # ---- candidates, evaluated on the labeled nodes
    auc, V10, V01 = auc_components(S[labeled], y_labeled)
    cand_names, vectors = [], {}
    c10, c01 = np.zeros((m, 0)), np.zeros((n, 0))
    if members:
        keep = np.arange(len(names)) != d
        cand_names = [names[k] for k in np.where(keep)[0]]
        c10, c01 = V10[:, keep], V01[:, keep]
        vectors = {names[k]: S[:, k] for k in np.where(keep)[0]}
        if allow_flip:
            cand_names += ["-" + k for k in names]
            c10 = np.column_stack([c10, 1.0 - V10])
            c01 = np.column_stack([c01, 1.0 - V01])
            vectors.update({"-" + k: -S[:, i] for i, k in enumerate(names)})

    extras = {}
    naive = int(np.argmax(np.maximum(auc, 1.0 - auc))) if allow_flip else int(np.argmax(auc))
    extras["select"] = S[:, naive] * (1.0 if (auc[naive] >= 0.5 or not allow_flip) else -1.0)
    if stack:
        designs = {"stack": _ranks01(S)}
        if features is not None:
            designs["stack+features"] = np.column_stack([designs["stack"], _standardize(features)])
        fitted = {tag: stacked_scores(X, labeled, y_labeled, folds=max(2, min(folds, m, n)), seed=seed)
                  for tag, X in designs.items()}
        if forest and features is not None and edge_index is not None:
            feats = np.asarray(features, dtype=np.float64)
            X_forest = np.column_stack([designs["stack"], feats, neighbor_means(feats, edge_index)])
            fitted["forest"] = forest_scores(X_forest, labeled, y_labeled, folds=max(2, min(folds, m, n)), seed=seed,
                                             n_jobs=n_jobs)
        for tag, (full, oof) in fitted.items():
            extras[tag] = full
            if oof is not None:
                _, o10, o01 = auc_components(oof, y_labeled)
                cand_names.append(tag)
                c10 = np.column_stack([c10, o10])
                c01 = np.column_stack([c01, o01])
                vectors[tag] = full

    if m < min_labeled or n < min_labeled:
        return result(default, S[:, d], False,
                      f"fewer than {min_labeled} labeled anomalies or normal nodes: the label-free selection is kept",
                      default_auc=float(auc[d]), extras=extras)
    if not cand_names:
        return result(default, S[:, d], False, "no alternative to the label-free selection was requested",
                      default_auc=float(auc[d]), extras=extras)

    # ---- the check: one-sided lower bound of the gain over the default, corrected for the number of candidates
    delta, var = paired_auc_difference(c10, c01, V10[:, d], V01[:, d])
    se = np.sqrt(np.maximum(var, 0.0))
    critical = float(student_t.ppf(1.0 - alpha / len(cand_names), df=min(m, n) - 1))
    lower = delta - critical * se
    order = np.argsort(-lower)
    cands = [Candidate(cand_names[i], float(auc[d] + delta[i]), float(delta[i]), float(se[i]), float(lower[i]))
             for i in order]
    best = cands[0]
    if best.lower > 0:
        return result(best.name, vectors[best.name], True,
                      f"{best.name} beats the label-free selection by {100 * best.delta:.1f} AUROC points on the "
                      f"labeled nodes (lower bound {100 * best.lower:.1f})",
                      default_auc=float(auc[d]), critical=critical, cands=cands, extras=extras)
    return result(default, S[:, d], False,
                  f"no candidate clears the bar against the label-free selection (level {alpha:g})",
                  default_auc=float(auc[d]), critical=critical, cands=cands, extras=extras)


def reveal_labels(y: np.ndarray, frac: float, seed: int = 0):
    """Simulate partial labels: a random fraction of the evaluable nodes (y in {0, 1}) is labeled.

    Returns (indices of the labeled nodes, their labels). ``frac=1`` labels every evaluable node.
    """
    if not 0.0 < frac <= 1.0:
        raise ValueError("the label fraction must be in (0, 1]")
    y = np.asarray(y)
    evaluable = np.where((y == 0) | (y == 1))[0]
    if frac >= 1.0:
        return evaluable, y[evaluable].astype(np.int64)
    rng = np.random.default_rng(seed)
    labeled = evaluable[rng.random(len(evaluable)) < frac]
    return labeled, y[labeled].astype(np.int64)
