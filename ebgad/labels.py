"""Using a few labels.

The pipeline is label-free: it ends with a bank of scores and one selected score. When some nodes are labeled
(1 anomaly, 0 normal), the labels are used to fit alternatives, and as evidence in the choice between them and
the label-free selection:

    the default        the score the label-free selection picked
    stack              a logistic regression on the ranks of the whole bank, fitted on the labeled nodes
    stack+features     the same with the node features added (when ``features`` is given)
    forest             a random forest (scikit-learn's defaults) on the ranks of the bank, the node features and
                       their one- and two-hop neighbor means (when ``features`` and ``edge_index`` are given)

The label field, an option (``label_field=True`` with ``edge_index``; off by default). Every fitted model then
also sees what the graph says about the labels themselves: the model's template operator,
gamma^2 (gamma^2 I + L)^-1, applied to the indicator of the labeled anomalies and to the indicator of the
labeled normal nodes. That is the posterior mean of an anomaly field observed at the labeled nodes, under the
graph prior the model puts on every feature. Twelve columns: the two fields and their ratio at four bandwidths,
as ranks. A labeled node's own label never enters its own columns: the labeled nodes are split into the folds of
the check below, and a node of one fold gets the field of the labels of the other folds; see ``LabelField``. It
is an option because its gain is measured with labels that are a random sample of the nodes, and with labels
older than the nodes to be scored it can cost (docs/partial_labels.md). For that case ``node_times`` gives the
field in its as-of form: a node's columns use only the labels of nodes that appeared before it, so the fitted
models are trained on rows built the way the rows of a later node are.

The field is zero on every connected component that holds no labeled node. If the labels come from one part of
the graph and the nodes to be scored lie in another (an earlier period with no link to the later one), the
fitted models learn to use columns that are empty where they are applied, and the check below cannot see it: it
validates on labeled nodes. So the field is used only when the unlabeled nodes are reached by labels as the
labeled ones are: the share of unlabeled nodes in a component without a label may exceed the share of labeled
nodes in a component without a label of another fold by at most ``field_reach`` (``label_reach``; 0.1).

The rule. The default is kept unless the labeled nodes hold at least ``min_labeled`` anomalies and
``min_labeled`` normal nodes and an alternative has a cross-validated AUROC on them that exceeds the default's
by a margin whose one-sided lower confidence bound at level ``alpha`` is positive. The bound uses the paired
DeLong variance of the AUROC difference (both scores are evaluated on the same nodes) and a Student-t quantile
with min(anomalies, normals) - 1 degrees of freedom, with a Bonferroni correction when there is more than one
alternative. Every alternative is judged on its out-of-fold predictions, so on nodes it was not fitted on; the
one that wins is refitted on every labeled node. The label field is out-of-fold in the same sense: in the fit
that holds out one fold, no column of a training node has seen a label of that fold.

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
FIELD_BANDWIDTHS = (0.2, 0.5, 1.0, 2.0)  # bandwidths gamma of the label field
FIELD_PERIODS = 256                      # most distinct node times among the labeled nodes (one solve per period)
LABEL_REACH = 0.1  # largest excess of unreached unlabeled nodes over unreached labeled nodes with the field in use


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
    label_field: bool = False            # the fitted models saw the label field
    as_of: bool = False                  # in its as-of form (``node_times``)
    reach: Optional[tuple] = None        # (unreached share of the unlabeled nodes, of the labeled ones), when it was asked

    def as_dict(self, top: int = 5) -> Dict:
        return {"choice": self.choice, "default": self.default, "switched": self.switched, "reason": self.reason,
                "n_anomalies": self.n_anomalies, "n_normal": self.n_normal, "default_auc": self.default_auc,
                "critical": self.critical, "label_field": self.label_field, "as_of": self.as_of,
                "reach": list(self.reach) if self.reach is not None else None,
                "candidates": [c.as_dict() for c in self.candidates[:top]]}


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


def normalized_adjacency(edge_index, n: int):
    """D^-1/2 A D^-1/2 as a scipy CSR matrix; the graph is read as undirected and unweighted, as in ``neighbor_means``."""
    import scipy.sparse as sp
    ei = np.asarray(edge_index)
    A = sp.coo_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    dinv = 1.0 / np.sqrt(np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0))
    return (sp.diags(dinv) @ A @ sp.diags(dinv)).tocsr()


def label_splits(y_labeled: np.ndarray, folds: int = 5, seed: int = 0):
    """The stratified folds of the labeled nodes as (train, held-out) index pairs, or None when a class has fewer
    members than folds. ``stacked_scores``, ``forest_scores`` and ``LabelField`` share them."""
    from sklearn.model_selection import StratifiedKFold
    if min(int((y_labeled == 1).sum()), int((y_labeled == 0).sum())) < max(folds, 2):
        return None
    return list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(y_labeled, y_labeled))


def label_reach(edge_index, n: int, labeled: np.ndarray, splits):
    """Are the unlabeled nodes reached by labels as the labeled ones are? Returns (q_unlabeled, q_labeled).

    q_unlabeled: the share of unlabeled nodes whose connected component holds no labeled node, so that the label
    field of all labels is zero on them. q_labeled: the share of labeled nodes whose component holds no labeled
    node of another fold, so that their out-of-fold field is zero. For labeled nodes drawn at random the two
    agree up to the labels a fold leaves out; labels from one part of the graph only make the first much larger.
    """
    from scipy.sparse.csgraph import connected_components
    labeled = np.asarray(labeled, dtype=np.int64)
    n_comp, comp = connected_components(normalized_adjacency(edge_index, n), directed=False)
    fold = np.empty(len(labeled), dtype=np.int64)
    for f, (_, held) in enumerate(splits):
        fold[held] = f
    of_labeled = comp[labeled]
    total = np.bincount(of_labeled, minlength=n_comp)
    own = np.zeros((n_comp, len(splits)), dtype=np.int64)
    np.add.at(own, (of_labeled, fold), 1)
    unlabeled = np.ones(n, dtype=bool)
    unlabeled[labeled] = False
    q_unlabeled = float((total[comp[unlabeled]] == 0).mean()) if unlabeled.any() else 0.0
    return q_unlabeled, float((total[of_labeled] - own[of_labeled, fold] == 0).mean())


class LabelField:
    """The labels as noisy observations of an anomaly field on the graph.

    For each bandwidth gamma the operator T = gamma^2 (gamma^2 I + L)^-1, L = I - D^-1/2 A D^-1/2, is applied to
    the indicator of the labeled anomalies and to the indicator of the labeled normal nodes (conjugate
    gradients). The columns are the two fields and the share of the first in their sum, each as a centered rank
    over all nodes: 3 per bandwidth.

    T is linear, so it is applied once per fold and class, and the field of any set of folds is a sum. With
    ``splits`` from ``label_splits``:

        design()   (n, 3 B): a labeled node of fold g from the labels outside g, any other node from all labels.
                   The final model is fitted on its labeled rows and scores every node with it.
        nested()   (folds, L, 3 B): entry [f, i] is labeled node i, of fold g, from the labels outside f and g.
                   The fit that holds out fold f trains on these rows and predicts the held-out nodes from
                   ``heldout()``, whose rows for them hold the labels outside f.
        heldout()  (L, 3 B): labeled node i, of fold g, from the labels outside g.

    The as-of form. With ``times`` (one number per node, the period in which the node first appears) the field
    of a node holds only the labels of nodes of an earlier period: T is applied once per fold, class and period
    of the labeled nodes, and a node sums the periods before its own. A node's own label is then never among
    them, so ``design()`` gives every node the field of all (earlier) labels, ``nested()[f]`` leaves out fold f,
    and ``heldout()`` leaves out the node's own fold: the held-out rows and the rows they are predicted from are
    built alike. Give periods (days, weeks, steps), not raw timestamps: at most ``FIELD_PERIODS`` distinct ones
    among the labeled nodes.
    """

    def __init__(self, edge_index, n: int, labeled: np.ndarray, y_labeled: np.ndarray, splits,
                 bandwidths: Sequence[float] = FIELD_BANDWIDTHS, times=None):
        import scipy.sparse as sp
        from scipy.sparse.linalg import cg
        self.n, self.labeled, self.bandwidths = int(n), np.asarray(labeled, dtype=np.int64), tuple(bandwidths)
        y_labeled = np.asarray(y_labeled)
        self.folds = len(splits)
        self.fold_of = np.empty(len(self.labeled), dtype=np.int64)
        for f, (_, held) in enumerate(splits):
            self.fold_of[held] = f
        S = normalized_adjacency(edge_index, self.n)
        eye = sp.identity(self.n, format="csr")
        self.fields = np.zeros((len(self.bandwidths), 2, self.folds, self.n))      # [bandwidth, class, fold]
        self.as_of = times is not None
        if self.as_of:
            times = np.asarray(times, dtype=np.float64)
            if times.shape != (self.n,) or not np.isfinite(times).all():
                raise ValueError("node_times must hold one finite number per node")
            t_labeled = times[self.labeled]
            periods = np.unique(t_labeled)
            if len(periods) > FIELD_PERIODS:
                raise ValueError(f"node_times holds {len(periods)} distinct values among the labeled nodes; give "
                                 f"periods (days, weeks, steps), at most {FIELD_PERIODS}")
            for b, g in enumerate(self.bandwidths):
                todo = [(c, f, s, self.labeled[(self.fold_of == f) & (y_labeled == 1 - c) & (t_labeled == s)])
                        for c in (0, 1) for f in range(self.folds) for s in periods]
                todo = [q for q in todo if len(q[3])]
                for start in range(0, len(todo), 48):                                # 48 right-hand sides side by side
                    chunk = todo[start:start + 48]
                    V = np.zeros((self.n, len(chunk)))
                    for j, q in enumerate(chunk):
                        V[q[3], j] = g * g
                    X = _block_cg(S, g * g + 1.0, V)
                    for j, (c, f, s, _) in enumerate(chunk):
                        self.fields[b, c, f] += np.where(times > s, X[:, j], 0.0)    # seen by the nodes of later periods
            return
        for b, g in enumerate(self.bandwidths):
            M = ((g * g + 1.0) * eye - S).tocsr()
            for c in (0, 1):                                                         # 0: anomalies, 1: normal nodes
                for f in range(self.folds):
                    rows = self.labeled[(self.fold_of == f) & (y_labeled == 1 - c)]
                    if len(rows) == 0:
                        continue
                    v = np.zeros(self.n)
                    v[rows] = g * g
                    try:
                        self.fields[b, c, f] = cg(M, v, rtol=1e-6, maxiter=1000)[0]
                    except TypeError:                                                # scipy before 1.12
                        self.fields[b, c, f] = cg(M, v, tol=1e-6, maxiter=1000)[0]

    def columns(self, exclude: Sequence[int] = (), rows: Optional[np.ndarray] = None) -> np.ndarray:
        """The 3 B columns from the labels outside the folds in ``exclude``, for all nodes or for ``rows``."""
        keep = [f for f in range(self.folds) if f not in exclude]
        out = np.empty((self.n if rows is None else len(rows), 3 * len(self.bandwidths)))
        for b in range(len(self.bandwidths)):
            za = np.maximum(self.fields[b, 0, keep].sum(axis=0), 0.0)
            zn = np.maximum(self.fields[b, 1, keep].sum(axis=0), 0.0)
            for j, v in enumerate((za, zn, za / (za + zn + 1e-300))):
                r = rankdata(v) / self.n - 0.5
                out[:, 3 * b + j] = r if rows is None else r[rows]
        return out

    def design(self) -> np.ndarray:
        K = self.columns()
        if self.as_of:                       # no node's own label is among the earlier ones: nothing to leave out
            return K
        for f in range(self.folds):
            rows = self.labeled[self.fold_of == f]
            K[rows] = self.columns((f,), rows)
        return K

    def heldout(self) -> np.ndarray:
        out = np.zeros((len(self.labeled), 3 * len(self.bandwidths)))
        for f in range(self.folds):
            out[self.fold_of == f] = self.columns((f,), self.labeled[self.fold_of == f])
        return out

    def nested(self) -> np.ndarray:
        out = np.zeros((self.folds, len(self.labeled), 3 * len(self.bandwidths)))
        if self.as_of:
            for f in range(self.folds):
                out[f] = self.columns((f,), self.labeled)
            return out
        for f in range(self.folds):
            for g in range(f + 1, self.folds):
                in_f, in_g = self.fold_of == f, self.fold_of == g
                both = self.columns((f, g), self.labeled[in_f | in_g])
                member = self.fold_of[in_f | in_g]
                out[f][in_g] = both[member == g]
                out[g][in_f] = both[member == f]
        return out


def _block_cg(S, shift: float, B: np.ndarray, tol: float = 1e-6, maxiter: int = 1000) -> np.ndarray:
    """Solve (shift I - S) X = B for every column of B by conjugate gradients, the columns side by side."""
    X, R = np.zeros_like(B), B.copy()
    P = R.copy()
    rs = np.einsum("ij,ij->j", R, R)
    b2 = rs.copy()
    for _ in range(maxiter):
        AP = shift * P - S @ P
        den = np.einsum("ij,ij->j", P, AP)
        step = np.where(den > 0, rs / np.where(den > 0, den, 1.0), 0.0)
        X += step * P
        R -= step * AP
        rs_new = np.einsum("ij,ij->j", R, R)
        if (rs_new <= tol * tol * b2).all():
            break
        P *= np.where(rs > 0, rs_new / np.where(rs > 0, rs, 1.0), 0.0)
        P += R
        rs = rs_new
    return X


def _heldout_rows(X: np.ndarray, rows: np.ndarray, held, test: np.ndarray) -> np.ndarray:
    """Rows of X that a cross-validation fit predicts; with ``held`` their last columns are replaced by held[test]."""
    Xho = X[rows]
    if held is not None:
        Xho = np.array(Xho, dtype=np.float64)
        Xho[:, -held.shape[1]:] = held[test]
    return Xho


def _training_rows(X: np.ndarray, rows: np.ndarray, nested, fold: int, train: np.ndarray) -> np.ndarray:
    """Rows of X for a cross-validation fit; with ``nested`` their last columns are replaced by nested[fold][train]."""
    Xtr = X[rows]
    if nested is not None:
        Xtr = np.array(Xtr, dtype=np.float64)
        Xtr[:, -nested.shape[2]:] = nested[fold][train]
    return Xtr


def _forest_proba(X: np.ndarray, rows: np.ndarray, y_rows: np.ndarray, predict: np.ndarray, seed: int, n_jobs,
                  train: Optional[np.ndarray] = None, predict_rows: Optional[np.ndarray] = None):
    """Anomaly probability of the nodes ``predict`` from a default random forest fitted on ``rows`` (on the matrix
    ``train`` in their place, when given; ``predict_rows``, when given, are the rows of the nodes ``predict``)."""
    from sklearn.ensemble import RandomForestClassifier
    if len(np.unique(y_rows)) < 2:
        return np.zeros(len(predict))
    model = RandomForestClassifier(random_state=seed, n_jobs=n_jobs)
    model.fit(X[rows] if train is None else train, y_rows)
    if predict_rows is not None:
        return model.predict_proba(predict_rows)[:, 1]
    out = np.empty(len(predict))
    for start in range(0, len(predict), 500_000):          # bounded memory on graphs with millions of nodes
        block = predict[start:start + 500_000]
        out[start:start + len(block)] = model.predict_proba(X[block])[:, 1]
    return out


def forest_scores(X: np.ndarray, labeled: np.ndarray, y_labeled: np.ndarray, folds: int = 5, seed: int = 0,
                  n_jobs=None, nested: Optional[np.ndarray] = None, out_of_fold: bool = True,
                  held: Optional[np.ndarray] = None):
    """Random forest on the rows ``labeled`` of X, in the form of ``stacked_scores``.

    Returns (scores of all nodes from the fit on every labeled node, cross-validated scores of the labeled
    nodes). The second is None when a class has fewer members than folds, or with ``out_of_fold=False``.
    ``nested`` (folds, L, k), from ``LabelField.nested``: the last k columns of the training rows in the fit that
    holds out each fold. ``held`` (L, k), from ``LabelField.heldout``: the last k columns of the rows a fit
    predicts, in place of those of X (the as-of field, whose rows in X hold the labels of every fold).
    """
    full = _forest_proba(X, labeled, y_labeled, np.arange(X.shape[0]), seed, n_jobs)
    splits = label_splits(y_labeled, folds, seed) if out_of_fold else None
    if splits is None:
        return full, None
    oof = np.zeros(len(y_labeled))
    for f, (train, test) in enumerate(splits):
        fit_on = None if nested is None else _training_rows(X, labeled[train], nested, f, train)
        oof[test] = _forest_proba(X, labeled[train], y_labeled[train], labeled[test], seed, n_jobs, train=fit_on,
                                  predict_rows=None if held is None else _heldout_rows(X, labeled[test], held, test))
    return full, oof


def stacked_scores(X: np.ndarray, labeled: np.ndarray, y_labeled: np.ndarray, folds: int = 5, seed: int = 0,
                   nested: Optional[np.ndarray] = None, out_of_fold: bool = True, held: Optional[np.ndarray] = None):
    """Logistic regression on the rows ``labeled`` of X.

    Returns (scores of all nodes from the fit on every labeled node, cross-validated scores of the labeled
    nodes). The second is None when a class has fewer members than folds, or with ``out_of_fold=False``.
    ``nested`` and ``held``: as in ``forest_scores``.
    """
    Xl = X[labeled]
    full = _fit_logistic(Xl, y_labeled).decision_function(X)
    splits = label_splits(y_labeled, folds, seed) if out_of_fold else None
    if splits is None:
        return full, None
    oof = np.zeros(len(y_labeled))
    for f, (train, test) in enumerate(splits):
        Xtr = _training_rows(X, labeled[train], nested, f, train)
        oof[test] = _fit_logistic(Xtr, y_labeled[train]).decision_function(
            Xl[test] if held is None else _heldout_rows(X, labeled[test], held, test))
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
    label_field: bool = False,
    field_reach: Optional[float] = LABEL_REACH,
    node_times=None,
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
    label_field the label field as twelve more columns of every fitted model (module docstring); needs
                ``edge_index`` and two labeled nodes of each class. Off by default.
    field_reach the field is left out when the unlabeled nodes are reached by labels less than the labeled ones
                are, by more than this difference of shares (``label_reach``); None: no such condition
    node_times  optional (n,) period in which each node first appears. The label field is then built in its
                as-of form: a node's columns hold only the labels of nodes of earlier periods (``LabelField``).
                For labels that are older than the nodes to be scored. A field that is empty on every node is
                left out.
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

    field_used, reach, as_of = False, None, False

    def result(choice, vec, switched, reason, default_auc=float("nan"), critical=float("nan"), cands=(), extras=None):
        return LabelResult(score=vec, choice=choice, default=default, switched=switched, reason=reason,
                           n_anomalies=m, n_normal=n, default_auc=default_auc, critical=critical,
                           candidates=list(cands), extras=extras or {}, label_field=field_used, reach=reach,
                           as_of=as_of)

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
        k_folds = max(2, min(folds, m, n))
        decided = m >= min_labeled and n >= min_labeled      # under the floor nothing is compared: no out-of-fold fits
        ranks = _ranks01(S)
        parts = lambda *blocks: np.column_stack(blocks) if len(blocks) > 1 else blocks[0]
        tail, nested, held = (), None, None
        splits = label_splits(y_labeled, k_folds, seed)
        if label_field and edge_index is not None and splits is not None:
            if field_reach is not None:
                reach = label_reach(edge_index, S.shape[0], labeled, splits)
            if reach is None or reach[0] - reach[1] <= field_reach:
                lf = LabelField(edge_index, S.shape[0], labeled, y_labeled, splits, times=node_times)
                if not lf.as_of or lf.fields.any():          # an as-of field that is empty everywhere says nothing
                    tail, nested = (lf.design(),), (lf.nested() if decided else None)
                    held = lf.heldout() if lf.as_of and decided else None
                    field_used, as_of = True, lf.as_of
                del lf
        designs = {"stack": parts(ranks, *tail)}
        if features is not None:
            designs["stack+features"] = parts(ranks, _standardize(features), *tail)
        fitted = {tag: stacked_scores(X, labeled, y_labeled, folds=k_folds, seed=seed, nested=nested, out_of_fold=decided,
                                      held=held)
                  for tag, X in designs.items()}
        if forest and features is not None and edge_index is not None:
            feats = np.asarray(features, dtype=np.float64)
            X_forest = parts(ranks, feats, neighbor_means(feats, edge_index), *tail)
            fitted["forest"] = forest_scores(X_forest, labeled, y_labeled, folds=k_folds, seed=seed, n_jobs=n_jobs,
                                             nested=nested, out_of_fold=decided, held=held)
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
