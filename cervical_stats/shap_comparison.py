"""Comparación de modelos SLR, GOR2, GOR1 frente a SHAP (GBRT) y Random Forest (RF).

Este módulo extiende ``cervical_stats`` para analizar el dataset clínico real
``risk_factors_cervical_cancer.csv`` (UCI Machine Learning Repository) y comparar:

1. **Atribución Global (clasificación de ``Biopsy``, estilo Figura 8):**
   - **Panel A (TreeSHAP en log-odds):** Gradient Boosted Trees de segundo orden con
     algoritmo exacto **TreeSHAP** (Lundberg et al., 2020, *Nature Machine Intelligence*).
   - **Panel B (Random Forest — Reducción Media de Impureza de Gini):** bosque aleatorio
     clasificador entrenado sobre la misma división estratificada 75/25 sin fuga de datos.

2. **Comparación directa de 5 modelos sobre el par de preguntas $(X, Y)$:**
   Compara ``SLR``, ``GOR2`` (Deming), ``GOR1`` (Das et al., 2018), ``SHAP`` (GBRT) y
   ``RF`` (Random Forest Regressor) usando:
   - Métricas dentro de la muestra: ``slope`` (o pendiente efectiva equivalente en SHAP/RF),
     ``intercept``, ``RMSE``, ``MAE``, ``R_xy``, ``R2``.
   - Validación cruzada $k$-fold estricta (``CV_RMSE``, ``CV_MAE``, ``CV_R2``) reajustando
     los 5 modelos en cada pliegue.
   - Atribución SHAP exacta de $X$ para cada modelo (``mean_abs_SHAP``):
     LinearSHAP analítico $\\phi_X(x_i) = \\beta_1 (x_i - \\bar X)$ para SLR/GOR2/GOR1 y
     TreeSHAP exacto $\\phi_X(x_i) = \\hat f(x_i) - \\mathbb{E}[\\hat f(X)]$ para GBRT y RF.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from cervical_stats.data_io import PairedData, load_paired_csv
from cervical_stats.metrics import regression_metrics
from cervical_stats.orthogonal_regression import METHODS, RegressionResult, fit_all, validate_inputs

PathLike = Union[str, Path]

DEFAULT_UCI_CSV = Path(__file__).resolve().parent.parent / "data" / "real" / "risk_factors_cervical_cancer.csv"

# Columnas diagnósticas objetivo en UCI (se excluyen como predictores para evitar fuga de objetivo)
TARGET_COLUMNS: Tuple[str, ...] = ("Hinselmann", "Schiller", "Citology", "Biopsy")

# Top 5 preguntas clínicas según atribución global TreeSHAP / Gini (Figura 8 del informe CaCu)
SHAP_TOP5_FEATURES: Tuple[str, ...] = (
    "Num of pregnancies",
    "Number of sexual partners",
    "First sexual intercourse",
    "Hormonal Contraceptives (years)",
    "Age",
)

# Pares recomendados a partir del Top-5 global SHAP ordenados por fuerza de asociación lineal
RECOMMENDED_SHAP_PAIRS: List[Tuple[str, str, str]] = [
    (
        "Age",
        "Num of pregnancies",
        "Par principal (Top #5 y #1 en SHAP; mayor correlación r ≈ 0.55, n=802)",
    ),
    (
        "Age",
        "First sexual intercourse",
        "Par alternativo 1 (Top #5 y #3 en SHAP; r ≈ 0.37, n=851)",
    ),
    (
        "Age",
        "Hormonal Contraceptives (years)",
        "Par alternativo 2 (Top #5 y #4 en SHAP; r ≈ 0.29, n=750)",
    ),
    (
        "Num of pregnancies",
        "Hormonal Contraceptives (years)",
        "Par alternativo 3 (Top #1 y #4 en SHAP; r ≈ 0.22, n=701)",
    ),
]

SHAP_COMPARED_METHODS: Tuple[str, ...] = ("SLR", "GOR2", "GOR1", "SHAP")
RF_COMPARED_METHODS: Tuple[str, ...] = ("SLR", "GOR2", "GOR1", "RF")
RF_GOR1_COMPARED_METHODS: Tuple[str, ...] = ("SLR", "GOR2", "GOR1", "RF", "RF-GOR1")
ALL_COMPARED_METHODS: Tuple[str, ...] = ("SLR", "GOR2", "GOR1", "SHAP", "RF")


# ---------------------------------------------------------------------------
# Árboles de decisión (2.º orden / MSE / Gini) + Algoritmo Exacto TreeSHAP
# ---------------------------------------------------------------------------


@dataclass
class _TreeArrays:
    """Representación compacta de un árbol binario para inferencia y TreeSHAP exacto."""

    feature: NDArray[np.int64]       # índice de variable (-1 en hojas)
    threshold: NDArray[np.float64]   # umbral de división (<= va a izquierda)
    left: NDArray[np.int64]          # hijo izquierdo (-1 en hojas)
    right: NDArray[np.int64]         # hijo derecho (-1 en hojas)
    value: NDArray[np.float64]       # valor de hoja (0.0 en internos)
    cover: NDArray[np.float64]       # peso/número de observaciones de entrenamiento en el nodo


def _build_second_order_tree(
    X: NDArray[np.float64],
    grad: NDArray[np.float64],
    hess: NDArray[np.float64],
    max_depth: int = 3,
    min_samples_leaf: int = 12,
    l2_reg: float = 2.0,
    min_gain: float = 1e-6,
    max_thresholds: int = 48,
) -> _TreeArrays:
    """Entrena un árbol de regresión con criterio XGBoost de segundo orden (g, h)."""
    features: List[int] = []
    thresholds: List[float] = []
    lefts: List[int] = []
    rights: List[int] = []
    values: List[float] = []
    covers: List[float] = []

    n_features = X.shape[1]

    def _add_node(feat: int, thr: float, l_idx: int, r_idx: int, val: float, cov: float) -> int:
        idx = len(features)
        features.append(feat)
        thresholds.append(thr)
        lefts.append(l_idx)
        rights.append(r_idx)
        values.append(val)
        covers.append(cov)
        return idx

    def _build(indices: NDArray[np.int64], depth: int) -> int:
        n_node = indices.size
        G = float(grad[indices].sum())
        H = float(hess[indices].sum())
        leaf_val = -G / (H + l2_reg) if (H + l2_reg) > 0 else 0.0
        cov = float(n_node)

        if depth >= max_depth or n_node < 2 * min_samples_leaf:
            return _add_node(-1, 0.0, -1, -1, leaf_val, cov)

        parent_score = (G * G) / (H + l2_reg)
        best_gain = min_gain
        best_feat = -1
        best_thr = 0.0

        for j in range(n_features):
            xj = X[indices, j]
            uniq = np.unique(xj)
            if uniq.size <= 1:
                continue
            if uniq.size - 1 > max_thresholds:
                qs = np.linspace(0.0, 1.0, max_thresholds + 2)[1:-1]
                cand_thrs = np.unique(np.quantile(xj, qs))
            else:
                cand_thrs = 0.5 * (uniq[:-1] + uniq[1:])

            order = np.argsort(xj, kind="mergesort")
            x_sorted = xj[order]
            g_sorted = grad[indices[order]]
            h_sorted = hess[indices[order]]
            g_cum = np.cumsum(g_sorted)
            h_cum = np.cumsum(h_sorted)

            split_pos = np.searchsorted(x_sorted, cand_thrs, side="right")
            valid = (split_pos >= min_samples_leaf) & (n_node - split_pos >= min_samples_leaf)
            if not np.any(valid):
                continue

            pos_v = split_pos[valid]
            thrs_v = cand_thrs[valid]
            gl = g_cum[pos_v - 1]
            hl = h_cum[pos_v - 1]
            gr = G - gl
            hr = H - hl

            gains = 0.5 * ((gl * gl) / (hl + l2_reg) + (gr * gr) / (hr + l2_reg) - parent_score)
            idx_max = int(np.argmax(gains))
            if float(gains[idx_max]) > best_gain:
                best_gain = float(gains[idx_max])
                best_feat = j
                best_thr = float(thrs_v[idx_max])

        if best_feat == -1:
            return _add_node(-1, 0.0, -1, -1, leaf_val, cov)

        node_idx = _add_node(best_feat, best_thr, -1, -1, 0.0, cov)
        mask_left = X[indices, best_feat] <= best_thr
        left_child = _build(indices[mask_left], depth + 1)
        right_child = _build(indices[~mask_left], depth + 1)
        lefts[node_idx] = left_child
        rights[node_idx] = right_child
        return node_idx

    _build(np.arange(X.shape[0], dtype=np.int64), depth=0)
    return _TreeArrays(
        feature=np.asarray(features, dtype=np.int64),
        threshold=np.asarray(thresholds, dtype=np.float64),
        left=np.asarray(lefts, dtype=np.int64),
        right=np.asarray(rights, dtype=np.int64),
        value=np.asarray(values, dtype=np.float64),
        cover=np.asarray(covers, dtype=np.float64),
    )


def _resolve_max_features(n_features: int, max_features: Optional[Union[int, str]]) -> int:
    if max_features is None or max_features == "sqrt":
        return max(1, int(np.sqrt(n_features)))
    if max_features == "log2":
        return max(1, int(np.log2(max(2, n_features))))
    if max_features == "all":
        return n_features
    return max(1, min(int(max_features), n_features))


def _build_gini_classification_tree(
    X: NDArray[np.float64],
    y: NDArray[np.float64],
    sample_weight: NDArray[np.float64],
    rng: np.random.Generator,
    max_depth: int = 5,
    min_samples_leaf: int = 5,
    max_features: Optional[Union[int, str]] = None,
    max_thresholds: int = 36,
) -> Tuple[_TreeArrays, NDArray[np.float64]]:
    """Entrena un árbol CART clasificador (impureza de Gini) y acumula reducciones ponderadas por variable."""
    features: List[int] = []
    thresholds: List[float] = []
    lefts: List[int] = []
    rights: List[int] = []
    values: List[float] = []
    covers: List[float] = []

    n_total, n_features = X.shape
    total_w = float(sample_weight.sum()) or 1.0
    m_try = _resolve_max_features(n_features, max_features)
    gini_decrease = np.zeros(n_features, dtype=float)

    def _add_node(feat: int, thr: float, l_idx: int, r_idx: int, val: float, cov: float) -> int:
        idx = len(features)
        features.append(feat)
        thresholds.append(thr)
        lefts.append(l_idx)
        rights.append(r_idx)
        values.append(val)
        covers.append(cov)
        return idx

    def _build(indices: NDArray[np.int64], depth: int) -> int:
        n_node = indices.size
        w_node = sample_weight[indices]
        w_sum = float(w_node.sum())
        w_pos = float(np.sum(w_node * y[indices]))
        p_pos = w_pos / w_sum if w_sum > 0 else 0.0
        gini_parent = 2.0 * p_pos * (1.0 - p_pos)
        cov = float(n_node)

        if depth >= max_depth or n_node < 2 * min_samples_leaf or gini_parent <= 1e-10:
            return _add_node(-1, 0.0, -1, -1, p_pos, cov)

        cand_feats = rng.choice(n_features, size=m_try, replace=False)
        best_gain = 1e-9
        best_feat = -1
        best_thr = 0.0

        for j in cand_feats:
            xj = X[indices, j]
            uniq = np.unique(xj)
            if uniq.size <= 1:
                continue
            if uniq.size - 1 > max_thresholds:
                qs = np.linspace(0.0, 1.0, max_thresholds + 2)[1:-1]
                cand_thrs = np.unique(np.quantile(xj, qs))
            else:
                cand_thrs = 0.5 * (uniq[:-1] + uniq[1:])

            order = np.argsort(xj, kind="mergesort")
            x_sorted = xj[order]
            w_sorted = w_node[order]
            wp_sorted = w_sorted * y[indices[order]]
            w_cum = np.cumsum(w_sorted)
            wp_cum = np.cumsum(wp_sorted)

            split_pos = np.searchsorted(x_sorted, cand_thrs, side="right")
            valid = (split_pos >= min_samples_leaf) & (n_node - split_pos >= min_samples_leaf)
            if not np.any(valid):
                continue

            pos_v = split_pos[valid]
            thrs_v = cand_thrs[valid]
            wl = w_cum[pos_v - 1]
            wr = w_sum - wl
            wpl = wp_cum[pos_v - 1]
            wpr = w_pos - wpl

            pl = np.where(wl > 0, wpl / wl, 0.0)
            pr = np.where(wr > 0, wpr / wr, 0.0)
            gl = 2.0 * pl * (1.0 - pl)
            gr = 2.0 * pr * (1.0 - pr)
            weighted_child = (wl * gl + wr * gr) / w_sum
            gains = (w_sum / total_w) * (gini_parent - weighted_child)

            idx_max = int(np.argmax(gains))
            if float(gains[idx_max]) > best_gain:
                best_gain = float(gains[idx_max])
                best_feat = int(j)
                best_thr = float(thrs_v[idx_max])

        if best_feat == -1:
            return _add_node(-1, 0.0, -1, -1, p_pos, cov)

        gini_decrease[best_feat] += best_gain
        node_idx = _add_node(best_feat, best_thr, -1, -1, 0.0, cov)
        mask_left = X[indices, best_feat] <= best_thr
        lefts[node_idx] = _build(indices[mask_left], depth + 1)
        rights[node_idx] = _build(indices[~mask_left], depth + 1)
        return node_idx

    _build(np.arange(n_total, dtype=np.int64), depth=0)
    tree = _TreeArrays(
        feature=np.asarray(features, dtype=np.int64),
        threshold=np.asarray(thresholds, dtype=np.float64),
        left=np.asarray(lefts, dtype=np.int64),
        right=np.asarray(rights, dtype=np.int64),
        value=np.asarray(values, dtype=np.float64),
        cover=np.asarray(covers, dtype=np.float64),
    )
    return tree, gini_decrease


def _predict_tree(tree: _TreeArrays, X: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evalúa un árbol binario sobre todas las filas de ``X``."""
    n = X.shape[0]
    out = np.empty(n, dtype=float)
    feat = tree.feature
    thr = tree.threshold
    left = tree.left
    right = tree.right
    val = tree.value
    for i in range(n):
        node = 0
        while feat[node] != -1:
            node = int(left[node]) if X[i, feat[node]] <= thr[node] else int(right[node])
        out[i] = val[node]
    return out


def _tree_expected_value(tree: _TreeArrays) -> float:
    """Calcula el valor esperado del árbol bajo la distribución empírica de entrenamiento."""
    root_cover = float(tree.cover[0])
    if root_cover <= 0.0:
        return 0.0
    leaf_mask = tree.feature == -1
    return float(np.sum(tree.value[leaf_mask] * tree.cover[leaf_mask]) / root_cover)


def _tree_shap_single(tree: _TreeArrays, x_row: NDArray[np.float64], n_features: int) -> NDArray[np.float64]:
    """Algoritmo 2 de TreeSHAP exacto (Lundberg et al., 2020) para un árbol y una muestra."""
    phi = np.zeros(n_features, dtype=float)

    def _extend(
        path: List[Tuple[int, float, float, float]], pz: float, po: float, pi: int
    ) -> List[Tuple[int, float, float, float]]:
        L = len(path)
        new_path = [(d, z, o, w) for (d, z, o, w) in path]
        new_path.append((pi, pz, po, 1.0 if L == 0 else 0.0))
        for i in range(L - 1, -1, -1):
            di, zi, oi, wi = new_path[i]
            dn, zn, on, wn = new_path[i + 1]
            new_path[i + 1] = (dn, zn, on, wn + po * wi * (i + 1) / (L + 1))
            new_path[i] = (di, zi, oi, pz * wi * (L - i) / (L + 1))
        return new_path

    def _unwind(path: List[Tuple[int, float, float, float]], idx: int) -> List[Tuple[int, float, float, float]]:
        L = len(path) - 1
        _, pz, po, _ = path[idx]
        out: List[Tuple[int, float, float, float]] = [
            (path[k][0], path[k][1], path[k][2], path[k][3]) for k in range(L)
        ]
        n = path[L][3]
        if po != 0.0:
            for i in range(L - 1, -1, -1):
                t = out[i][3]
                new_w = n * (L + 1) / ((i + 1) * po)
                out[i] = (out[i][0], out[i][1], out[i][2], new_w)
                n = t - new_w * pz * (L - i) / (L + 1)
        else:
            for i in range(L - 1, -1, -1):
                new_w = (out[i][3] * (L + 1)) / (pz * (L - i))
                out[i] = (out[i][0], out[i][1], out[i][2], new_w)
        for i in range(idx, L):
            out[i] = (path[i + 1][0], path[i + 1][1], path[i + 1][2], out[i][3])
        return out

    def _unwound_sum(path: List[Tuple[int, float, float, float]], idx: int) -> float:
        L = len(path) - 1
        _, pz, po, _ = path[idx]
        total = 0.0
        n = path[L][3]
        if po != 0.0:
            for i in range(L - 1, -1, -1):
                t = n * (L + 1) / ((i + 1) * po)
                total += t
                n = path[i][3] - t * pz * (L - i) / (L + 1)
        else:
            for i in range(L - 1, -1, -1):
                total += (path[i][3] * (L + 1)) / (pz * (L - i))
        return total

    def _recurse(
        node: int,
        path: List[Tuple[int, float, float, float]],
        pz: float,
        po: float,
        pi: int,
    ) -> None:
        m = _extend(path, pz, po, pi)
        if tree.feature[node] == -1:
            v = float(tree.value[node])
            for i in range(1, len(m)):
                w_sum = _unwound_sum(m, i)
                phi[m[i][0]] += w_sum * (m[i][2] - m[i][1]) * v
            return

        feat_j = int(tree.feature[node])
        hot = int(tree.left[node]) if x_row[feat_j] <= tree.threshold[node] else int(tree.right[node])
        cold = int(tree.right[node]) if hot == int(tree.left[node]) else int(tree.left[node])

        iz, io = 1.0, 1.0
        prev_idx = next((k for k in range(1, len(m)) if m[k][0] == feat_j), -1)
        if prev_idx != -1:
            iz = m[prev_idx][1]
            io = m[prev_idx][2]
            m = _unwind(m, prev_idx)

        parent_cov = float(tree.cover[node])
        _recurse(hot, m, iz * float(tree.cover[hot]) / parent_cov, io, feat_j)
        _recurse(cold, m, iz * float(tree.cover[cold]) / parent_cov, 0.0, feat_j)

    _recurse(0, [], 1.0, 1.0, -1)
    return phi


def exact_tree_shap(
    trees: Sequence[_TreeArrays],
    X: NDArray[np.float64],
    learning_rate: float,
    base_score: float,
) -> Tuple[NDArray[np.float64], float]:
    """Calcula valores TreeSHAP exactos para un ensamble aditivo ``F(x) = base + lr * sum T_m(x)``."""
    n_samples, n_features = X.shape
    shap_vals = np.zeros((n_samples, n_features), dtype=float)
    expected = float(base_score)
    for tree in trees:
        expected += learning_rate * _tree_expected_value(tree)
        for i in range(n_samples):
            shap_vals[i] += learning_rate * _tree_shap_single(tree, X[i], n_features)
    return shap_vals, expected


# ---------------------------------------------------------------------------
# Carga y Atribución Global SHAP (GBDT) + Gini (Random Forest) del CSV UCI
# ---------------------------------------------------------------------------


def load_uci_cervical_dataset(path: PathLike = DEFAULT_UCI_CSV) -> pd.DataFrame:
    """Carga ``risk_factors_cervical_cancer.csv`` convirtiendo ``?`` en ``NaN`` numéricos."""
    df = pd.read_csv(path, na_values=["?", " ? ", "NA", ""])
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _stratified_train_test_split(
    y: NDArray[np.float64], test_size: float = 0.25, seed: int = 42
) -> Tuple[NDArray[np.int64], NDArray[np.int64]]:
    """División estratificada determinista por clase binaria (sin dependencias externas)."""
    rng = np.random.default_rng(seed)
    train_idx: List[np.ndarray] = []
    test_idx: List[np.ndarray] = []
    for cls in (0, 1):
        idx = np.where(y == cls)[0].copy()
        rng.shuffle(idx)
        n_test = max(1, int(round(idx.size * test_size)))
        test_idx.append(idx[:n_test])
        train_idx.append(idx[n_test:])
    return np.concatenate(train_idx), np.concatenate(test_idx)


def _roc_auc_score(y_true: NDArray[np.float64], y_score: NDArray[np.float64]) -> float:
    """Calcula el área bajo la curva ROC (Mann-Whitney U exacto con empates)."""
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(y_score.size, dtype=float)
    i = 0
    while i < y_score.size:
        j = i
        while j + 1 < y_score.size and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(ranks[pos].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


@dataclass(frozen=True)
class GlobalSHAPReport:
    """Resumen de atribución global TreeSHAP (GBDT) y Gini (Random Forest) sobre UCI."""

    ranking: pd.DataFrame
    target_col: str
    n_train: int
    n_test: int
    n_features: int
    roc_auc_test: float
    rf_roc_auc_test: float
    base_value_log_odds: float
    max_efficiency_error: float


def compute_global_shap_ranking(
    df: pd.DataFrame,
    target_col: str = "Biopsy",
    test_size: float = 0.25,
    n_estimators: int = 55,
    rf_estimators: int = 80,
    rf_max_depth: int = 6,
    rf_min_samples_leaf: int = 5,
    rf_max_features: Union[int, str] = "sqrt",
    learning_rate: float = 0.08,
    max_depth: int = 3,
    min_samples_leaf: int = 12,
    l2_reg: float = 3.0,
    seed: int = 42,
) -> GlobalSHAPReport:
    """Calcula atribución global TreeSHAP (GBDT) e importancia Gini (Random Forest) hacia ``target_col``.

    Buenas prácticas aplicadas:
    - Excluye las 4 columnas diagnósticas objetivo (``Hinselmann``, ``Schiller``, ``Citology``,
      ``Biopsy``) del conjunto de predictores para evitar fuga de objetivo.
    - Realiza división estratificada entrenamiento/prueba **antes** de ajustar la imputación
      por mediana (ajustada solo en entrenamiento).
    - Entrena tanto GBDT (log-odds + TreeSHAP exacto) como Random Forest (impureza de Gini)
      sobre exactamente el mismo split y preprocesamiento.
    """
    if target_col not in df.columns:
        raise KeyError(f"Columna objetivo '{target_col}' no encontrada.")

    valid_target = df[target_col].notna()
    clean_df = df.loc[valid_target].reset_index(drop=True)
    y = clean_df[target_col].to_numpy(dtype=float)

    feature_cols = [c for c in clean_df.columns if c not in TARGET_COLUMNS]
    usable_cols: List[str] = []
    missing_pct: Dict[str, float] = {}
    for c in feature_cols:
        miss = float(clean_df[c].isna().mean() * 100.0)
        if miss < 90.0 and clean_df[c].nunique(dropna=True) > 1:
            usable_cols.append(c)
            missing_pct[c] = miss

    train_idx, test_idx = _stratified_train_test_split(y, test_size=test_size, seed=seed)

    X_train_df = clean_df.loc[train_idx, usable_cols].copy()
    X_test_df = clean_df.loc[test_idx, usable_cols].copy()
    y_train, y_test = y[train_idx], y[test_idx]

    # Imputación estricta ajustada únicamente en entrenamiento
    medians = X_train_df.median(numeric_only=True).fillna(0.0)
    X_train = X_train_df.fillna(medians).to_numpy(dtype=float)
    X_test = X_test_df.fillna(medians).to_numpy(dtype=float)

    # 1) GBDT de segundo orden + TreeSHAP exacto
    pos_rate = float(np.clip(y_train.mean(), 1e-4, 1.0 - 1e-4))
    scale_pos = float(np.sqrt((1.0 - pos_rate) / pos_rate))
    sample_w = np.where(y_train == 1.0, scale_pos, 1.0)

    p0 = float(np.clip(np.average(y_train, weights=sample_w), 1e-4, 1.0 - 1e-4))
    base_score = float(np.log(p0 / (1.0 - p0)))
    f_train = np.full(X_train.shape[0], base_score, dtype=float)
    f_test = np.full(X_test.shape[0], base_score, dtype=float)

    trees: List[_TreeArrays] = []
    for _ in range(n_estimators):
        prob = 1.0 / (1.0 + np.exp(-np.clip(f_train, -30.0, 30.0)))
        grad = sample_w * (prob - y_train)
        hess = sample_w * np.maximum(prob * (1.0 - prob), 1e-6)
        tree = _build_second_order_tree(
            X_train,
            grad,
            hess,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_reg=l2_reg,
        )
        trees.append(tree)
        f_train += learning_rate * _predict_tree(tree, X_train)
        f_test += learning_rate * _predict_tree(tree, X_test)

    prob_test = 1.0 / (1.0 + np.exp(-np.clip(f_test, -30.0, 30.0)))
    auc_test = _roc_auc_score(y_test, prob_test)

    shap_test, expected_val = exact_tree_shap(trees, X_test, learning_rate=learning_rate, base_score=base_score)
    efficiency_err = float(np.max(np.abs((expected_val + shap_test.sum(axis=1)) - f_test)))

    mean_abs = np.mean(np.abs(shap_test), axis=0)
    total_abs = float(mean_abs.sum()) or 1.0

    # 2) Random Forest Clasificador (Reducción Media de Impureza de Gini)
    rng_rf = np.random.default_rng(seed)
    n_tr = X_train.shape[0]
    gini_accum = np.zeros(len(usable_cols), dtype=float)
    rf_prob_test = np.zeros(X_test.shape[0], dtype=float)
    for _ in range(rf_estimators):
        boot_idx = rng_rf.integers(0, n_tr, size=n_tr)
        rf_tree, dec = _build_gini_classification_tree(
            X_train[boot_idx],
            y_train[boot_idx],
            sample_w[boot_idx],
            rng=rng_rf,
            max_depth=rf_max_depth,
            min_samples_leaf=rf_min_samples_leaf,
            max_features=rf_max_features,
        )
        gini_accum += dec
        rf_prob_test += _predict_tree(rf_tree, X_test)
    rf_prob_test /= float(rf_estimators)
    rf_auc_test = _roc_auc_score(y_test, rf_prob_test)
    gini_sum = float(gini_accum.sum()) or 1.0
    rf_gini_norm = gini_accum / gini_sum

    ranking = pd.DataFrame(
        {
            "feature": usable_cols,
            "mean_abs_shap": mean_abs,
            "share_pct": (mean_abs / total_abs) * 100.0,
            "rf_gini_importance": rf_gini_norm,
            "missing_pct": [missing_pct[c] for c in usable_cols],
        }
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    ranking["rf_rank"] = ranking["rf_gini_importance"].rank(ascending=False, method="min").astype(int)

    return GlobalSHAPReport(
        ranking=ranking,
        target_col=target_col,
        n_train=int(X_train.shape[0]),
        n_test=int(X_test.shape[0]),
        n_features=len(usable_cols),
        roc_auc_test=float(auc_test),
        rf_roc_auc_test=float(rf_auc_test),
        base_value_log_odds=float(expected_val),
        max_efficiency_error=efficiency_err,
    )


# ---------------------------------------------------------------------------
# Modelos no lineales bivariados: SHAP (GBRT 1D) y Random Forest Regressor (RF 1D)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SHAPRegressorResult:
    """Ajuste no lineal de Gradient Boosted Trees con atribución TreeSHAP exacta."""

    method: str
    trees: Tuple[_TreeArrays, ...]
    learning_rate: float
    base_score: float
    expected_value: float
    effective_slope: float
    effective_intercept: float
    n_estimators: int
    max_depth: int

    def predict(self, x: ArrayLike) -> NDArray[np.float64]:
        x_arr = np.asarray(x, dtype=float).ravel()
        X_mat = x_arr[:, None]
        pred = np.full(x_arr.size, self.base_score, dtype=float)
        for tree in self.trees:
            pred += self.learning_rate * _predict_tree(tree, X_mat)
        return pred

    def shap_values(self, x: ArrayLike) -> NDArray[np.float64]:
        """Valores TreeSHAP exactos phi_X(x_i) = f(x_i) - E[f(X_train)]."""
        x_arr = np.asarray(x, dtype=float).ravel()
        shap_mat, _ = exact_tree_shap(
            self.trees, x_arr[:, None], learning_rate=self.learning_rate, base_score=self.base_score
        )
        return shap_mat[:, 0]


@dataclass(frozen=True)
class RFRegressorResult:
    """Ajuste no lineal de Random Forest Regressor (bagging de árboles CART) con TreeSHAP exacto."""

    method: str
    trees: Tuple[_TreeArrays, ...]
    expected_value: float
    effective_slope: float
    effective_intercept: float
    n_estimators: int
    max_depth: int

    def predict(self, x: ArrayLike) -> NDArray[np.float64]:
        x_arr = np.asarray(x, dtype=float).ravel()
        X_mat = x_arr[:, None]
        acc = np.zeros(x_arr.size, dtype=float)
        for tree in self.trees:
            acc += _predict_tree(tree, X_mat)
        return acc / float(len(self.trees))

    def shap_values(self, x: ArrayLike) -> NDArray[np.float64]:
        """Valores TreeSHAP exactos del bosque (promedio aditivo sobre los B árboles)."""
        x_arr = np.asarray(x, dtype=float).ravel()
        shap_mat, _ = exact_tree_shap(
            self.trees, x_arr[:, None], learning_rate=1.0 / float(len(self.trees)), base_score=0.0
        )
        return shap_mat[:, 0]


def fit_shap_regressor(
    x: ArrayLike,
    y: ArrayLike,
    n_estimators: int = 75,
    learning_rate: float = 0.06,
    max_depth: int = 3,
    min_samples_leaf: int = 15,
    l2_reg: float = 3.0,
) -> SHAPRegressorResult:
    """Ajusta un modelo GBRT regularizado de ``Y`` sobre ``X`` con atribución TreeSHAP exacta."""
    x_arr, y_arr = validate_inputs(x, y)
    X_mat = x_arr[:, None]
    base_score = float(y_arr.mean())
    f_curr = np.full(x_arr.size, base_score, dtype=float)
    hess = np.ones(x_arr.size, dtype=float)

    eff_leaf = max(3, min(min_samples_leaf, x_arr.size // 6))
    trees: List[_TreeArrays] = []
    for _ in range(n_estimators):
        grad = f_curr - y_arr
        tree = _build_second_order_tree(
            X_mat,
            grad,
            hess,
            max_depth=max_depth,
            min_samples_leaf=eff_leaf,
            l2_reg=l2_reg,
        )
        trees.append(tree)
        f_curr += learning_rate * _predict_tree(tree, X_mat)

    _, expected_val = exact_tree_shap(trees, X_mat[:1], learning_rate=learning_rate, base_score=base_score)

    cov_xf = float(np.cov(x_arr, f_curr, ddof=1)[0, 1])
    var_x = float(np.var(x_arr, ddof=1))
    eff_slope = cov_xf / var_x if var_x > 1e-12 else 0.0
    eff_intercept = float(f_curr.mean() - eff_slope * x_arr.mean())

    return SHAPRegressorResult(
        method="SHAP",
        trees=tuple(trees),
        learning_rate=learning_rate,
        base_score=base_score,
        expected_value=float(expected_val),
        effective_slope=float(eff_slope),
        effective_intercept=float(eff_intercept),
        n_estimators=n_estimators,
        max_depth=max_depth,
    )


def fit_rf_regressor(
    x: ArrayLike,
    y: ArrayLike,
    n_estimators: int = 60,
    max_depth: int = 4,
    min_samples_leaf: int = 12,
    seed: int = 42,
) -> RFRegressorResult:
    """Ajusta un Random Forest Regressor (bagging de árboles CART MSE) con TreeSHAP exacto."""
    x_arr, y_arr = validate_inputs(x, y)
    n = x_arr.size
    X_mat = x_arr[:, None]
    rng = np.random.default_rng(seed)
    eff_leaf = max(3, min(min_samples_leaf, n // 6))
    ones = np.ones(n, dtype=float)

    trees: List[_TreeArrays] = []
    pred_acc = np.zeros(n, dtype=float)
    for _ in range(n_estimators):
        boot_idx = rng.integers(0, n, size=n)
        # Con grad = -y, hess = 1, l2_reg = 0 -> hoja = mean(y) y ganancia = reducción exacta de SSE
        tree = _build_second_order_tree(
            X_mat[boot_idx],
            -y_arr[boot_idx],
            ones,
            max_depth=max_depth,
            min_samples_leaf=eff_leaf,
            l2_reg=0.0,
        )
        trees.append(tree)
        pred_acc += _predict_tree(tree, X_mat)

    f_rf = pred_acc / float(n_estimators)
    _, expected_val = exact_tree_shap(trees, X_mat[:1], learning_rate=1.0 / float(n_estimators), base_score=0.0)

    cov_xf = float(np.cov(x_arr, f_rf, ddof=1)[0, 1])
    var_x = float(np.var(x_arr, ddof=1))
    eff_slope = cov_xf / var_x if var_x > 1e-12 else 0.0
    eff_intercept = float(f_rf.mean() - eff_slope * x_arr.mean())

    return RFRegressorResult(
        method="RF",
        trees=tuple(trees),
        expected_value=float(expected_val),
        effective_slope=float(eff_slope),
        effective_intercept=float(eff_intercept),
        n_estimators=n_estimators,
        max_depth=max_depth,
    )


def linear_shap_values(x: ArrayLike, result: RegressionResult) -> NDArray[np.float64]:
    """Atribución LinearSHAP exacta: ``phi_X(x_i) = slope * (x_i - X_bar)``."""
    x_arr = np.asarray(x, dtype=float).ravel()
    return result.slope * (x_arr - float(x_arr.mean()))


def _cross_validate_single_ml(
    x: ArrayLike,
    y: ArrayLike,
    ml_method: str,
    eta: float = 1.0,
    n_folds: int = 5,
    seed: int = 42,
    ml_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, float]]:
    """Validación cruzada k-fold estricta para SLR, GOR2, GOR1 y un modelo ML ('SHAP' o 'RF')."""
    if ml_method not in {"SHAP", "RF"}:
        raise ValueError(f"ml_method debe ser 'SHAP' o 'RF' (recibido: {ml_method}).")
    x_arr, y_arr = validate_inputs(x, y)
    n = x_arr.size
    k = max(2, min(n_folds, n // 3))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    params = dict(ml_params or {})

    methods = (*METHODS, ml_method)
    oof_preds: Dict[str, NDArray[np.float64]] = {m: np.empty(n, dtype=float) for m in methods}

    for fold_idx in range(k):
        val_idx = folds[fold_idx]
        tr_idx = np.concatenate([folds[j] for j in range(k) if j != fold_idx])
        x_tr, y_tr = x_arr[tr_idx], y_arr[tr_idx]
        x_val = x_arr[val_idx]

        lin_fits = fit_all(x_tr, y_tr, eta=eta)
        for m in METHODS:
            oof_preds[m][val_idx] = lin_fits[m].predict(x_val)

        if ml_method == "SHAP":
            ml_fit = fit_shap_regressor(x_tr, y_tr, **params)
        else:
            rf_p = {k_p: v_p for k_p, v_p in params.items() if k_p != "seed"}
            ml_fit = fit_rf_regressor(x_tr, y_tr, seed=seed + fold_idx, **rf_p)
        oof_preds[ml_method][val_idx] = ml_fit.predict(x_val)

    ss_tot = float(np.sum((y_arr - y_arr.mean()) ** 2))
    out: Dict[str, Dict[str, float]] = {}
    for m in methods:
        resid = y_arr - oof_preds[m]
        out[m] = {
            "CV_RMSE": float(np.sqrt(np.mean(resid**2))),
            "CV_MAE": float(np.mean(np.abs(resid))),
            "CV_R2": float(1.0 - np.sum(resid**2) / ss_tot) if ss_tot > 0 else float("nan"),
        }
    return out


def cross_validate_four_models(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    n_folds: int = 5,
    seed: int = 42,
    shap_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, float]]:
    """Validación cruzada k-fold para SLR, GOR2, GOR1 y SHAP (GBRT)."""
    return _cross_validate_single_ml(
        x, y, ml_method="SHAP", eta=eta, n_folds=n_folds, seed=seed, ml_params=shap_params
    )


def cross_validate_rf_models(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    n_folds: int = 5,
    seed: int = 42,
    rf_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, float]]:
    """Validación cruzada k-fold para SLR, GOR2, GOR1 y RF (Random Forest)."""
    return _cross_validate_single_ml(
        x, y, ml_method="RF", eta=eta, n_folds=n_folds, seed=seed, ml_params=rf_params
    )


def _build_four_model_table(
    x_arr: NDArray[np.float64],
    y_arr: NDArray[np.float64],
    lin_fits: Dict[str, RegressionResult],
    ml_name: str,
    ml_fit: Union[SHAPRegressorResult, RFRegressorResult],
    cv_metrics: Dict[str, Dict[str, float]],
    eta: float,
) -> pd.DataFrame:
    ss_tot = float(np.sum((y_arr - y_arr.mean()) ** 2))
    rows: List[Dict[str, Any]] = []
    for name in METHODS:
        res = lin_fits[name]
        m = regression_metrics(x_arr, y_arr, res)
        phi = linear_shap_values(x_arr, res)
        rows.append(
            {
                "method": name,
                "eta": float(eta),
                **m,
                **cv_metrics[name],
                "mean_abs_SHAP": float(np.mean(np.abs(phi))),
            }
        )

    y_hat = ml_fit.predict(x_arr)
    resid = y_arr - y_hat
    r_xy = float(np.corrcoef(y_arr, y_hat)[0, 1]) if np.std(y_hat) > 0 else float("nan")
    phi_ml = ml_fit.shap_values(x_arr)
    rows.append(
        {
            "method": ml_name,
            "eta": float(eta),
            "slope": ml_fit.effective_slope,
            "intercept": ml_fit.effective_intercept,
            "RMSE": float(np.sqrt(np.mean(resid**2))),
            "MAE": float(np.mean(np.abs(resid))),
            "R_xy": r_xy,
            "R2": float(1.0 - np.sum(resid**2) / ss_tot) if ss_tot > 0 else float("nan"),
            **cv_metrics[ml_name],
            "mean_abs_SHAP": float(np.mean(np.abs(phi_ml))),
        }
    )
    return pd.DataFrame(rows).set_index("method")


def compare_with_shap(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    cv_folds: int = 5,
    seed: int = 42,
    linear_results: Optional[Dict[str, RegressionResult]] = None,
    shap_result: Optional[SHAPRegressorResult] = None,
    shap_params: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, RegressionResult], SHAPRegressorResult]:
    """Compara SLR, GOR2, GOR1 y SHAP (GBRT) con métricas in-sample, CV k-fold y atribución SHAP."""
    x_arr, y_arr = validate_inputs(x, y)
    lin_fits = linear_results if linear_results is not None else fit_all(x_arr, y_arr, eta=eta)
    shap_fit = shap_result if shap_result is not None else fit_shap_regressor(x_arr, y_arr, **(shap_params or {}))
    cv_metrics = cross_validate_four_models(
        x_arr, y_arr, eta=eta, n_folds=cv_folds, seed=seed, shap_params=shap_params
    )
    df = _build_four_model_table(x_arr, y_arr, lin_fits, "SHAP", shap_fit, cv_metrics, eta)
    return df, lin_fits, shap_fit


def compare_with_rf(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    cv_folds: int = 5,
    seed: int = 42,
    linear_results: Optional[Dict[str, RegressionResult]] = None,
    rf_result: Optional[RFRegressorResult] = None,
    rf_params: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, RegressionResult], RFRegressorResult]:
    """Compara SLR, GOR2, GOR1 y RF (Random Forest) con métricas in-sample, CV k-fold y atribución TreeSHAP."""
    x_arr, y_arr = validate_inputs(x, y)
    lin_fits = linear_results if linear_results is not None else fit_all(x_arr, y_arr, eta=eta)
    rf_p = {k: v for k, v in (rf_params or {}).items() if k != "seed"}
    rf_fit = rf_result if rf_result is not None else fit_rf_regressor(x_arr, y_arr, seed=seed, **rf_p)
    cv_metrics = cross_validate_rf_models(
        x_arr, y_arr, eta=eta, n_folds=cv_folds, seed=seed, rf_params=rf_p
    )
    df = _build_four_model_table(x_arr, y_arr, lin_fits, "RF", rf_fit, cv_metrics, eta)
    return df, lin_fits, rf_fit


def eta_sensitivity_with_shap(
    x: ArrayLike,
    y: ArrayLike,
    etas: Sequence[float] = (0.5, 1.0, 2.0),
    cv_folds: int = 5,
    seed: int = 42,
    shap_params: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Evalúa sensibilidad a ``eta`` comparando SLR, GOR2, GOR1 y SHAP (GBRT)."""
    x_arr, y_arr = validate_inputs(x, y)
    shap_fit = fit_shap_regressor(x_arr, y_arr, **(shap_params or {}))
    frames = []
    for e in etas:
        df_e, _, _ = compare_with_shap(
            x_arr, y_arr, eta=float(e), cv_folds=cv_folds, seed=seed, shap_result=shap_fit, shap_params=shap_params
        )
        frames.append(df_e.reset_index())
    return pd.concat(frames, ignore_index=True).set_index(["eta", "method"])


def eta_sensitivity_with_rf(
    x: ArrayLike,
    y: ArrayLike,
    etas: Sequence[float] = (0.5, 1.0, 2.0),
    cv_folds: int = 5,
    seed: int = 42,
    rf_params: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Evalúa sensibilidad a ``eta`` comparando SLR, GOR2, GOR1 y RF (Random Forest)."""
    x_arr, y_arr = validate_inputs(x, y)
    rf_p = {k: v for k, v in (rf_params or {}).items() if k != "seed"}
    rf_fit = fit_rf_regressor(x_arr, y_arr, seed=seed, **rf_p)
    frames = []
    for e in etas:
        df_e, _, _ = compare_with_rf(
            x_arr, y_arr, eta=float(e), cv_folds=cv_folds, seed=seed, rf_result=rf_fit, rf_params=rf_p
        )
        frames.append(df_e.reset_index())
    return pd.concat(frames, ignore_index=True).set_index(["eta", "method"])


def _bootstrap_four_models(
    x: ArrayLike,
    y: ArrayLike,
    ml_method: str,
    eta: float = 1.0,
    n_boot: int = 200,
    ci: float = 0.95,
    seed: int = 42,
    ml_params: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    x_arr, y_arr = validate_inputs(x, y)
    rng = np.random.default_rng(seed)
    n = x_arr.size
    methods = (*METHODS, ml_method)
    draws: Dict[str, List[Tuple[float, float, float]]] = {m: [] for m in methods}
    params = dict(ml_params or {})

    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        xb, yb = x_arr[idx], y_arr[idx]
        try:
            lin = fit_all(xb, yb, eta=eta)
        except ValueError:
            continue
        for m in METHODS:
            pred = lin[m].predict(xb)
            rmse = float(np.sqrt(np.mean((yb - pred) ** 2)))
            m_shap = float(np.mean(np.abs(linear_shap_values(xb, lin[m]))))
            draws[m].append((lin[m].slope, rmse, m_shap))

        if ml_method == "SHAP":
            s_p = {
                "n_estimators": min(int(params.get("n_estimators", 35)), 45),
                "learning_rate": float(params.get("learning_rate", 0.08)),
                "max_depth": int(params.get("max_depth", 3)),
                "min_samples_leaf": int(params.get("min_samples_leaf", 15)),
                "l2_reg": float(params.get("l2_reg", 3.0)),
            }
            mf = fit_shap_regressor(xb, yb, **s_p)
        else:
            r_p = {
                "n_estimators": min(int(params.get("n_estimators", 30)), 40),
                "max_depth": int(params.get("max_depth", 4)),
                "min_samples_leaf": int(params.get("min_samples_leaf", 12)),
            }
            mf = fit_rf_regressor(xb, yb, seed=seed + b, **r_p)
        pred_m = mf.predict(xb)
        draws[ml_method].append(
            (
                mf.effective_slope,
                float(np.sqrt(np.mean((yb - pred_m) ** 2))),
                float(np.mean(np.abs(pred_m - float(pred_m.mean())))),
            )
        )

    alpha = (1.0 - ci) / 2.0
    rows = []
    for m in methods:
        arr = np.asarray(draws[m], dtype=float)
        lo, hi = np.quantile(arr, [alpha, 1.0 - alpha], axis=0)
        rows.append(
            {
                "method": m,
                "slope_lo": float(lo[0]),
                "slope_hi": float(hi[0]),
                "slope_se": float(arr[:, 0].std(ddof=1)),
                "RMSE_lo": float(lo[1]),
                "RMSE_hi": float(hi[1]),
                "mean_abs_SHAP_lo": float(lo[2]),
                "mean_abs_SHAP_hi": float(hi[2]),
            }
        )
    return pd.DataFrame(rows).set_index("method")


def bootstrap_comparison_with_shap(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    n_boot: int = 200,
    ci: float = 0.95,
    seed: int = 42,
    shap_params: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Intervalos de confianza bootstrap (95 %) para SLR, GOR2, GOR1 y SHAP (GBRT)."""
    return _bootstrap_four_models(
        x, y, ml_method="SHAP", eta=eta, n_boot=n_boot, ci=ci, seed=seed, ml_params=shap_params
    )


def bootstrap_comparison_with_rf(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    n_boot: int = 200,
    ci: float = 0.95,
    seed: int = 42,
    rf_params: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Intervalos de confianza bootstrap (95 %) para SLR, GOR2, GOR1 y RF (Random Forest)."""
    return _bootstrap_four_models(
        x, y, ml_method="RF", eta=eta, n_boot=n_boot, ci=ci, seed=seed, ml_params=rf_params
    )


@dataclass(frozen=True)
class RFGOR1Result:
    """Random Forest aproximado matemáticamente a la formulación GOR1 (Das et al., 2018).

    Fórmula compuesta sobre ``X`` observado:
        ``Y_hat(X) = (1 - alpha) * f_RF*(a*X + b) + alpha * (beta0_GOR1 + beta1_GOR1 * X)``
    y su adaptación exacta a la forma recta ``Y = m*X + c`` con descomposición ortogonal:
        ``Y_hat(X) = m_RF_GOR1 * X + c_RF_GOR1 + (1 - alpha) * delta_RF*(a*X + b)``
    donde:
        ``m_RF_GOR1 = (1 - alpha) * (m_RF* * a) + alpha * m_GOR1``
        ``c_RF_GOR1 = (1 - alpha) * (m_RF* * b + c_RF*) + alpha * c_GOR1``
    y ``delta_RF*`` es el residuo no lineal de media cero y covarianza cero con ``X``.
    """

    method: str
    rf_projected: RFRegressorResult
    gor1_result: RegressionResult
    a: float
    b: float
    eta: float
    alpha: float
    x_mean: float
    expected_value: float
    effective_slope: float
    effective_intercept: float
    rf_x_slope: float = 0.0
    rf_x_intercept: float = 0.0
    rf_proj_slope: float = 0.0
    rf_proj_intercept: float = 0.0
    linear_rmse_vs_full: float = 0.0
    linear_r2_fidelity: float = 1.0

    @property
    def m(self) -> float:
        """Pendiente ``m`` de la fórmula adaptada ``Y = m*X + c``."""
        return self.effective_slope

    @property
    def c(self) -> float:
        """Intercepto ``c`` de la fórmula adaptada ``Y = m*X + c``."""
        return self.effective_intercept

    def predict(self, x: ArrayLike) -> NDArray[np.float64]:
        x_arr = np.asarray(x, dtype=float).ravel()
        x_mapped = self.a * x_arr + self.b
        y_rf_proj = self.rf_projected.predict(x_mapped)
        y_gor1 = self.gor1_result.predict(x_arr)
        return (1.0 - self.alpha) * y_rf_proj + self.alpha * y_gor1

    def predict_linear(self, x: ArrayLike) -> NDArray[np.float64]:
        """Evalúa la fórmula lineal adaptada ``Y = m*X + c`` sin el término no lineal."""
        x_arr = np.asarray(x, dtype=float).ravel()
        return self.effective_slope * x_arr + self.effective_intercept

    def nonlinear_residual(self, x: ArrayLike) -> NDArray[np.float64]:
        """Término no lineal ``(1 - alpha) * delta_RF*(a*X + b)`` ortogonal a ``Y = m*X + c``."""
        x_arr = np.asarray(x, dtype=float).ravel()
        y_rf_mapped = self.rf_projected.predict(self.a * x_arr + self.b)
        y_rf_lin = self.rf_x_slope * x_arr + self.rf_x_intercept
        return (1.0 - self.alpha) * (y_rf_mapped - y_rf_lin)

    def formula_mx_c(self, x_name: str = "X", y_name: str = "Y") -> str:
        """Devuelve la expresión textual cerrada ``Y = m·X + c``."""
        sign = "+" if self.effective_intercept >= 0 else "-"
        return f"{y_name} = {self.effective_slope:.4f}·{x_name} {sign} {abs(self.effective_intercept):.4f}"

    def shap_values(self, x: ArrayLike) -> NDArray[np.float64]:
        """Atribución SHAP exacta por linealidad: (1-alpha)*TreeSHAP(f_RF*(aX+b)) + alpha*LinearSHAP(GOR1)."""
        x_arr = np.asarray(x, dtype=float).ravel()
        x_mapped = self.a * x_arr + self.b
        phi_rf = self.rf_projected.shap_values(x_mapped)
        phi_gor1 = self.gor1_result.slope * (x_arr - self.x_mean)
        return (1.0 - self.alpha) * phi_rf + self.alpha * phi_gor1


def fit_rf_gor1(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    alpha: float = 0.5,
    n_estimators: int = 60,
    max_depth: int = 4,
    min_samples_leaf: int = 12,
    seed: int = 42,
) -> RFGOR1Result:
    """Ajusta el modelo híbrido ``RF-GOR1`` aproximando Random Forest a GOR1 (Das et al., 2018)."""
    from cervical_stats.orthogonal_regression import fit_gor1, gor1_projection

    x_arr, y_arr = validate_inputs(x, y)
    alpha_val = float(alpha)
    if not np.isfinite(alpha_val) or not (0.0 <= alpha_val <= 1.0):
        raise ValueError(f"alpha debe estar en [0, 1] (recibido: {alpha}).")

    gor1 = fit_gor1(x_arr, y_arr, eta=eta)
    a = float(gor1.extra["a"])
    b = float(gor1.extra["b"])
    gor2_slope = float(gor1.extra["gor2_slope"])
    gor2_intercept = float(gor1.extra["gor2_intercept"])

    # Coordenada proyectada libre de error (paso 1 de GOR1) y entrenamiento RF* sobre x_proj
    x_proj = gor1_projection(x_arr, y_arr, gor2_slope, gor2_intercept, eta=eta)
    rf_proj = fit_rf_regressor(
        x_proj,
        y_arr,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        seed=seed,
    )

    x_mean = float(x_arr.mean())
    y_mean = float(y_arr.mean())
    expected_val = (1.0 - alpha_val) * rf_proj.expected_value + alpha_val * y_mean

    # Linealización exacta del componente RF proyectado sobre X observado y sobre x_i = a*X + b
    y_rf_mapped = rf_proj.predict(a * x_arr + b)
    var_x = float(np.var(x_arr, ddof=1))
    rf_x_slope = float(np.cov(x_arr, y_rf_mapped, ddof=1)[0, 1] / var_x) if var_x > 1e-12 else 0.0
    rf_x_intercept = float(y_rf_mapped.mean() - rf_x_slope * x_mean)

    if abs(a) > 1e-12:
        rf_proj_slope = rf_x_slope / a
        rf_proj_intercept = rf_x_intercept - rf_proj_slope * b
    else:
        rf_proj_slope = 0.0
        rf_proj_intercept = rf_x_intercept

    # Coeficientes exactos de Y = m*X + c para RF-GOR1:
    # m = (1 - alpha) * (m_RF* * a) + alpha * m_GOR1
    # c = (1 - alpha) * (m_RF* * b + c_RF*) + alpha * c_GOR1
    eff_slope = (1.0 - alpha_val) * rf_x_slope + alpha_val * gor1.slope
    eff_intercept = (1.0 - alpha_val) * rf_x_intercept + alpha_val * gor1.intercept

    y_hat = (1.0 - alpha_val) * y_rf_mapped + alpha_val * gor1.predict(x_arr)
    y_lin = eff_slope * x_arr + eff_intercept
    nl_diff = y_hat - y_lin
    linear_rmse_vs_full = float(np.sqrt(np.mean(nl_diff**2)))
    ss_hat = float(np.sum((y_hat - y_hat.mean()) ** 2))
    linear_r2_fidelity = float(1.0 - np.sum(nl_diff**2) / ss_hat) if ss_hat > 1e-12 else 1.0

    return RFGOR1Result(
        method="RF-GOR1",
        rf_projected=rf_proj,
        gor1_result=gor1,
        a=a,
        b=b,
        eta=float(eta),
        alpha=alpha_val,
        x_mean=x_mean,
        expected_value=float(expected_val),
        effective_slope=float(eff_slope),
        effective_intercept=float(eff_intercept),
        rf_x_slope=float(rf_x_slope),
        rf_x_intercept=float(rf_x_intercept),
        rf_proj_slope=float(rf_proj_slope),
        rf_proj_intercept=float(rf_proj_intercept),
        linear_rmse_vs_full=linear_rmse_vs_full,
        linear_r2_fidelity=linear_r2_fidelity,
    )


def cross_validate_rf_gor1(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    alpha: float = 0.5,
    n_folds: int = 5,
    seed: int = 42,
    rf_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, float]]:
    """Validación cruzada k-fold estricta para SLR, GOR2, GOR1, RF y RF-GOR1 (sin fuga de datos)."""
    x_arr, y_arr = validate_inputs(x, y)
    n = x_arr.size
    k = max(2, min(n_folds, n // 3))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    rf_p = {k_p: v_p for k_p, v_p in (rf_params or {}).items() if k_p not in {"seed", "alpha", "eta"}}

    oof_preds: Dict[str, NDArray[np.float64]] = {m: np.empty(n, dtype=float) for m in RF_GOR1_COMPARED_METHODS}

    for fold_idx in range(k):
        val_idx = folds[fold_idx]
        tr_idx = np.concatenate([folds[j] for j in range(k) if j != fold_idx])
        x_tr, y_tr = x_arr[tr_idx], y_arr[tr_idx]
        x_val = x_arr[val_idx]

        lin_fits = fit_all(x_tr, y_tr, eta=eta)
        for m in METHODS:
            oof_preds[m][val_idx] = lin_fits[m].predict(x_val)

        rf_fit = fit_rf_regressor(x_tr, y_tr, seed=seed + fold_idx, **rf_p)
        oof_preds["RF"][val_idx] = rf_fit.predict(x_val)

        rf_g1 = fit_rf_gor1(x_tr, y_tr, eta=eta, alpha=alpha, seed=seed + fold_idx, **rf_p)
        oof_preds["RF-GOR1"][val_idx] = rf_g1.predict(x_val)

    ss_tot = float(np.sum((y_arr - y_arr.mean()) ** 2))
    out: Dict[str, Dict[str, float]] = {}
    for m in RF_GOR1_COMPARED_METHODS:
        resid = y_arr - oof_preds[m]
        out[m] = {
            "CV_RMSE": float(np.sqrt(np.mean(resid**2))),
            "CV_MAE": float(np.mean(np.abs(resid))),
            "CV_R2": float(1.0 - np.sum(resid**2) / ss_tot) if ss_tot > 0 else float("nan"),
        }
    return out


def compare_with_rf_gor1(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    alpha: float = 0.5,
    cv_folds: int = 5,
    seed: int = 42,
    rf_params: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, RegressionResult], RFRegressorResult, RFGOR1Result]:
    """Compara SLR, GOR2, GOR1, RF y RF-GOR1 incluyendo proximidad exacta a GOR1 (RMSE_vs_GOR1 y Δslope)."""
    x_arr, y_arr = validate_inputs(x, y)
    rf_p = {k_p: v_p for k_p, v_p in (rf_params or {}).items() if k_p not in {"seed", "alpha", "eta"}}
    lin_fits = fit_all(x_arr, y_arr, eta=eta)
    rf_fit = fit_rf_regressor(x_arr, y_arr, seed=seed, **rf_p)
    rf_g1 = fit_rf_gor1(x_arr, y_arr, eta=eta, alpha=alpha, seed=seed, **rf_p)
    cv_metrics = cross_validate_rf_gor1(
        x_arr, y_arr, eta=eta, alpha=alpha, n_folds=cv_folds, seed=seed, rf_params=rf_p
    )

    y_gor1 = lin_fits["GOR1"].predict(x_arr)
    gor1_slope = lin_fits["GOR1"].slope
    ss_tot = float(np.sum((y_arr - y_arr.mean()) ** 2))
    rows: List[Dict[str, Any]] = []

    for name in METHODS:
        res = lin_fits[name]
        y_hat = res.predict(x_arr)
        m = regression_metrics(x_arr, y_arr, res)
        phi = linear_shap_values(x_arr, res)
        rows.append(
            {
                "method": name,
                "eta": float(eta),
                **m,
                **cv_metrics[name],
                "mean_abs_SHAP": float(np.mean(np.abs(phi))),
                "RMSE_vs_GOR1": float(np.sqrt(np.mean((y_hat - y_gor1) ** 2))),
                "slope_diff_GOR1": float(res.slope - gor1_slope),
            }
        )

    for ml_name, ml_obj in (("RF", rf_fit), ("RF-GOR1", rf_g1)):
        y_hat = ml_obj.predict(x_arr)
        resid = y_arr - y_hat
        r_xy = float(np.corrcoef(y_arr, y_hat)[0, 1]) if np.std(y_hat) > 0 else float("nan")
        phi_ml = ml_obj.shap_values(x_arr)
        rows.append(
            {
                "method": ml_name,
                "eta": float(eta),
                "slope": ml_obj.effective_slope,
                "intercept": ml_obj.effective_intercept,
                "RMSE": float(np.sqrt(np.mean(resid**2))),
                "MAE": float(np.mean(np.abs(resid))),
                "R_xy": r_xy,
                "R2": float(1.0 - np.sum(resid**2) / ss_tot) if ss_tot > 0 else float("nan"),
                **cv_metrics[ml_name],
                "mean_abs_SHAP": float(np.mean(np.abs(phi_ml))),
                "RMSE_vs_GOR1": float(np.sqrt(np.mean((y_hat - y_gor1) ** 2))),
                "slope_diff_GOR1": float(ml_obj.effective_slope - gor1_slope),
            }
        )

    df = pd.DataFrame(rows).set_index("method")
    return df, lin_fits, rf_fit, rf_g1


def eta_sensitivity_with_rf_gor1(
    x: ArrayLike,
    y: ArrayLike,
    etas: Sequence[float] = (0.5, 1.0, 2.0),
    alpha: float = 0.5,
    cv_folds: int = 5,
    seed: int = 42,
    rf_params: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Sensibilidad a ``eta`` para SLR, GOR2, GOR1, RF y RF-GOR1."""
    x_arr, y_arr = validate_inputs(x, y)
    frames = []
    for e in etas:
        df_e, _, _, _ = compare_with_rf_gor1(
            x_arr, y_arr, eta=float(e), alpha=alpha, cv_folds=cv_folds, seed=seed, rf_params=rf_params
        )
        frames.append(df_e.reset_index())
    return pd.concat(frames, ignore_index=True).set_index(["eta", "method"])


def bootstrap_comparison_with_rf_gor1(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    alpha: float = 0.5,
    n_boot: int = 150,
    ci: float = 0.95,
    seed: int = 42,
    rf_params: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Intervalos de confianza bootstrap (95 %) para SLR, GOR2, GOR1, RF y RF-GOR1."""
    x_arr, y_arr = validate_inputs(x, y)
    rng = np.random.default_rng(seed)
    n = x_arr.size
    params = dict(rf_params or {})
    r_p = {
        "n_estimators": min(int(params.get("n_estimators", 30)), 40),
        "max_depth": int(params.get("max_depth", 4)),
        "min_samples_leaf": int(params.get("min_samples_leaf", 12)),
    }
    draws: Dict[str, List[Tuple[float, float, float]]] = {m: [] for m in RF_GOR1_COMPARED_METHODS}

    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        xb, yb = x_arr[idx], y_arr[idx]
        try:
            lin = fit_all(xb, yb, eta=eta)
            rf_g1 = fit_rf_gor1(xb, yb, eta=eta, alpha=alpha, seed=seed + b, **r_p)
        except ValueError:
            continue
        for m in METHODS:
            pred = lin[m].predict(xb)
            draws[m].append(
                (lin[m].slope, float(np.sqrt(np.mean((yb - pred) ** 2))), float(np.mean(np.abs(linear_shap_values(xb, lin[m])))))
            )
        rf_std = fit_rf_regressor(xb, yb, seed=seed + b, **r_p)
        pred_r = rf_std.predict(xb)
        draws["RF"].append(
            (rf_std.effective_slope, float(np.sqrt(np.mean((yb - pred_r) ** 2))), float(np.mean(np.abs(pred_r - float(pred_r.mean())))))
        )
        pred_rg = rf_g1.predict(xb)
        draws["RF-GOR1"].append(
            (rf_g1.effective_slope, float(np.sqrt(np.mean((yb - pred_rg) ** 2))), float(np.mean(np.abs(pred_rg - float(pred_rg.mean())))))
        )

    q_alpha = (1.0 - ci) / 2.0
    rows = []
    for m in RF_GOR1_COMPARED_METHODS:
        arr = np.asarray(draws[m], dtype=float)
        lo, hi = np.quantile(arr, [q_alpha, 1.0 - q_alpha], axis=0)
        rows.append(
            {
                "method": m,
                "slope_lo": float(lo[0]),
                "slope_hi": float(hi[0]),
                "slope_se": float(arr[:, 0].std(ddof=1)),
                "RMSE_lo": float(lo[1]),
                "RMSE_hi": float(hi[1]),
                "mean_abs_SHAP_lo": float(lo[2]),
                "mean_abs_SHAP_hi": float(hi[2]),
            }
        )
    return pd.DataFrame(rows).set_index("method")


def generate_comparative_analysis(
    table: pd.DataFrame,
    *,
    eta: float = 1.0,
    alpha: Optional[float] = None,
    x_label: str = "X",
    y_label: str = "Y",
    has_truth: bool = False,
    lang: str = "es",
) -> Dict[str, Any]:
    """Genera un análisis comparativo detallado y dinámico para cada modelo presente en ``table``.

    Evalúa métricas in-sample, validación cruzada (si está disponible), recuperación de la recta
    verdadera (en datos sintéticos), estabilidad numérica (colapso de GOR2), sobreajuste y
    proximidad a GOR1 (en el modo RF-GOR1). Devuelve tarjetas por modelo, veredicto global,
    matriz comparativa y reporte en Markdown listo para exportar.
    """
    is_en = lang == "en"
    methods = [str(m) for m in table.index]
    has_cv = "CV_RMSE" in table.columns and table["CV_RMSE"].notna().any()
    has_true = has_truth and "RMSE_true_line" in table.columns and table["RMSE_true_line"].notna().any()
    has_gor1_dist = "RMSE_vs_GOR1" in table.columns and table["RMSE_vs_GOR1"].notna().any()

    rmse_col = "CV_RMSE" if has_cv else "RMSE"
    best_in_sample = str(table["RMSE"].idxmin())
    best_pred = str(table[rmse_col].idxmin())
    best_true = str(table["RMSE_true_line"].idxmin()) if has_true else None

    slr_rmse = float(table.loc["SLR", "RMSE"]) if "SLR" in table.index else float(table["RMSE"].min())
    slr_cv = float(table.loc["SLR", rmse_col]) if "SLR" in table.index else float(table[rmse_col].min())
    gor1_slope = float(table.loc["GOR1", "slope"]) if "GOR1" in table.index else float("nan")
    slr_slope = float(table.loc["SLR", "slope"]) if "SLR" in table.index else float("nan")

    gor2_collapsed = False
    if "GOR2" in table.index:
        g2_r2 = float(table.loc["GOR2", "CV_R2"]) if (has_cv and "CV_R2" in table.columns) else float(table.loc["GOR2", "R2"])
        g2_rmse = float(table.loc["GOR2", rmse_col])
        gor2_collapsed = (g2_r2 < 0.0) or (g2_rmse > 1.5 * slr_cv)

    # Determinar el mejor modelo estructural y el veredicto global
    if has_true and best_true is not None:
        best_structural = best_true
    elif "GOR1" in table.index:
        best_structural = "GOR1" if gor2_collapsed else "GOR1"
    else:
        best_structural = best_pred

    # Si el mejor en predicción y GOR1 están prácticamente empatados (<0.25%), destacar el equilibrio
    gor1_cv = float(table.loc["GOR1", rmse_col]) if "GOR1" in table.index else float("inf")
    best_pred_val = float(table.loc[best_pred, rmse_col])
    rel_gap_gor1 = (gor1_cv - best_pred_val) / best_pred_val if best_pred_val > 0 else float("inf")

    if has_true and best_true is not None:
        best_overall = best_true
    elif "RF-GOR1" in table.index:
        rfg1_cv = float(table.loc["RF-GOR1", rmse_col])
        rfg1_rel = (rfg1_cv - best_pred_val) / best_pred_val if best_pred_val > 0 else float("inf")
        best_overall = "RF-GOR1" if rfg1_rel <= 0.005 else best_pred
    elif best_pred == "SLR" and rel_gap_gor1 <= 0.0025 and "GOR1" in table.index:
        best_overall = "SLR / GOR1"
    else:
        best_overall = best_pred

    roles_es = {
        "SLR": "Mínimos cuadrados ordinarios (OLS) — línea base predictiva",
        "GOR2": "Regresión ortogonal convencional (Deming / EIV)",
        "GOR1": "Regresión ortogonal modificada (Das et al., 2018)",
        "SHAP": "Gradient Boosted Trees (GBRT) + TreeSHAP exacto",
        "RF": "Random Forest no lineal (Bagging de árboles)",
        "RF-GOR1": "Híbrido Random Forest aproximado matemáticamente a GOR1",
        "AI-EIV": "Método independiente basado en IA (Cauchy-EIV + DE/Adam, Y = MX + C)",
    }
    roles_en = {
        "SLR": "Ordinary Least Squares (OLS) — predictive baseline",
        "GOR2": "Conventional General Orthogonal Regression (Deming / EIV)",
        "GOR1": "Modified General Orthogonal Regression (Das et al., 2018)",
        "SHAP": "Gradient Boosted Trees (GBRT) + exact TreeSHAP",
        "RF": "Non-linear Random Forest (Tree Bagging)",
        "RF-GOR1": "Hybrid Random Forest mathematically approximated to GOR1",
        "AI-EIV": "Independent AI method (Cauchy-EIV + DE/Adam, Y = MX + C)",
    }

    cards: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, str]] = []

    for m in methods:
        row = table.loc[m]
        slope = float(row["slope"])
        intercept = float(row["intercept"])
        rmse = float(row["RMSE"])
        mae = float(row["MAE"])
        r2 = float(row["R2"])
        cv_rmse = float(row["CV_RMSE"]) if has_cv else float("nan")
        cv_r2 = float(row["CV_R2"]) if (has_cv and "CV_R2" in table.columns) else float("nan")
        overfit_gap = (cv_rmse - rmse) if has_cv else float("nan")
        dist_g1 = float(row["RMSE_vs_GOR1"]) if has_gor1_dist else float("nan")
        slope_diff_g1 = float(row["slope_diff_GOR1"]) if "slope_diff_GOR1" in table.columns else (slope - gor1_slope)
        rmse_true = float(row["RMSE_true_line"]) if has_true else float("nan")
        slope_bias = float(row["slope_bias"]) if (has_true and "slope_bias" in table.columns) else float("nan")

        if has_cv:
            metrics_str = (
                f"Pendiente = `{slope:.4f}` · Intercepto = `{intercept:.4f}` · "
                f"RMSE = `{rmse:.4f}` · **CV_RMSE = `{cv_rmse:.4f}`** · CV_R² = `{cv_r2:.4f}` · "
                f"Brecha (CV−Train) = `{overfit_gap:+.4f}`"
                if not is_en
                else f"Slope = `{slope:.4f}` · Intercept = `{intercept:.4f}` · "
                f"RMSE = `{rmse:.4f}` · **CV_RMSE = `{cv_rmse:.4f}`** · CV_R² = `{cv_r2:.4f}` · "
                f"Gap (CV−Train) = `{overfit_gap:+.4f}`"
            )
            if has_gor1_dist:
                metrics_str += (
                    f" · RMSE vs GOR1 = `{dist_g1:.4f}`"
                    if not is_en
                    else f" · RMSE vs GOR1 = `{dist_g1:.4f}`"
                )
        elif has_true:
            metrics_str = (
                f"Pendiente = `{slope:.4f}` (sesgo `{slope_bias:+.4f}`) · Intercepto = `{intercept:.4f}` · "
                f"RMSE = `{rmse:.4f}` · MAE = `{mae:.4f}` · R² = `{r2:.4f}` · **RMSE recta real = `{rmse_true:.4f}`**"
                if not is_en
                else f"Slope = `{slope:.4f}` (bias `{slope_bias:+.4f}`) · Intercept = `{intercept:.4f}` · "
                f"RMSE = `{rmse:.4f}` · MAE = `{mae:.4f}` · R² = `{r2:.4f}` · **True-line RMSE = `{rmse_true:.4f}`**"
            )
        else:
            metrics_str = (
                f"Pendiente = `{slope:.4f}` · Intercepto = `{intercept:.4f}` · "
                f"RMSE = `{rmse:.4f}` · MAE = `{mae:.4f}` · R² = `{r2:.4f}`"
                if not is_en
                else f"Slope = `{slope:.4f}` · Intercept = `{intercept:.4f}` · "
                f"RMSE = `{rmse:.4f}` · MAE = `{mae:.4f}` · R² = `{r2:.4f}`"
            )

        # Análisis específico por modelo
        if m == "SLR":
            is_best = best_pred == "SLR"
            status = "success" if is_best else "info"
            badge = (
                ("🏆 Óptimo en predicción" if is_best else "📘 Referencia base")
                if not is_en
                else ("🏆 Best predictive fit" if is_best else "📘 Baseline reference")
            )
            if not is_en:
                strengths = (
                    f"Minimiza el RMSE sobre $X$ observado (`{rmse:.4f}`) por construcción matemática"
                    + (
                        f" y obtiene el **mejor rendimiento fuera de muestra** (`CV_RMSE = {cv_rmse:.4f}`, `CV_R² = {cv_r2:.4f}`) con mínima brecha de sobreajuste (`{overfit_gap:+.4f}`)."
                        if is_best and has_cv
                        else (
                            f", con generalización muy estable (`CV_RMSE = {cv_rmse:.4f}`, brecha `{overfit_gap:+.4f}`)."
                            if has_cv
                            else " y máxima simplicidad e interpretabilidad directa."
                        )
                    )
                )
                if has_true:
                    limitations = (
                        f"Asume $X$ libre de error, provocando **sesgo de atenuación** en la pendiente (`{slope_bias:+.4f}`) "
                        f"y el mayor error sobre la recta verdadera (`RMSE_true_line = {rmse_true:.4f}`)."
                    )
                else:
                    limitations = (
                        f"Asume $X$ sin error de medición; si $X$ tiene ruido, subestima la pendiente estructural "
                        f"(diferencia frente a GOR1: `{slope - gor1_slope:+.4f}`) y no captura relaciones no lineales."
                    )
                when_to_use = "Ideal cuando el objetivo principal es **predecir $Y$ a partir de valores observados de $X$** con máxima estabilidad y mínima varianza."
                eiv_label = "No corrige (sesgo atenuación)"
                stab_label = "Muy alta"
                nonlin_label = "Lineal"
            else:
                strengths = (
                    f"Minimizes RMSE on observed $X$ (`{rmse:.4f}`) by construction"
                    + (
                        f" and achieves the **best out-of-sample generalization** (`CV_RMSE = {cv_rmse:.4f}`, `CV_R² = {cv_r2:.4f}`) with minimal overfitting gap (`{overfit_gap:+.4f}`)."
                        if is_best and has_cv
                        else (
                            f", with very stable generalization (`CV_RMSE = {cv_rmse:.4f}`, gap `{overfit_gap:+.4f}`)."
                            if has_cv
                            else " with maximum simplicity and direct interpretability."
                        )
                    )
                )
                if has_true:
                    limitations = (
                        f"Assumes error-free $X$, causing **attenuation bias** on the slope (`{slope_bias:+.4f}`) "
                        f"and higher error against the true line (`RMSE_true_line = {rmse_true:.4f}`)."
                    )
                else:
                    limitations = (
                        f"Assumes error-free $X$; under measurement noise it underestimates the structural slope "
                        f"(difference vs. GOR1: `{slope - gor1_slope:+.4f}`) and cannot model non-linearities."
                    )
                when_to_use = "Best when the primary goal is **predicting $Y$ from observed $X$** with maximum stability and minimal variance."
                eiv_label = "Uncorrected (attenuation)"
                stab_label = "Very high"
                nonlin_label = "Linear"

        elif m == "GOR2":
            if gor2_collapsed:
                status = "error"
                badge = "❌ Colapso / Inestable" if not is_en else "❌ Collapse / Unstable"
                if not is_en:
                    strengths = "Teóricamente insesgado solo cuando $X$ e $Y$ tienen correlación fuerte y la razón de varianzas $\\eta$ está correctamente especificada."
                    limitations = (
                        f"**Fallo severo en este conjunto de datos:** la pendiente explota a `{slope:.4f}` (intercepto `{intercept:.4f}`), "
                        f"produciendo un error destructivo (`{rmse_col} = {float(row[rmse_col]):.4f}`, `R² = {r2:.4f}`"
                        + (f", `CV_R² = {cv_r2:.4f}`" if has_cv else "")
                        + f"). Ocurre porque la correlación es débil o moderada y $\\eta={eta:g}$ sobredimensiona la corrección ortogonal."
                    )
                    when_to_use = "**No usar** en este escenario; sustituir siempre por GOR1 o SLR."
                    eiv_label = "Sobre-corrige (colapsa)"
                    stab_label = "Crítica (inestable)"
                    nonlin_label = "Lineal"
                else:
                    strengths = "Theoretically unbiased only under strong correlation and accurately specified error-variance ratio $\\eta$."
                    limitations = (
                        f"**Severe failure on this dataset:** slope blows up to `{slope:.4f}` (intercept `{intercept:.4f}`), "
                        f"causing destructive error (`{rmse_col} = {float(row[rmse_col]):.4f}`, `R² = {r2:.4f}`"
                        + (f", `CV_R² = {cv_r2:.4f}`" if has_cv else "")
                        + f"). Weak correlation combined with $\\eta={eta:g}$ over-amplifies the orthogonal correction."
                    )
                    when_to_use = "**Do not use** in this scenario; prefer GOR1 or SLR instead."
                    eiv_label = "Over-corrects (collapses)"
                    stab_label = "Critical (unstable)"
                    nonlin_label = "Linear"
            else:
                is_best_struct = has_true and best_true == "GOR2"
                status = "success" if is_best_struct else "info"
                badge = (
                    ("🏆 Mejor recta verdadera" if is_best_struct else "📐 Corrección ortogonal pura")
                    if not is_en
                    else ("🏆 Best true-line recovery" if is_best_struct else "📐 Pure orthogonal EIV")
                )
                if not is_en:
                    strengths = (
                        f"Recupera de forma más agresiva la pendiente estructural (`{slope:.4f}`)"
                        + (
                            f", logrando el **menor sesgo (`{slope_bias:+.4f}`) y mejor recuperación de la recta verdadera (`RMSE_true_line = {rmse_true:.4f}`)**."
                            if is_best_struct
                            else f" manteniendo un ajuste estable (`{rmse_col} = {float(row[rmse_col]):.4f}`)."
                        )
                    )
                    limitations = (
                        f"Presenta mayor error de predicción sobre $X$ observado que SLR (`RMSE = {rmse:.4f}` vs `{slr_rmse:.4f}`) "
                        f"y es muy sensible a errores en la especificación de $\\eta={eta:g}$ o correlaciones bajas."
                    )
                    when_to_use = "Recomendado para **inferencia estructural pura** cuando hay alta correlación y se conoce con confianza $\\eta = \\sigma_y^2 / \\sigma_x^2$."
                    eiv_label = "Corrección total (Deming)"
                    stab_label = "Media (sensible a η)"
                    nonlin_label = "Lineal"
                else:
                    strengths = (
                        f"Recovers the structural slope most directly (`{slope:.4f}`)"
                        + (
                            f", achieving the **lowest slope bias (`{slope_bias:+.4f}`) and best true-line recovery (`RMSE_true_line = {rmse_true:.4f}`)**."
                            if is_best_struct
                            else f" while keeping a stable fit (`{rmse_col} = {float(row[rmse_col]):.4f}`)."
                        )
                    )
                    limitations = (
                        f"Higher prediction error on observed $X$ than SLR (`RMSE = {rmse:.4f}` vs `{slr_rmse:.4f}`) "
                        f"and high sensitivity to misspecified $\\eta={eta:g}$ or weak correlation."
                    )
                    when_to_use = "Best for **pure structural inference** when correlation is high and $\\eta = \\sigma_y^2 / \\sigma_x^2$ is reliably known."
                    eiv_label = "Full EIV correction"
                    stab_label = "Medium (η-sensitive)"
                    nonlin_label = "Linear"

        elif m == "GOR1":
            near_best = rel_gap_gor1 <= 0.005
            status = "success" if (best_pred == "GOR1" or near_best or gor2_collapsed) else "info"
            badge = (
                ("⚖️ Mejor equilibrio estructural/predictivo" if (near_best or gor2_collapsed) else "⚖️ Compromiso EIV")
                if not is_en
                else ("⚖️ Best structural/predictive balance" if (near_best or gor2_collapsed) else "⚖️ EIV compromise")
            )
            if not is_en:
                strengths = (
                    f"Corrige parcialmente el sesgo de atenuación situando su pendiente (`{slope:.4f}`) entre SLR (`{slr_slope:.4f}`) y GOR2, "
                    + (
                        f"**evitando por completo el colapso numérico de GOR2** y logrando un `{rmse_col} = {float(row[rmse_col]):.4f}` prácticamente igual al óptimo (`+{max(0.0, float(row[rmse_col]) - best_pred_val):.4f}`)."
                        if gor2_collapsed
                        else f"con excelente estabilidad (`{rmse_col} = {float(row[rmse_col]):.4f}`"
                        + (f", `RMSE_true_line = {rmse_true:.4f}`" if has_true else "")
                        + ")."
                    )
                )
                limitations = (
                    f"Es un modelo estrictamente lineal (no captura curvaturas ni umbrales) y depende del valor supuesto de $\\eta={eta:g}$."
                    + (
                        f" En predicción pura cede ligeramente frente a SLR (`CV_RMSE = {cv_rmse:.4f}` vs `{slr_cv:.4f}`)."
                        if has_cv and cv_rmse > slr_cv
                        else ""
                    )
                )
                when_to_use = "Opción preferida para **análisis clínico/científico con error de medición en $X$ e $Y$** cuando se busca robustez sin sacrificar capacidad predictiva."
                eiv_label = "Corrección robusta (proyección)"
                stab_label = "Muy alta"
                nonlin_label = "Lineal"
            else:
                strengths = (
                    f"Partially corrects attenuation bias by placing its slope (`{slope:.4f}`) between SLR (`{slr_slope:.4f}`) and GOR2, "
                    + (
                        f"**completely avoiding GOR2's numerical collapse** with `{rmse_col} = {float(row[rmse_col]):.4f}` nearly matching the predictive optimum (`+{max(0.0, float(row[rmse_col]) - best_pred_val):.4f}`)."
                        if gor2_collapsed
                        else f"with strong stability (`{rmse_col} = {float(row[rmse_col]):.4f}`"
                        + (f", `RMSE_true_line = {rmse_true:.4f}`" if has_true else "")
                        + ")."
                    )
                )
                limitations = (
                    f"Strictly linear (cannot capture non-linearities or thresholds) and depends on assumed $\\eta={eta:g}$."
                    + (
                        f" Slightly trails SLR on pure prediction (`CV_RMSE = {cv_rmse:.4f}` vs `{slr_cv:.4f}`)."
                        if has_cv and cv_rmse > slr_cv
                        else ""
                    )
                )
                when_to_use = "Preferred for **clinical/scientific modeling with measurement error in $X$ and $Y$** needing robustness without losing predictive accuracy."
                eiv_label = "Robust EIV projection"
                stab_label = "Very high"
                nonlin_label = "Linear"

        elif m == "AI-EIV":
            is_best_struct = has_true and best_true == "AI-EIV"
            is_best_p = best_pred == "AI-EIV"
            status = "success" if (is_best_struct or is_best_p) else "info"
            if not is_en:
                badge = (
                    "🏆 Mejor ecuación IA (Y = MX + C)"
                    if (is_best_struct or is_best_p)
                    else "🤖 Ecuación IA independiente (Y = MX + C)"
                )
                strengths = (
                    f"Método **100 % independiente de SLR, GOR2 y GOR1** que produce directamente $Y = {slope:.4f}X {intercept:+.4f}$ "
                    f"optimizando una pérdida ortogonal redescendiente (Cauchy-EIV) con Evolución Diferencial/Adam y CV interna"
                    + (
                        f": logra **el menor error sobre la recta verdadera (`RMSE_true_line = {rmse_true:.4f}`, sesgo `{slope_bias:+.4f}`)**."
                        if is_best_struct
                        else (
                            f": recupera la recta con `RMSE_true_line = {rmse_true:.4f}` y `MAE = {mae:.4f}`."
                            if has_true
                            else f": logra `CV_RMSE = {cv_rmse:.4f}` y `MAE = {mae:.4f}` sin exigir conocer $\\eta$ de antemano."
                        )
                    )
                )
                limitations = (
                    "Al optimizar una pérdida no convexa mediante búsqueda poblacional/iterativa tiene mayor costo computacional "
                    "que las fórmulas cerradas $L_2$, y cuando los datos son perfectamente gaussianos sin outliers ni error en $\\eta$ "
                    "compite estrechamente con el estimador teórico GOR2."
                )
                when_to_use = "Recomendado como **ecuación lineal $Y = MX + C$ superior en entornos reales** con valores atípicos (*outliers*), ruido elevado o incertidumbre sobre $\\eta$."
                eiv_label = "IA robusta (Cauchy-EIV + CV)"
                stab_label = "Muy alta (inmune a outliers)"
                nonlin_label = "Lineal (Y = MX + C)"
            else:
                badge = (
                    "🏆 Best AI Equation (Y = MX + C)"
                    if (is_best_struct or is_best_p)
                    else "🤖 Independent AI Equation (Y = MX + C)"
                )
                strengths = (
                    f"**100% independent of SLR, GOR2, and GOR1**, directly learning $Y = {slope:.4f}X {intercept:+.4f}$ "
                    f"via a redescending orthogonal Cauchy-EIV loss optimized by Differential Evolution/Adam and internal CV"
                    + (
                        f": achieves **the lowest true-line error (`RMSE_true_line = {rmse_true:.4f}`, bias `{slope_bias:+.4f}`)**."
                        if is_best_struct
                        else (
                            f": recovers the line with `RMSE_true_line = {rmse_true:.4f}` and `MAE = {mae:.4f}`."
                            if has_true
                            else f": achieves `CV_RMSE = {cv_rmse:.4f}` and `MAE = {mae:.4f}` without assuming a fixed $\\eta$."
                        )
                    )
                )
                limitations = (
                    "Higher compute cost than closed-form $L_2$ estimators due to evolutionary/iterative optimization, "
                    "and closely matches theoretical MLE GOR2 only under idealized pure-Gaussian noise with exact known $\\eta$."
                )
                when_to_use = "Recommended as the **superior $Y = MX + C$ linear equation in real settings** with outliers, high noise, or unknown $\\eta$."
                eiv_label = "Robust AI (Cauchy-EIV + CV)"
                stab_label = "Very high (outlier-resistant)"
                nonlin_label = "Linear (Y = MX + C)"

        elif m in ("SHAP", "RF"):
            is_best = best_pred == m
            overfits = has_cv and (rmse < slr_rmse) and (cv_rmse > slr_cv)
            status = "success" if is_best else ("warning" if overfits else "info")
            model_long = "SHAP (GBRT)" if m == "SHAP" else "Random Forest (RF)"
            if not is_en:
                badge = (
                    "🏆 Mejor no lineal en CV"
                    if is_best
                    else ("⚠️ Sobreajuste en CV" if overfits else "🌲 No lineal competitivo")
                )
                strengths = (
                    f"Captura relaciones no lineales, mesetas y efectos umbral sin imponer linealidad; "
                    f"logra el {'**mejor** ' if best_in_sample == m else ''}ajuste dentro de muestra (`RMSE = {rmse:.4f}`, `MAE = {mae:.4f}`, `R² = {r2:.4f}`) "
                    f"con atribución **TreeSHAP exacta** (`mean |SHAP| = {float(row['mean_abs_SHAP']):.4f}`)."
                )
                if overfits:
                    limitations = (
                        f"**Evidencia de sobreajuste:** aunque reduce el error en entrenamiento (`RMSE = {rmse:.4f}` vs SLR `{slr_rmse:.4f}`), "
                        f"empeora fuera de muestra (`CV_RMSE = {cv_rmse:.4f}` vs `{best_pred}` `{best_pred_val:.4f}`; brecha `{overfit_gap:+.4f}` y `CV_R² = {cv_r2:.4f}`). "
                        f"Además, entrena sobre $X$ observado sin corregir el error de medición."
                    )
                else:
                    limitations = (
                        f"Entrena directamente sobre $X$ observado (no corrige explícitamente el error de medición EIV), "
                        f"requiere ajustar hiperparámetros (`max_depth`, `min_samples_leaf`) y su brecha train-CV es `{overfit_gap:+.4f}`."
                    )
                when_to_use = (
                    f"Útil para **explorar patrones no lineales y explicabilidad local (TreeSHAP)**"
                    + (
                        "; para este par de variables conviene regularizarlo más (menor profundidad / mayor `min_samples_leaf`) o preferir SLR/GOR1."
                        if overfits
                        else " cuando la relación entre $X$ e $Y$ es marcadamente no lineal."
                    )
                )
                eiv_label = "No corrige (usa X observado)"
                stab_label = "Media-Baja (sobreajusta)" if overfits else "Alta"
                nonlin_label = "No lineal (árboles)"
            else:
                badge = (
                    "🏆 Best non-linear in CV"
                    if is_best
                    else ("⚠️ Overfitting in CV" if overfits else "🌲 Competitive non-linear")
                )
                strengths = (
                    f"Captures non-linearities, plateaus, and threshold effects without linear assumptions; "
                    f"achieves {'the **best** ' if best_in_sample == m else ''}in-sample fit (`RMSE = {rmse:.4f}`, `MAE = {mae:.4f}`, `R² = {r2:.4f}`) "
                    f"with **exact TreeSHAP** attribution (`mean |SHAP| = {float(row['mean_abs_SHAP']):.4f}`)."
                )
                if overfits:
                    limitations = (
                        f"**Overfitting detected:** despite lower training error (`RMSE = {rmse:.4f}` vs SLR `{slr_rmse:.4f}`), "
                        f"out-of-sample error worsens (`CV_RMSE = {cv_rmse:.4f}` vs `{best_pred}` `{best_pred_val:.4f}`; gap `{overfit_gap:+.4f}`, `CV_R² = {cv_r2:.4f}`). "
                        f"Also trains directly on noisy observed $X$ without EIV correction."
                    )
                else:
                    limitations = (
                        f"Trains on observed $X$ without explicit EIV correction, requires tuning (`max_depth`, `min_samples_leaf`), "
                        f"and shows a train-CV gap of `{overfit_gap:+.4f}`."
                    )
                when_to_use = (
                    f"Valuable for **exploring non-linear patterns and local TreeSHAP explainability**"
                    + (
                        "; on this variable pair, stronger regularization or SLR/GOR1 is advisable."
                        if overfits
                        else " when the true $X \\to Y$ relationship is clearly non-linear."
                    )
                )
                eiv_label = "Uncorrected (observed X)"
                stab_label = "Medium-Low (overfits)" if overfits else "High"
                nonlin_label = "Non-linear (trees)"

        else:  # RF-GOR1
            rf_dist = float(table.loc["RF", "RMSE_vs_GOR1"]) if ("RF" in table.index and has_gor1_dist) else float("nan")
            rf_cv = float(table.loc["RF", "CV_RMSE"]) if ("RF" in table.index and has_cv) else float("nan")
            dist_red = (1.0 - dist_g1 / rf_dist) * 100.0 if (np.isfinite(rf_dist) and rf_dist > 1e-12) else 0.0
            improves_cv_vs_rf = has_cv and np.isfinite(rf_cv) and (cv_rmse < rf_cv)
            is_best = best_pred == "RF-GOR1"
            status = "success" if (is_best or improves_cv_vs_rf) else "info"
            alpha_txt = f"{alpha:.2f}" if alpha is not None else "0.50"
            if not is_en:
                badge = "🏆 Híbrido óptimo" if is_best else "🧪 Aproximación RF ≈ GOR1"
                strengths = (
                    f"Aproxima matemáticamente Random Forest a GOR1 con peso $\\alpha = {alpha_txt}$: "
                    f"reduce la distancia $L_2$ a GOR1 en **{dist_red:.1f} %** (`RMSE_vs_GOR1 = {dist_g1:.4f}` vs `{rf_dist:.4f}` en RF estándar) "
                    f"y acerca la pendiente efectiva a GOR1 (`Δslope = {slope_diff_g1:+.4f}`)."
                    + (
                        f" Además, **corrige el sobreajuste de RF estándar** mejorando `CV_RMSE` de `{rf_cv:.4f}` a **`{cv_rmse:.4f}`** (`CV_R² = {cv_r2:.4f}`)."
                        if improves_cv_vs_rf
                        else ""
                    )
                )
                limitations = (
                    f"Introduce el hiperparámetro de acoplamiento $\\alpha \\in [0, 1]$ y hereda la dependencia de $\\eta={eta:g}$ propia de GOR1. "
                    f"Cuando $\\alpha \\to 1$ pierde flexibilidad no lineal (converge exactamente a GOR1); cuando $\\alpha \\to 0$ conserva más varianza de bosque."
                )
                when_to_use = "Recomendado cuando se desea **combinar la robustez estructural EIV de GOR1 con la flexibilidad no lineal y explicabilidad TreeSHAP de Random Forest**."
                eiv_label = f"Corrección híbrida (α={alpha_txt})"
                stab_label = "Alta (regulariza RF)" if improves_cv_vs_rf else "Media-Alta"
                nonlin_label = "Híbrido (no lineal + GOR1)"
            else:
                badge = "🏆 Optimal hybrid" if is_best else "🧪 RF ≈ GOR1 approximation"
                strengths = (
                    f"Mathematically approximates Random Forest to GOR1 with weight $\\alpha = {alpha_txt}$: "
                    f"reduces $L_2$ distance to GOR1 by **{dist_red:.1f}%** (`RMSE_vs_GOR1 = {dist_g1:.4f}` vs `{rf_dist:.4f}` for standard RF) "
                    f"and aligns the effective slope with GOR1 (`Δslope = {slope_diff_g1:+.4f}`)."
                    + (
                        f" Furthermore, it **mitigates standard RF overfitting**, improving `CV_RMSE` from `{rf_cv:.4f}` to **`{cv_rmse:.4f}`** (`CV_R² = {cv_r2:.4f}`)."
                        if improves_cv_vs_rf
                        else ""
                    )
                )
                limitations = (
                    f"Introduces coupling parameter $\\alpha \\in [0, 1]$ and inherits GOR1's dependence on $\\eta={eta:g}$. "
                    f"As $\\alpha \\to 1$ it loses non-linear flexibility (converging identically to GOR1); as $\\alpha \\to 0$ it retains more tree variance."
                )
                when_to_use = "Recommended when combining **GOR1's EIV structural robustness with Random Forest's non-linear flexibility and exact TreeSHAP attribution**."
                eiv_label = f"Hybrid EIV (α={alpha_txt})"
                stab_label = "High (regularizes RF)" if improves_cv_vs_rf else "Medium-High"
                nonlin_label = "Hybrid (non-linear + GOR1)"

        cards.append(
            {
                "method": m,
                "role": (roles_en if is_en else roles_es).get(m, m),
                "badge": badge,
                "status": status,
                "metrics_summary": metrics_str,
                "strengths": strengths,
                "limitations": limitations,
                "when_to_use": when_to_use,
            }
        )
        summary_rows.append(
            {
                "Modelo" if not is_en else "Model": m,
                "CV_RMSE" if has_cv else "RMSE": f"{float(row[rmse_col]):.4f}",
                "R² (CV)" if has_cv else "R²": f"{(cv_r2 if has_cv else r2):.4f}",
                "Error en X (EIV)" if not is_en else "Error in X (EIV)": eiv_label,
                "Estabilidad" if not is_en else "Stability": stab_label,
                "Capacidad" if not is_en else "Capacity": nonlin_label,
                "Veredicto" if not is_en else "Verdict": badge,
            }
        )

    # Síntesis ejecutiva global justificando el mejor modelo
    if has_true and best_true is not None:
        if not is_en:
            synthesis = (
                f"**Veredicto comparativo ($\\eta = {eta:g}$):** En datos sintéticos con recta verdadera conocida, "
                f"**{best_true}** logra la mejor recuperación estructural (`RMSE_true_line = {float(table.loc[best_true, 'RMSE_true_line']):.4f}`, "
                f"sesgo de pendiente `{float(table.loc[best_true, 'slope_bias']):+.4f}`), mientras que **{best_in_sample}** minimiza el RMSE sobre $X$ observado (`{float(table.loc[best_in_sample, 'RMSE']):.4f}`). "
                f"**GOR1** ofrece el compromiso intermedio más seguro cuando $\\eta$ puede estar mal especificado."
            )
        else:
            synthesis = (
                f"**Comparative verdict ($\\eta = {eta:g}$):** On synthetic data with known ground truth, "
                f"**{best_true}** achieves the best structural recovery (`RMSE_true_line = {float(table.loc[best_true, 'RMSE_true_line']):.4f}`, "
                f"slope bias `{float(table.loc[best_true, 'slope_bias']):+.4f}`), while **{best_in_sample}** minimizes RMSE on observed $X$ (`{float(table.loc[best_in_sample, 'RMSE']):.4f}`). "
                f"**GOR1** provides the safest intermediate compromise when $\\eta$ may be misspecified."
            )
    elif has_cv:
        best_cv_r2 = float(table.loc[best_pred, "CV_R2"]) if "CV_R2" in table.columns else float("nan")
        if not is_en:
            extra_g2 = (
                " **GOR2 queda descartado** por colapso numérico severo en este par de variables."
                if gor2_collapsed
                else ""
            )
            extra_rfg1 = ""
            if "RF-GOR1" in table.index and "RF" in table.index:
                extra_rfg1 = (
                    f" Entre los modelos de árboles, **RF-GOR1** supera a **RF** estándar reduciendo el error fuera de muestra "
                    f"(`CV_RMSE`: `{float(table.loc['RF', 'CV_RMSE']):.4f}` $\\to$ `{float(table.loc['RF-GOR1', 'CV_RMSE']):.4f}`) "
                    f"y acercándose drásticamente a GOR1 (`RMSE_vs_GOR1`: `{float(table.loc['RF', 'RMSE_vs_GOR1']):.4f}` $\\to$ `{float(table.loc['RF-GOR1', 'RMSE_vs_GOR1']):.4f}`)."
                )
            synthesis = (
                f"**Veredicto comparativo (`{x_label}` $\\to$ `{y_label}`, $\\eta = {eta:g}$):** "
                f"Para **predicción pura fuera de muestra**, el mejor modelo es **{best_pred}** (`CV_RMSE = {best_pred_val:.4f}`, `CV_R² = {best_cv_r2:.4f}`). "
                f"Para **modelado estructural con error de medición en $X$**, **GOR1** (`CV_RMSE = {gor1_cv:.4f}`, pendiente `{gor1_slope:.4f}`) es la alternativa lineal más sólida al corregir atenuación con pérdida predictiva mínima."
                f"{extra_rfg1}{extra_g2}"
            )
        else:
            extra_g2 = (
                " **GOR2 is ruled out** due to severe numerical collapse on this variable pair."
                if gor2_collapsed
                else ""
            )
            extra_rfg1 = ""
            if "RF-GOR1" in table.index and "RF" in table.index:
                extra_rfg1 = (
                    f" Among tree models, **RF-GOR1** outperforms standard **RF** out-of-sample "
                    f"(`CV_RMSE`: `{float(table.loc['RF', 'CV_RMSE']):.4f}` $\\to$ `{float(table.loc['RF-GOR1', 'CV_RMSE']):.4f}`) "
                    f"while closely matching GOR1 (`RMSE_vs_GOR1`: `{float(table.loc['RF', 'RMSE_vs_GOR1']):.4f}` $\\to$ `{float(table.loc['RF-GOR1', 'RMSE_vs_GOR1']):.4f}`)."
                )
            synthesis = (
                f"**Comparative verdict (`{x_label}` $\\to$ `{y_label}`, $\\eta = {eta:g}$):** "
                f"For **pure out-of-sample prediction**, **{best_pred}** ranks first (`CV_RMSE = {best_pred_val:.4f}`, `CV_R² = {best_cv_r2:.4f}`). "
                f"For **structural modeling under measurement error in $X$**, **GOR1** (`CV_RMSE = {gor1_cv:.4f}`, slope `{gor1_slope:.4f}`) is the most reliable linear choice."
                f"{extra_rfg1}{extra_g2}"
            )
    else:
        if not is_en:
            synthesis = (
                f"**Veredicto comparativo (`{x_label}` $\\to$ `{y_label}`, $\\eta = {eta:g}$):** "
                f"**{best_pred}** logra el menor RMSE sobre $X$ observado (`{best_pred_val:.4f}`), "
                f"mientras que **GOR1** (`RMSE = {float(table.loc['GOR1', 'RMSE']):.4f}`, pendiente `{gor1_slope:.4f}`) "
                f"aporta el mejor compromiso frente al error de medición en $X$"
                + (" (descartando GOR2 por inestabilidad numérica)." if gor2_collapsed else ".")
            )
        else:
            synthesis = (
                f"**Comparative verdict (`{x_label}` $\\to$ `{y_label}`, $\\eta = {eta:g}$):** "
                f"**{best_pred}** achieves the lowest RMSE on observed $X$ (`{best_pred_val:.4f}`), "
                f"while **GOR1** (`RMSE = {float(table.loc['GOR1', 'RMSE']):.4f}`, slope `{gor1_slope:.4f}`) "
                f"offers the best compromise against measurement error in $X$"
                + (" (ruling out GOR2 due to numerical instability)." if gor2_collapsed else ".")
            )

    summary_df = pd.DataFrame(summary_rows)

    # Reporte Markdown descargable
    md_lines = [
        f"# {'Análisis Comparativo de Modelos' if not is_en else 'Comparative Model Analysis'} ({x_label} → {y_label}, η = {eta:g})",
        "",
        synthesis,
        "",
        f"## {'Evaluación individual por modelo' if not is_en else 'Per-Model Assessment'}",
        "",
    ]
    for c in cards:
        md_lines.extend(
            [
                f"### {c['method']} — {c['role']} ({c['badge']})",
                f"- **{'Métricas' if not is_en else 'Metrics'}:** {c['metrics_summary']}",
                f"- **{'Fortalezas' if not is_en else 'Strengths'}:** {c['strengths']}",
                f"- **{'Limitaciones' if not is_en else 'Limitations'}:** {c['limitations']}",
                f"- **{'Cuándo usarlo' if not is_en else 'When to use'}:** {c['when_to_use']}",
                "",
            ]
        )

    return {
        "best_overall": best_overall,
        "best_prediction": best_pred,
        "best_structural": best_structural,
        "gor2_collapsed": gor2_collapsed,
        "synthesis": synthesis,
        "models": cards,
        "summary_df": summary_df,
        "markdown_report": "\n".join(md_lines),
    }


def load_uci_pair(
    x_col: str = "Age",
    y_col: str = "Num of pregnancies",
    path: PathLike = DEFAULT_UCI_CSV,
) -> PairedData:
    """Atajo para cargar dos preguntas clínicas de ``risk_factors_cervical_cancer.csv``."""
    return load_paired_csv(path, x_col=x_col, y_col=y_col, na_values=["?", " ? ", "NA", ""])
