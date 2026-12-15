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


def _build_gini_classification_tree(
    X: NDArray[np.float64],
    y: NDArray[np.float64],
    sample_weight: NDArray[np.float64],
    rng: np.random.Generator,
    max_depth: int = 5,
    min_samples_leaf: int = 5,
    max_features: Optional[int] = None,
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
    m_try = max(1, int(np.sqrt(n_features))) if max_features is None else max(1, min(max_features, n_features))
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
            max_depth=6,
            min_samples_leaf=5,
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
            ml_fit = fit_shap_regressor(x_tr, y_tr)
        else:
            ml_fit = fit_rf_regressor(x_tr, y_tr, seed=seed + fold_idx)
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
) -> Dict[str, Dict[str, float]]:
    """Validación cruzada k-fold para SLR, GOR2, GOR1 y SHAP (GBRT)."""
    return _cross_validate_single_ml(x, y, ml_method="SHAP", eta=eta, n_folds=n_folds, seed=seed)


def cross_validate_rf_models(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Validación cruzada k-fold para SLR, GOR2, GOR1 y RF (Random Forest)."""
    return _cross_validate_single_ml(x, y, ml_method="RF", eta=eta, n_folds=n_folds, seed=seed)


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
) -> Tuple[pd.DataFrame, Dict[str, RegressionResult], SHAPRegressorResult]:
    """Compara SLR, GOR2, GOR1 y SHAP (GBRT) con métricas in-sample, CV k-fold y atribución SHAP."""
    x_arr, y_arr = validate_inputs(x, y)
    lin_fits = linear_results if linear_results is not None else fit_all(x_arr, y_arr, eta=eta)
    shap_fit = shap_result if shap_result is not None else fit_shap_regressor(x_arr, y_arr)
    cv_metrics = cross_validate_four_models(x_arr, y_arr, eta=eta, n_folds=cv_folds, seed=seed)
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
) -> Tuple[pd.DataFrame, Dict[str, RegressionResult], RFRegressorResult]:
    """Compara SLR, GOR2, GOR1 y RF (Random Forest) con métricas in-sample, CV k-fold y atribución TreeSHAP."""
    x_arr, y_arr = validate_inputs(x, y)
    lin_fits = linear_results if linear_results is not None else fit_all(x_arr, y_arr, eta=eta)
    rf_fit = rf_result if rf_result is not None else fit_rf_regressor(x_arr, y_arr, seed=seed)
    cv_metrics = cross_validate_rf_models(x_arr, y_arr, eta=eta, n_folds=cv_folds, seed=seed)
    df = _build_four_model_table(x_arr, y_arr, lin_fits, "RF", rf_fit, cv_metrics, eta)
    return df, lin_fits, rf_fit


def eta_sensitivity_with_shap(
    x: ArrayLike,
    y: ArrayLike,
    etas: Sequence[float] = (0.5, 1.0, 2.0),
    cv_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Evalúa sensibilidad a ``eta`` comparando SLR, GOR2, GOR1 y SHAP (GBRT)."""
    x_arr, y_arr = validate_inputs(x, y)
    shap_fit = fit_shap_regressor(x_arr, y_arr)
    frames = []
    for e in etas:
        df_e, _, _ = compare_with_shap(
            x_arr, y_arr, eta=float(e), cv_folds=cv_folds, seed=seed, shap_result=shap_fit
        )
        frames.append(df_e.reset_index())
    return pd.concat(frames, ignore_index=True).set_index(["eta", "method"])


def eta_sensitivity_with_rf(
    x: ArrayLike,
    y: ArrayLike,
    etas: Sequence[float] = (0.5, 1.0, 2.0),
    cv_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Evalúa sensibilidad a ``eta`` comparando SLR, GOR2, GOR1 y RF (Random Forest)."""
    x_arr, y_arr = validate_inputs(x, y)
    rf_fit = fit_rf_regressor(x_arr, y_arr, seed=seed)
    frames = []
    for e in etas:
        df_e, _, _ = compare_with_rf(
            x_arr, y_arr, eta=float(e), cv_folds=cv_folds, seed=seed, rf_result=rf_fit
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
) -> pd.DataFrame:
    x_arr, y_arr = validate_inputs(x, y)
    rng = np.random.default_rng(seed)
    n = x_arr.size
    methods = (*METHODS, ml_method)
    draws: Dict[str, List[Tuple[float, float, float]]] = {m: [] for m in methods}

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
            mf = fit_shap_regressor(xb, yb, n_estimators=35, learning_rate=0.08, max_depth=3)
        else:
            mf = fit_rf_regressor(xb, yb, n_estimators=30, max_depth=4, seed=seed + b)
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
) -> pd.DataFrame:
    """Intervalos de confianza bootstrap (95 %) para SLR, GOR2, GOR1 y SHAP (GBRT)."""
    return _bootstrap_four_models(x, y, ml_method="SHAP", eta=eta, n_boot=n_boot, ci=ci, seed=seed)


def bootstrap_comparison_with_rf(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    n_boot: int = 200,
    ci: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    """Intervalos de confianza bootstrap (95 %) para SLR, GOR2, GOR1 y RF (Random Forest)."""
    return _bootstrap_four_models(x, y, ml_method="RF", eta=eta, n_boot=n_boot, ci=ci, seed=seed)


def load_uci_pair(
    x_col: str = "Age",
    y_col: str = "Num of pregnancies",
    path: PathLike = DEFAULT_UCI_CSV,
) -> PairedData:
    """Atajo para cargar dos preguntas clínicas de ``risk_factors_cervical_cancer.csv``."""
    return load_paired_csv(path, x_col=x_col, y_col=y_col, na_values=["?", " ? ", "NA", ""])
