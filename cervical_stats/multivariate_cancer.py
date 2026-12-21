"""Ecuación múltiple de predicción de cáncer cervicouterino (todas las variables X1..Xp -> Y).

Responde directamente al problema multivariable de ``risk_factors_cervical_cancer.csv``:
- Excluye las demás pruebas diagnósticas de cáncer (Hinselmann, Schiller, Citology, Biopsy)
  para evitar fuga de información clínica.
- Realiza partición estratificada train/test ANTES de imputar (mediana) y estandarizar.
- Ajusta una ecuación múltiple explícita mediante Regresión Logística Regularizada (L2)
  con pesos balanceados opcionales:
      logit(P(Y=1 | X)) = beta_0 + beta_1*X_1 + beta_2*X_2 + ... + beta_p*X_p
- Compara la ecuación múltiple contra Random Forest y Gradient Boosting (GBDT + TreeSHAP)
  en el mismo split y con validación cruzada estratificada k-fold (ROC-AUC, PR-AUC, Brier, F1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from cervical_stats.shap_comparison import (
    DEFAULT_UCI_CSV,
    _build_gini_classification_tree,
    _build_second_order_tree,
    _predict_tree,
    _roc_auc_score,
    _stratified_train_test_split,
    load_uci_cervical_dataset,
)

CANCER_TARGETS: Tuple[str, ...] = ("Biopsy", "Schiller", "Hinselmann", "Citology", "Any_Positive")
DIAGNOSTIC_COLS: Tuple[str, ...] = ("Hinselmann", "Schiller", "Citology", "Biopsy")
HIGH_MISSING_COLS: Tuple[str, ...] = (
    "STDs: Time since first diagnosis",
    "STDs: Time since last diagnosis",
)


@dataclass(frozen=True)
class MultipleLogisticEquation:
    """Ecuación múltiple logística explícita P(Y=1 | X) = sigma(beta_0 + sum_j beta_j * X_j)."""

    target_col: str
    feature_names: Tuple[str, ...]
    intercept_orig: float
    coefs_orig: NDArray[np.float64]
    intercept_std: float
    coefs_std: NDArray[np.float64]
    medians: NDArray[np.float64]
    means: NDArray[np.float64]
    stds: NDArray[np.float64]
    l2_reg: float
    class_balanced: bool

    def _prepare_matrix(self, X_df: pd.DataFrame) -> NDArray[np.float64]:
        X = np.empty((len(X_df), len(self.feature_names)), dtype=float)
        for j, col in enumerate(self.feature_names):
            vals = pd.to_numeric(X_df[col], errors="coerce").to_numpy(dtype=float)
            mask = np.isnan(vals)
            if mask.any():
                vals[mask] = self.medians[j]
            X[:, j] = vals
        return X

    def linear_predictor(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        z = self.intercept_orig + X @ self.coefs_orig
        return np.clip(z, -35.0, 35.0)

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        z = self.linear_predictor(X)
        return 1.0 / (1.0 + np.exp(-z))

    def predict_single(self, values: Dict[str, float]) -> Dict[str, Any]:
        """Evalúa la ecuación múltiple para una paciente individual devolviendo probabilidad y contribuciones."""
        x_vec = np.array(
            [float(values.get(col, self.medians[j])) for j, col in enumerate(self.feature_names)],
            dtype=float,
        )
        contribs = self.coefs_orig * x_vec
        logit = float(self.intercept_orig + np.sum(contribs))
        prob = float(1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, logit)))))
        contrib_df = (
            pd.DataFrame(
                {
                    "feature": list(self.feature_names),
                    "value": x_vec,
                    "coef_orig": self.coefs_orig,
                    "contribution_logit": contribs,
                }
            )
            .assign(abs_contrib=lambda d: d["contribution_logit"].abs())
            .sort_values("abs_contrib", ascending=False)
            .drop(columns=["abs_contrib"])
            .reset_index(drop=True)
        )
        return {"logit": logit, "probability": prob, "contributions": contrib_df}

    def coefficients_table(self) -> pd.DataFrame:
        """Tabla ordenada de coeficientes en escala original, estandarizada y Odds Ratios."""
        df = pd.DataFrame(
            {
                "feature": list(self.feature_names),
                "coef_orig": self.coefs_orig,
                "coef_std": self.coefs_std,
                "odds_ratio_unit": np.exp(np.clip(self.coefs_orig, -15.0, 15.0)),
                "odds_ratio_1sd": np.exp(np.clip(self.coefs_std, -15.0, 15.0)),
                "abs_coef_std": np.abs(self.coefs_std),
            }
        )
        return df.sort_values("abs_coef_std", ascending=False).drop(columns=["abs_coef_std"]).reset_index(drop=True)

    def format_equation(self, top_k: Optional[int] = None, standardized: bool = False) -> str:
        """Construye la ecuación múltiple legible ``logit(P) = β0 + β1·X1 + ...``."""
        tbl = self.coefficients_table()
        if top_k is not None:
            tbl = tbl.head(int(top_k))
        b0 = self.intercept_std if standardized else self.intercept_orig
        coef_col = "coef_std" if standardized else "coef_orig"
        terms = [f"{b0:.4f}"]
        for _, row in tbl.iterrows():
            val = float(row[coef_col])
            sign = "+" if val >= 0 else "-"
            name = str(row["feature"])
            suffix = " (z)" if standardized else ""
            terms.append(f"{sign} {abs(val):.4f}·[{name}{suffix}]")
        if top_k is not None and top_k < len(self.feature_names):
            terms.append(f"+ ... ({len(self.feature_names) - top_k} variables adicionales)")
        return f"logit(P({self.target_col}=1 | X)) = " + " ".join(terms)


@dataclass(frozen=True)
class MultivariateCancerReport:
    """Reporte completo de la ecuación múltiple y comparación con RF y GBDT+SHAP."""

    target_col: str
    n_total: int
    n_train: int
    n_test: int
    positive_rate: float
    n_features: int
    dropped_high_missing: bool
    equation: MultipleLogisticEquation
    metrics_table: pd.DataFrame
    coefficients_df: pd.DataFrame
    roc_curves: Dict[str, Tuple[NDArray[np.float64], NDArray[np.float64]]]
    pr_curves: Dict[str, Tuple[NDArray[np.float64], NDArray[np.float64]]]
    test_probs: Dict[str, NDArray[np.float64]]
    y_test: NDArray[np.float64]
    medians_map: Dict[str, float]
    oof_probs: Dict[str, NDArray[np.float64]] = field(default_factory=dict)
    y_all: Optional[NDArray[np.float64]] = None


def _average_precision(y_true: NDArray[np.float64], y_prob: NDArray[np.float64]) -> float:
    """Calcula PR-AUC (Average Precision) exacto en NumPy."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    ranks = np.arange(1, len(y_sorted) + 1)
    prec = tp / ranks
    return float(np.sum(prec[y_sorted == 1]) / n_pos)


def _roc_curve_points(y_true: NDArray[np.float64], y_prob: NDArray[np.float64]) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    n_pos = max(1, int(np.sum(y == 1)))
    n_neg = max(1, int(np.sum(y == 0)))
    order = np.argsort(-p, kind="mergesort")
    y_s = y[order]
    tps = np.concatenate([[0.0], np.cumsum(y_s == 1)])
    fps = np.concatenate([[0.0], np.cumsum(y_s == 0)])
    return fps / n_neg, tps / n_pos


def _pr_curve_points(y_true: NDArray[np.float64], y_prob: NDArray[np.float64]) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    n_pos = max(1, int(np.sum(y == 1)))
    order = np.argsort(-p, kind="mergesort")
    y_s = y[order]
    tps = np.cumsum(y_s == 1)
    ranks = np.arange(1, len(y_s) + 1)
    rec = np.concatenate([[0.0], tps / n_pos])
    prec = np.concatenate([[1.0], tps / ranks])
    return rec, prec


def _classification_at_threshold(
    y_true: NDArray[np.float64], y_prob: NDArray[np.float64], threshold: float = 0.5
) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    f1 = (2.0 * prec * sens / (prec + sens)) if (prec + sens) > 0 else 0.0
    brier = float(np.mean((y.astype(float) - y_prob) ** 2))
    return {
        "ROC_AUC": float(_roc_auc_score(y.astype(float), y_prob)),
        "PR_AUC": _average_precision(y.astype(float), y_prob),
        "Brier": brier,
        "Sensitivity": float(sens),
        "Specificity": float(spec),
        "Precision": float(prec),
        "F1": float(f1),
        "TP": float(tp),
        "FP": float(fp),
        "TN": float(tn),
        "FN": float(fn),
    }


def _fit_logistic_l2_newton(
    X_std: NDArray[np.float64],
    y: NDArray[np.float64],
    l2_reg: float = 2.0,
    class_balanced: bool = True,
    max_iter: int = 40,
    tol: float = 1e-7,
) -> Tuple[float, NDArray[np.float64]]:
    """Ajusta Regresión Logística L2 mediante IRLS / Newton-Raphson amortiguado (NumPy puro)."""
    n, p = X_std.shape
    X_aug = np.hstack([np.ones((n, 1), dtype=float), X_std])
    w = np.zeros(p + 1, dtype=float)

    if class_balanced:
        n_pos = max(1.0, float(np.sum(y == 1)))
        n_neg = max(1.0, float(np.sum(y == 0)))
        sample_w = np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))
    else:
        sample_w = np.ones(n, dtype=float)

    # Regularización L2 solo sobre pendientes (no sobre intercepto w[0])
    reg_mat = np.eye(p + 1, dtype=float) * float(l2_reg)
    reg_mat[0, 0] = 1e-8

    for _ in range(max_iter):
        z = np.clip(X_aug @ w, -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-z))
        grad = X_aug.T @ (sample_w * (prob - y)) + reg_mat @ w
        hess_w = sample_w * np.maximum(prob * (1.0 - prob), 1e-6)
        H = (X_aug.T * hess_w) @ X_aug + reg_mat
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        w_new = w - step
        if float(np.max(np.abs(step))) < tol:
            w = w_new
            break
        w = w_new

    return float(w[0]), w[1:].astype(float)


def _impute_and_scale(
    X_tr_raw: NDArray[np.float64], X_ev_raw: NDArray[np.float64]
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Imputa con medianas de entrenamiento y estandariza (sin fuga de datos)."""
    medians = np.nanmedian(X_tr_raw, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)

    X_tr = np.where(np.isnan(X_tr_raw), medians[None, :], X_tr_raw)
    X_ev = np.where(np.isnan(X_ev_raw), medians[None, :], X_ev_raw)

    means = np.mean(X_tr, axis=0)
    stds = np.std(X_tr, axis=0, ddof=0)
    stds = np.where(stds < 1e-8, 1.0, stds)

    return (X_tr - means) / stds, (X_ev - means) / stds, medians, means, stds


def _stratified_k_folds(y: NDArray[np.float64], k: int, seed: int) -> List[NDArray[np.intp]]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    pos_splits = np.array_split(pos_idx, k)
    neg_splits = np.array_split(neg_idx, k)
    return [np.concatenate([pos_splits[i], neg_splits[i]]) for i in range(k)]


def _fit_predict_rf_binary(
    X_tr: NDArray[np.float64],
    y_tr: NDArray[np.float64],
    X_ev: NDArray[np.float64],
    n_estimators: int = 60,
    max_depth: int = 5,
    min_samples_leaf: int = 8,
    seed: int = 42,
) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    n_tr, n_feat = X_tr.shape
    pos_rate = float(np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4))
    scale_pos = float(np.sqrt((1.0 - pos_rate) / pos_rate))
    sample_w = np.where(y_tr == 1.0, scale_pos, 1.0)
    max_feat = max(1, int(round(math.sqrt(n_feat))))
    prob = np.zeros(X_ev.shape[0], dtype=float)
    for _ in range(int(n_estimators)):
        b_idx = rng.integers(0, n_tr, size=n_tr)
        tree, _ = _build_gini_classification_tree(
            X_tr[b_idx],
            y_tr[b_idx],
            sample_w[b_idx],
            max_depth=int(max_depth),
            min_samples_leaf=int(min_samples_leaf),
            max_features=max_feat,
            rng=rng,
        )
        prob += _predict_tree(tree, X_ev)
    return prob / max(1, int(n_estimators))


def _fit_predict_gbdt_binary(
    X_tr: NDArray[np.float64],
    y_tr: NDArray[np.float64],
    X_ev: NDArray[np.float64],
    n_estimators: int = 50,
    learning_rate: float = 0.08,
    max_depth: int = 3,
    min_samples_leaf: int = 10,
    l2_reg: float = 3.0,
) -> NDArray[np.float64]:
    pos_rate = float(np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4))
    scale_pos = float(np.sqrt((1.0 - pos_rate) / pos_rate))
    sample_w = np.where(y_tr == 1.0, scale_pos, 1.0)
    p0 = float(np.clip(np.average(y_tr, weights=sample_w), 1e-4, 1.0 - 1e-4))
    base_score = float(np.log(p0 / (1.0 - p0)))
    f_tr = np.full(X_tr.shape[0], base_score, dtype=float)
    f_ev = np.full(X_ev.shape[0], base_score, dtype=float)
    for _ in range(int(n_estimators)):
        prob = 1.0 / (1.0 + np.exp(-np.clip(f_tr, -30.0, 30.0)))
        grad = sample_w * (prob - y_tr)
        hess = sample_w * np.maximum(prob * (1.0 - prob), 1e-6)
        tree = _build_second_order_tree(
            X_tr, grad, hess, max_depth=int(max_depth), min_samples_leaf=int(min_samples_leaf), l2_reg=float(l2_reg)
        )
        f_tr += float(learning_rate) * _predict_tree(tree, X_tr)
        f_ev += float(learning_rate) * _predict_tree(tree, X_ev)
    return 1.0 / (1.0 + np.exp(-np.clip(f_ev, -30.0, 30.0)))


def available_cancer_predictors(
    df: Optional[pd.DataFrame] = None,
    drop_high_missing: bool = True,
) -> List[str]:
    """Devuelve las variables predictoras clínicas válidas (excluyendo diagnósticos objetivo)."""
    data = df if df is not None else load_uci_cervical_dataset(DEFAULT_UCI_CSV)
    excluded = set(DIAGNOSTIC_COLS)
    if drop_high_missing:
        excluded |= set(HIGH_MISSING_COLS)
    usable: List[str] = []
    for c in data.columns:
        if c in excluded:
            continue
        col_vals = pd.to_numeric(data[c], errors="coerce")
        if col_vals.notna().sum() >= 10 and col_vals.nunique(dropna=True) >= 2:
            usable.append(c)
    return usable


def fit_multivariate_cancer_models(
    df: Optional[pd.DataFrame] = None,
    target_col: str = "Biopsy",
    selected_features: Optional[Sequence[str]] = None,
    drop_high_missing: bool = True,
    l2_reg: float = 40.0,
    class_balanced: bool = True,
    test_size: float = 0.25,
    cv_folds: int = 5,
    threshold: float = 0.50,
    rf_estimators: int = 60,
    rf_depth: int = 5,
    gbdt_estimators: int = 50,
    gbdt_lr: float = 0.08,
    gbdt_depth: int = 3,
    seed: int = 42,
) -> MultivariateCancerReport:
    """Ajusta la ecuación (1, 2 o todas las variables) de predicción de cáncer y la compara con RF y GBDT."""
    data = df.copy() if df is not None else load_uci_cervical_dataset(DEFAULT_UCI_CSV)
    if target_col == "Any_Positive":
        y_series = (data[list(DIAGNOSTIC_COLS)].fillna(0).sum(axis=1) > 0).astype(float)
    else:
        if target_col not in data.columns:
            raise ValueError(f"Objetivo desconocido: {target_col}")
        y_series = pd.to_numeric(data[target_col], errors="coerce")

    valid_mask = y_series.notna().to_numpy()
    data = data.loc[valid_mask].reset_index(drop=True)
    y_all = y_series.loc[valid_mask].to_numpy(dtype=float)

    # Excluir SIEMPRE todas las pruebas diagnósticas para evitar fuga clínica
    if selected_features is not None:
        # Preservar orden, eliminar duplicados y bloquear columnas diagnósticas
        seen: set = set()
        clean_features: List[str] = []
        for raw_c in selected_features:
            c = str(raw_c)
            if c in seen:
                continue
            if c in DIAGNOSTIC_COLS:
                raise ValueError(f"La columna diagnóstica '{c}' no puede usarse como predictora (fuga clínica).")
            if c not in data.columns:
                raise ValueError(f"Variable predictora no encontrada: '{c}'.")
            col_vals = pd.to_numeric(data[c], errors="coerce")
            if col_vals.notna().sum() < 10 or col_vals.nunique(dropna=True) < 2:
                raise ValueError(f"La variable '{c}' no tiene suficientes valores válidos o variación.")
            seen.add(c)
            clean_features.append(c)
        if not clean_features:
            raise ValueError("Debes seleccionar al menos una variable predictora.")
    else:
        clean_features = available_cancer_predictors(data, drop_high_missing=drop_high_missing)

    X_raw = np.column_stack(
        [pd.to_numeric(data[c], errors="coerce").to_numpy(dtype=float) for c in clean_features]
    )

    tr_idx, te_idx = _stratified_train_test_split(y_all, test_size=float(test_size), seed=int(seed))
    X_tr_std, X_te_std, medians, means, stds = _impute_and_scale(X_raw[tr_idx], X_raw[te_idx])
    y_tr, y_te = y_all[tr_idx], y_all[te_idx]

    # 1) Ecuación múltiple logística regularizada (L2)
    b0_std, w_std = _fit_logistic_l2_newton(
        X_tr_std, y_tr, l2_reg=float(l2_reg), class_balanced=bool(class_balanced)
    )
    # Coeficientes exactos en escala original de cada variable X_j
    coefs_orig = w_std / stds
    intercept_orig = float(b0_std - np.sum(coefs_orig * means))

    eq = MultipleLogisticEquation(
        target_col=target_col,
        feature_names=tuple(clean_features),
        intercept_orig=intercept_orig,
        coefs_orig=coefs_orig,
        intercept_std=b0_std,
        coefs_std=w_std,
        medians=medians,
        means=means,
        stds=stds,
        l2_reg=float(l2_reg),
        class_balanced=bool(class_balanced),
    )

    X_te_imp = np.where(np.isnan(X_raw[te_idx]), medians[None, :], X_raw[te_idx])
    X_tr_imp = np.where(np.isnan(X_raw[tr_idx]), medians[None, :], X_raw[tr_idx])
    prob_eq = eq.predict_proba(X_te_imp)

    # 2) Random Forest multivariable
    prob_rf = _fit_predict_rf_binary(
        X_tr_imp, y_tr, X_te_imp, n_estimators=int(rf_estimators), max_depth=int(rf_depth), seed=int(seed)
    )

    # 3) Gradient Boosting multivariable (GBDT)
    prob_gbdt = _fit_predict_gbdt_binary(
        X_tr_imp,
        y_tr,
        X_te_imp,
        n_estimators=int(gbdt_estimators),
        learning_rate=float(gbdt_lr),
        max_depth=int(gbdt_depth),
    )

    # Validación cruzada estratificada k-fold sobre el conjunto completo (sin fuga)
    k = max(2, min(int(cv_folds), int(np.sum(y_all == 1))))
    folds = _stratified_k_folds(y_all, k=k, seed=int(seed))
    oof_probs: Dict[str, NDArray[np.float64]] = {
        "Ecuación Múltiple (L2)": np.empty(len(y_all), dtype=float),
        "Random Forest": np.empty(len(y_all), dtype=float),
        "GBDT (SHAP)": np.empty(len(y_all), dtype=float),
    }

    for f_i in range(k):
        v_idx = folds[f_i]
        t_idx = np.concatenate([folds[j] for j in range(k) if j != f_i])
        Xt_s, Xv_s, f_med, _, _ = _impute_and_scale(X_raw[t_idx], X_raw[v_idx])
        Xt_i = np.where(np.isnan(X_raw[t_idx]), f_med[None, :], X_raw[t_idx])
        Xv_i = np.where(np.isnan(X_raw[v_idx]), f_med[None, :], X_raw[v_idx])
        yt = y_all[t_idx]

        fb0, fw = _fit_logistic_l2_newton(Xt_s, yt, l2_reg=float(l2_reg), class_balanced=bool(class_balanced))
        z_v = np.clip(fb0 + Xv_s @ fw, -35.0, 35.0)
        oof_probs["Ecuación Múltiple (L2)"][v_idx] = 1.0 / (1.0 + np.exp(-z_v))

        oof_probs["Random Forest"][v_idx] = _fit_predict_rf_binary(
            Xt_i, yt, Xv_i, n_estimators=max(25, int(rf_estimators) // 2), max_depth=int(rf_depth), seed=int(seed) + f_i
        )
        oof_probs["GBDT (SHAP)"][v_idx] = _fit_predict_gbdt_binary(
            Xt_i,
            yt,
            Xv_i,
            n_estimators=max(20, int(gbdt_estimators) // 2),
            learning_rate=float(gbdt_lr),
            max_depth=int(gbdt_depth),
        )

    test_probs = {
        "Ecuación Múltiple (L2)": prob_eq,
        "Random Forest": prob_rf,
        "GBDT (SHAP)": prob_gbdt,
    }

    rows: List[Dict[str, Any]] = []
    roc_curves: Dict[str, Tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    pr_curves: Dict[str, Tuple[NDArray[np.float64], NDArray[np.float64]]] = {}

    for m_name, p_te in test_probs.items():
        met = _classification_at_threshold(y_te, p_te, threshold=float(threshold))
        cv_roc = float(_roc_auc_score(y_all, oof_probs[m_name]))
        cv_pr = _average_precision(y_all, oof_probs[m_name])
        rows.append(
            {
                "model": m_name,
                "ROC_AUC": met["ROC_AUC"],
                "PR_AUC": met["PR_AUC"],
                "CV_ROC_AUC": cv_roc,
                "CV_PR_AUC": cv_pr,
                "Brier": met["Brier"],
                "Sensitivity": met["Sensitivity"],
                "Specificity": met["Specificity"],
                "F1": met["F1"],
            }
        )
        roc_curves[m_name] = _roc_curve_points(y_te, p_te)
        pr_curves[m_name] = _pr_curve_points(y_te, p_te)

    metrics_df = pd.DataFrame(rows).set_index("model")
    medians_map = {col: float(medians[j]) for j, col in enumerate(clean_features)}

    return MultivariateCancerReport(
        target_col=target_col,
        n_total=len(y_all),
        n_train=len(tr_idx),
        n_test=len(te_idx),
        positive_rate=float(np.mean(y_all)),
        n_features=len(clean_features),
        dropped_high_missing=bool(drop_high_missing),
        equation=eq,
        metrics_table=metrics_df,
        coefficients_df=eq.coefficients_table(),
        roc_curves=roc_curves,
        pr_curves=pr_curves,
        test_probs=test_probs,
        y_test=y_te,
        medians_map=medians_map,
        oof_probs=oof_probs,
        y_all=y_all,
    )


@dataclass(frozen=True)
class CancerVsGORComparison:
    """Comparación unificada de SLR, GOR2, GOR1 y AI-EIV vs Ecuación Logística, RF y GBDT en UCI."""

    target_col: str
    bivariate_x_col: str
    n_selected_features: int
    eta: float
    comparison_table: pd.DataFrame
    best_model: str
    best_discriminative_model: str
    best_calibrated_model: str
    best_classical_model: str
    gor2_collapsed: bool
    verdict_title: str
    justification_markdown: str
    markdown_report: str
    trend_x_grid: NDArray[np.float64] = field(default_factory=lambda: np.array([], dtype=float))
    trend_curves: Dict[str, NDArray[np.float64]] = field(default_factory=dict)
    empirical_bins: Tuple[NDArray[np.float64], NDArray[np.float64]] = field(
        default_factory=lambda: (np.array([], dtype=float), np.array([], dtype=float))
    )
    gains_curves: Dict[str, Tuple[NDArray[np.float64], NDArray[np.float64]]] = field(default_factory=dict)


def _cumulative_gains(
    y_true: NDArray[np.float64], scores: NDArray[np.float64]
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calcula la curva de ganancia acumulada (% población ordenada por riesgo vs % positivos capturados)."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    n = y.size
    n_pos = max(1.0, float(np.sum(y == 1)))
    order = np.argsort(-s, kind="mergesort")
    y_s = y[order]
    pct_pop = np.concatenate([[0.0], np.arange(1, n + 1, dtype=float) / n * 100.0])
    pct_pos = np.concatenate([[0.0], np.cumsum(y_s == 1) / n_pos * 100.0])
    return pct_pop, pct_pos


def _empirical_rate_bins(
    x_vals: NDArray[np.float64], y_vals: NDArray[np.float64], max_bins: int = 8
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calcula la prevalencia empírica observada de Y=1 por tramos de X."""
    uniq = np.unique(x_vals)
    if uniq.size <= max_bins:
        xs, ys = [], []
        for u in uniq:
            m = x_vals == u
            if m.sum() >= 3:
                xs.append(float(u))
                ys.append(float(np.mean(y_vals[m])))
        return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    edges = np.unique(np.quantile(x_vals, np.linspace(0.0, 1.0, max_bins + 1)))
    if edges.size < 2:
        return np.array([float(np.mean(x_vals))]), np.array([float(np.mean(y_vals))])
    xs, ys = [], []
    for i in range(edges.size - 1):
        lo, hi = edges[i], edges[i + 1]
        m = (x_vals >= lo) & (x_vals <= hi if i == edges.size - 2 else x_vals < hi)
        if m.sum() >= 5:
            xs.append(float(np.mean(x_vals[m])))
            ys.append(float(np.mean(y_vals[m])))
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def _safe_fit_all_bivariate(x_tr: NDArray[np.float64], y_tr: NDArray[np.float64], eta: float) -> Dict[str, Any]:
    from cervical_stats.orthogonal_regression import fit_all, fit_slr

    try:
        return fit_all(x_tr, y_tr, eta=eta)
    except ValueError:
        slr = fit_slr(x_tr, y_tr)
        return {"SLR": slr, "GOR2": slr, "GOR1": slr}


def compare_cancer_with_gor_slr(
    df: Optional[pd.DataFrame] = None,
    *,
    report: MultivariateCancerReport,
    bivariate_x_col: Optional[str] = None,
    eta: float = 1.0,
    test_size: float = 0.25,
    cv_folds: int = 5,
    seed: int = 42,
    lang: str = "es",
) -> CancerVsGORComparison:
    """Compara SLR, GOR2, GOR1 y AI-EIV (1 X -> Y) frente a la Ecuación Múltiple, RF y GBDT.

    Evalúa los 7 modelos sobre exactamente el mismo split train/test y los mismos pliegues
    estratificados k-fold, generando además una demostración cuantitativa de cuál modelo es
    mejor y por qué (discriminación CV ROC-AUC / PR-AUC, calibración Brier, error RMSE crudo,
    validez probabilística en [0, 1] y capacidad multivariable).
    """
    from cervical_stats.ai_eiv import fit_ai_eiv

    is_en = lang == "en"
    data = df.copy() if df is not None else load_uci_cervical_dataset(DEFAULT_UCI_CSV)
    target_col = report.target_col
    if target_col == "Any_Positive":
        y_series = (data[list(DIAGNOSTIC_COLS)].fillna(0).sum(axis=1) > 0).astype(float)
    else:
        y_series = pd.to_numeric(data[target_col], errors="coerce")

    valid_mask = y_series.notna().to_numpy()
    data = data.loc[valid_mask].reset_index(drop=True)
    y_all = y_series.loc[valid_mask].to_numpy(dtype=float)

    # Variable X de referencia para los modelos bivariados (SLR / GOR2 / GOR1 / AI-EIV)
    ref_x_col = bivariate_x_col if bivariate_x_col in data.columns else str(report.coefficients_df["feature"].iloc[0])
    x_raw = pd.to_numeric(data[ref_x_col], errors="coerce").to_numpy(dtype=float)

    # Mismo split train/test y mismos folds estratificados que report
    tr_idx, te_idx = _stratified_train_test_split(y_all, test_size=float(test_size), seed=int(seed))
    med_tr = float(np.nanmedian(x_raw[tr_idx])) if np.any(~np.isnan(x_raw[tr_idx])) else 0.0
    x_tr = np.where(np.isnan(x_raw[tr_idx]), med_tr, x_raw[tr_idx])
    x_te = np.where(np.isnan(x_raw[te_idx]), med_tr, x_raw[te_idx])
    y_tr, y_te = y_all[tr_idx], y_all[te_idx]

    lin_fits = _safe_fit_all_bivariate(x_tr, y_tr, eta=float(eta))
    ai_fit = fit_ai_eiv(x_tr, y_tr, optimizer="de_hybrid", auto_tune=True, pop_size=18, generations=30, cv_folds=4, seed=int(seed))

    biv_models: Dict[str, Any] = {
        "SLR": lin_fits["SLR"],
        "GOR2": lin_fits["GOR2"],
        "GOR1": lin_fits["GOR1"],
        "AI-EIV": ai_fit,
    }

    # CV estratificada k-fold exacta para los 4 métodos bivariados
    k = max(2, min(int(cv_folds), int(np.sum(y_all == 1))))
    folds = _stratified_k_folds(y_all, k=k, seed=int(seed))
    oof_biv: Dict[str, NDArray[np.float64]] = {m: np.empty(len(y_all), dtype=float) for m in biv_models}

    for f_i in range(k):
        v_idx = folds[f_i]
        t_idx = np.concatenate([folds[j] for j in range(k) if j != f_i])
        f_med = float(np.nanmedian(x_raw[t_idx])) if np.any(~np.isnan(x_raw[t_idx])) else 0.0
        xt = np.where(np.isnan(x_raw[t_idx]), f_med, x_raw[t_idx])
        xv = np.where(np.isnan(x_raw[v_idx]), f_med, x_raw[v_idx])
        yt = y_all[t_idx]
        f_lin = _safe_fit_all_bivariate(xt, yt, eta=float(eta))
        for name in ("SLR", "GOR2", "GOR1"):
            oof_biv[name][v_idx] = f_lin[name].predict(xv)
        f_ai = fit_ai_eiv(
            xt, yt, optimizer="de_hybrid", auto_tune=True, pop_size=14, generations=22, cv_folds=3, seed=int(seed) + f_i
        )
        oof_biv["AI-EIV"][v_idx] = f_ai.predict(xv)

    rows: List[Dict[str, Any]] = []
    for name, obj in biv_models.items():
        y_pred_te = np.asarray(obj.predict(x_te), dtype=float)
        y_pred_oof = oof_biv[name]
        y_clip_te = np.clip(y_pred_te, 0.0, 1.0)
        y_clip_oof = np.clip(y_pred_oof, 0.0, 1.0)

        out_pct = float(np.mean((y_pred_oof < 0.0) | (y_pred_oof > 1.0)) * 100.0)
        rmse_raw = float(np.sqrt(np.mean((y_all - y_pred_oof) ** 2)))
        brier_oof = float(np.mean((y_all - y_clip_oof) ** 2))
        roc_te = float(_roc_auc_score(y_te, y_pred_te))
        pr_te = _average_precision(y_te, y_pred_te)
        cv_roc = float(_roc_auc_score(y_all, y_pred_oof))
        cv_pr = _average_precision(y_all, y_pred_oof)
        slope = float(obj.slope)
        intercept = float(obj.intercept)
        sign = "+" if intercept >= 0 else "-"
        eq_str = f"Y = {slope:.4f}·X {sign} {abs(intercept):.4f}"
        rows.append(
            {
                "model": name,
                "family": "Lineal bivariado" if (name != "AI-EIV" and not is_en) else (
                    "Bivariate linear" if name != "AI-EIV" else ("IA lineal (Y=MX+C)" if not is_en else "Linear AI (Y=MX+C)")
                ),
                "n_vars": f"1 ({ref_x_col})",
                "CV_ROC_AUC": cv_roc,
                "CV_PR_AUC": cv_pr,
                "ROC_AUC": roc_te,
                "PR_AUC": pr_te,
                "Brier": brier_oof,
                "RMSE_raw": rmse_raw,
                "Out_of_01_pct": out_pct,
                "Equation": eq_str,
            }
        )

    # Añadir los 3 modelos probabilísticos de IA (1, 2 o p variables seleccionadas)
    ml_n_label = (
        f"1 ({report.equation.feature_names[0]})"
        if report.n_features == 1
        else (
            f"2 ({report.equation.feature_names[0]}, {report.equation.feature_names[1]})"
            if report.n_features == 2
            else f"{report.n_features} variables"
        )
    )
    ml_eq_map = {
        "Ecuación Múltiple (L2)": report.equation.format_equation(top_k=min(2, report.n_features)),
        "Random Forest": "Ensamble de árboles (Bagging)" if not is_en else "Tree Ensemble (Bagging)",
        "GBDT (SHAP)": "Gradient Boosted Trees + TreeSHAP",
    }
    for m_name in report.metrics_table.index:
        r_row = report.metrics_table.loc[m_name]
        p_te = report.test_probs[m_name]
        rmse_te = float(np.sqrt(np.mean((report.y_test - p_te) ** 2)))
        rows.append(
            {
                "model": m_name,
                "family": "IA probabilística" if not is_en else "Probabilistic AI",
                "n_vars": ml_n_label,
                "CV_ROC_AUC": float(r_row["CV_ROC_AUC"]),
                "CV_PR_AUC": float(r_row["CV_PR_AUC"]),
                "ROC_AUC": float(r_row["ROC_AUC"]),
                "PR_AUC": float(r_row["PR_AUC"]),
                "Brier": float(r_row["Brier"]),
                "RMSE_raw": rmse_te,
                "Out_of_01_pct": 0.0,
                "Equation": ml_eq_map.get(str(m_name), str(m_name)),
            }
        )

    comp_df = pd.DataFrame(rows).set_index("model")

    # Determinar ganadores por criterio objetivo (validación cruzada estratificada)
    classical_names = ["SLR", "GOR2", "GOR1"]
    best_classical = str(comp_df.loc[classical_names, "CV_ROC_AUC"].idxmax())
    best_disc = str(comp_df["CV_ROC_AUC"].idxmax())
    best_pr = str(comp_df["CV_PR_AUC"].idxmax())
    best_cal = str(comp_df["Brier"].idxmin())

    # Detección de colapso numérico de GOR2
    gor2_rmse = float(comp_df.loc["GOR2", "RMSE_raw"])
    slr_rmse = float(comp_df.loc["SLR", "RMSE_raw"])
    gor2_out = float(comp_df.loc["GOR2", "Out_of_01_pct"])
    gor2_collapsed = (gor2_rmse > 1.5 * max(slr_rmse, 1e-6)) or (gor2_out >= 15.0)

    # Puntuación compuesta justa (discriminación CV ROC-AUC + CV PR-AUC + calibración Brier + penalización fuera de [0,1])
    scores: Dict[str, float] = {}
    for m_name in comp_df.index:
        roc_v = float(comp_df.loc[m_name, "CV_ROC_AUC"])
        pr_v = float(comp_df.loc[m_name, "CV_PR_AUC"])
        brier_v = float(comp_df.loc[m_name, "Brier"])
        out_pen = 0.25 * (float(comp_df.loc[m_name, "Out_of_01_pct"]) / 100.0)
        rmse_pen = 0.20 if float(comp_df.loc[m_name, "RMSE_raw"]) > 1.5 * max(slr_rmse, 1e-6) else 0.0
        scores[str(m_name)] = 0.50 * roc_v + 0.30 * pr_v + 0.20 * max(0.0, 1.0 - brier_v) - out_pen - rmse_pen
    best_overall = max(scores, key=scores.get)

    delta_roc = float(comp_df.loc[best_overall, "CV_ROC_AUC"] - comp_df.loc[best_classical, "CV_ROC_AUC"])
    delta_pr = float(comp_df.loc[best_overall, "CV_PR_AUC"] - comp_df.loc[best_classical, "CV_PR_AUC"])
    eq_l2_roc = float(comp_df.loc["Ecuación Múltiple (L2)", "CV_ROC_AUC"])
    eq_l2_pr = float(comp_df.loc["Ecuación Múltiple (L2)", "CV_PR_AUC"])

    if not is_en:
        verdict_title = f"🏆 Mejor modelo demostrado: **{best_overall}** (objetivo `{target_col}`, {report.n_features} variable(s) vs. SLR/GOR2/GOR1 sobre `{ref_x_col}`)"
        gor2_msg = (
            f"**GOR2 colapsa numéricamente** (`RMSE_raw = {gor2_rmse:.4f}` frente a `{slr_rmse:.4f}` en SLR y `{gor2_out:.1f} %` de predicciones fuera del rango probabilístico `[0, 1]`), "
            f"porque $Y$ (`{target_col}`) es binaria desbalanceada ({report.positive_rate*100:.2f} % positivos) y la correlación lineal con una sola variable es débil."
            if gor2_collapsed
            else f"**GOR2** obtiene `CV_ROC_AUC = {float(comp_df.loc['GOR2', 'CV_ROC_AUC']):.4f}`, `RMSE_raw = {gor2_rmse:.4f}` y `{gor2_out:.1f} %` de predicciones fuera de `[0, 1]`."
        )
        multi_adv = (
            f"**Ventaja de información multivariable ({report.n_features} variables vs. 1):** `SLR`, `GOR2` y `GOR1` están restringidos matemáticamente a una sola variable $X$ (`{ref_x_col}`), "
            f"mientras que los modelos probabilísticos de IA combinan las **{report.n_features} variables seleccionadas**, elevando `CV_ROC_AUC` de `{float(comp_df.loc[best_classical, 'CV_ROC_AUC']):.4f}` "
            f"({best_classical}) a **`{float(comp_df.loc[best_overall, 'CV_ROC_AUC']):.4f}`** (`{best_overall}`, mejora `{delta_roc:+.4f}`) y `CV_PR_AUC` en `{delta_pr:+.4f}`."
            if report.n_features > 1
            else f"**Comparación directa en igualdad de condiciones (1 sola variable `{ref_x_col}`):** incluso usando exactamente la misma variable única, "
            f"**`{best_overall}`** lidera con `CV_ROC_AUC = {float(comp_df.loc[best_overall, 'CV_ROC_AUC']):.4f}` y `CV_PR_AUC = {float(comp_df.loc[best_overall, 'CV_PR_AUC']):.4f}` "
            f"(diferencia vs. mejor clásico `{best_classical}`: `{delta_roc:+.4f}` en ROC-AUC y `{delta_pr:+.4f}` en PR-AUC)."
        )
        justification = (
            f"### ¿Cuál modelo es mejor y por qué?\n\n"
            f"1. **Mejor desempeño discriminativo fuera de muestra (CV estratificada {k}-fold):** "
            f"El ganador global es **`{best_overall}`** (`CV_ROC_AUC = {float(comp_df.loc[best_overall, 'CV_ROC_AUC']):.4f}`, "
            f"`CV_PR_AUC = {float(comp_df.loc[best_overall, 'CV_PR_AUC']):.4f}`, `Brier = {float(comp_df.loc[best_overall, 'Brier']):.4f}`). "
            f"El líder en precisión-sensibilidad (`CV_PR_AUC`) es **`{best_pr}`** (`{float(comp_df.loc[best_pr, 'CV_PR_AUC']):.4f}`) "
            f"y el mejor calibrado (`Brier` más bajo) es **`{best_cal}`** (`{float(comp_df.loc[best_cal, 'Brier']):.4f}`).\n"
            f"2. **Limitación estructural e invariancia monótona de SLR, GOR1 y GOR2 ante un diagnóstico binario (`0/1`):** "
            f"`SLR`, `GOR1` y `GOR2` ajustan una recta no acotada $Y = MX + C$ sobre una sola variable; por invariancia de rangos, cualquier recta con pendiente del mismo signo ordena a las pacientes de forma idéntica (`CV_ROC_AUC` idéntico ≈ `{float(comp_df.loc['SLR', 'CV_ROC_AUC']):.4f}`), impidiendo mejorar la discriminación clínica cambiando entre SLR, GOR1 o GOR2. Además: "
            f"{gor2_msg} Los modelos probabilísticos de IA garantizan **0.0 % de valores fuera de `[0, 1]`**.\n"
            f"3. {multi_adv}\n"
            f"4. **Criterio de elección práctica:**\n"
            f"   - Para **máxima capacidad predictiva del cáncer** en este dataset: elegir **`{best_overall}`**.\n"
            f"   - Para disponer de una **ecuación matemática explícita interpretable con probabilidades válidas en `(0, 1)`**: elegir **`Ecuación Múltiple (L2)`** (`CV_ROC_AUC = {eq_l2_roc:.4f}`, `CV_PR_AUC = {eq_l2_pr:.4f}`), que además cuantifica el Odds Ratio de cada factor clínico.\n"
            f"   - **`SLR`, `GOR1`, `GOR2` y `AI-EIV` ($Y = MX + C$)** deben reservarse para relaciones entre **dos variables continuas** (como en la pestaña de Regresión Bivariada), no para clasificación binaria de cáncer."
        )
    else:
        verdict_title = f"🏆 Best proven model: **{best_overall}** (target `{target_col}`, {report.n_features} variable(s) vs. SLR/GOR2/GOR1 on `{ref_x_col}`)"
        gor2_msg = (
            f"**GOR2 collapses numerically** (`RMSE_raw = {gor2_rmse:.4f}` vs. `{slr_rmse:.4f}` for SLR and `{gor2_out:.1f}%` predictions outside `[0, 1]`) "
            f"because `{target_col}` is an imbalanced binary outcome ({report.positive_rate*100:.2f}% positives) with weak linear correlation against a single predictor."
            if gor2_collapsed
            else f"**GOR2** reaches `CV_ROC_AUC = {float(comp_df.loc['GOR2', 'CV_ROC_AUC']):.4f}`, `RMSE_raw = {gor2_rmse:.4f}`, and `{gor2_out:.1f}%` out-of-`[0,1]` predictions."
        )
        multi_adv = (
            f"**Multivariate information gain ({report.n_features} variables vs. 1):** `SLR`, `GOR2`, and `GOR1` are mathematically restricted to a single $X$ (`{ref_x_col}`), "
            f"whereas probabilistic AI models integrate all **{report.n_features} selected predictors**, raising `CV_ROC_AUC` from `{float(comp_df.loc[best_classical, 'CV_ROC_AUC']):.4f}` "
            f"({best_classical}) to **`{float(comp_df.loc[best_overall, 'CV_ROC_AUC']):.4f}`** (`{best_overall}`, gain `{delta_roc:+.4f}`) and `CV_PR_AUC` by `{delta_pr:+.4f}`."
            if report.n_features > 1
            else f"**Head-to-head single-variable comparison (`{ref_x_col}`):** even using the exact same single variable, "
            f"**`{best_overall}`** leads with `CV_ROC_AUC = {float(comp_df.loc[best_overall, 'CV_ROC_AUC']):.4f}` and `CV_PR_AUC = {float(comp_df.loc[best_overall, 'CV_PR_AUC']):.4f}` "
            f"(vs. best classical `{best_classical}`: `{delta_roc:+.4f}` ROC-AUC, `{delta_pr:+.4f}` PR-AUC)."
        )
        justification = (
            f"### Which model is best and why?\n\n"
            f"1. **Out-of-sample discrimination (stratified {k}-fold CV):** "
            f"The overall winner is **`{best_overall}`** (`CV_ROC_AUC = {float(comp_df.loc[best_overall, 'CV_ROC_AUC']):.4f}`, "
            f"`CV_PR_AUC = {float(comp_df.loc[best_overall, 'CV_PR_AUC']):.4f}`, `Brier = {float(comp_df.loc[best_overall, 'Brier']):.4f}`). "
            f"Top `CV_PR_AUC` is **`{best_pr}`** (`{float(comp_df.loc[best_pr, 'CV_PR_AUC']):.4f}`) and best calibration (`Brier`) is **`{best_cal}`** (`{float(comp_df.loc[best_cal, 'Brier']):.4f}`).\n"
            f"2. **Structural limitation & monotone invariance of SLR, GOR1, and GOR2 on binary cancer outcomes (`0/1`):** "
            f"They fit an unbounded line $Y = MX + C$ on a single predictor; by rank invariance, any line with the same slope sign ranks patients identically (`CV_ROC_AUC` ≈ `{float(comp_df.loc['SLR', 'CV_ROC_AUC']):.4f}`), so switching among SLR, GOR1, and GOR2 cannot improve clinical discrimination. Furthermore: "
            f"{gor2_msg} Meanwhile, probabilistic AI models guarantee **0.0% invalid probabilities outside `[0, 1]`**.\n"
            f"3. {multi_adv}\n"
            f"4. **Practical recommendation:**\n"
            f"   - For **maximum predictive accuracy**: choose **`{best_overall}`**.\n"
            f"   - For an **explicit interpretable equation with valid probabilities in `(0, 1)`**: choose **`Ecuación Múltiple (L2)`** (`CV_ROC_AUC = {eq_l2_roc:.4f}`, `CV_PR_AUC = {eq_l2_pr:.4f}`).\n"
            f"   - **`SLR`, `GOR1`, `GOR2`, and `AI-EIV` ($Y = MX + C$)** belong to **continuous bivariate EIV regression** (tab 5), not binary cancer classification."
        )

    md_table_lines = [
        "| Modelo | Familia | Variables | CV_ROC_AUC | CV_PR_AUC | Brier | RMSE_raw | Fuera [0,1] (%) | Ecuación |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for m_idx, r_m in comp_df.iterrows():
        md_table_lines.append(
            f"| {m_idx} | {r_m['family']} | {r_m['n_vars']} | {r_m['CV_ROC_AUC']:.4f} | "
            f"{r_m['CV_PR_AUC']:.4f} | {r_m['Brier']:.4f} | {r_m['RMSE_raw']:.4f} | "
            f"{r_m['Out_of_01_pct']:.1f}% | `{r_m['Equation']}` |"
        )

    md_report = "\n".join(
        [
            f"# {'Comparativa: Ecuación Cáncer UCI vs SLR, GOR2, GOR1 y AI-EIV' if not is_en else 'Comparison: UCI Cancer Models vs SLR, GOR2, GOR1 & AI-EIV'}",
            "",
            verdict_title,
            "",
            "\n".join(md_table_lines),
            "",
            justification,
        ]
    )

    # Curvas de tendencia sobre X (los 7 modelos) y curvas de ganancia acumulada OOF
    x_all_imp = np.where(np.isnan(x_raw), med_tr, x_raw)
    x_lo = float(np.min(x_all_imp))
    x_hi = float(np.percentile(x_all_imp, 98))
    if x_hi <= x_lo:
        x_hi = float(np.max(x_all_imp))
    if x_hi <= x_lo:
        x_hi = x_lo + 1.0
    grid_x = np.linspace(x_lo, x_hi, 100)

    trend_curves: Dict[str, NDArray[np.float64]] = {}
    for name, obj in biv_models.items():
        trend_curves[name] = np.asarray(obj.predict(grid_x), dtype=float)

    # Perfil de respuesta (PDP en medianas) para Ecuación Múltiple, Random Forest y GBDT
    feat_names = list(report.equation.feature_names)
    X_grid = np.tile(report.equation.medians, (grid_x.size, 1))
    if ref_x_col in feat_names:
        ref_idx = feat_names.index(ref_x_col)
        X_grid[:, ref_idx] = grid_x

    X_all_sel_raw = np.column_stack(
        [pd.to_numeric(data[c], errors="coerce").to_numpy(dtype=float) for c in feat_names]
    )
    X_tr_sel_imp = np.where(np.isnan(X_all_sel_raw[tr_idx]), report.equation.medians[None, :], X_all_sel_raw[tr_idx])

    trend_curves["Ecuación Múltiple (L2)"] = report.equation.predict_proba(X_grid)
    trend_curves["Random Forest"] = _fit_predict_rf_binary(
        X_tr_sel_imp, y_tr, X_grid, n_estimators=50, max_depth=5, seed=int(seed)
    )
    trend_curves["GBDT (SHAP)"] = _fit_predict_gbdt_binary(
        X_tr_sel_imp, y_tr, X_grid, n_estimators=45, learning_rate=0.08, max_depth=3
    )

    empirical_bins = _empirical_rate_bins(x_all_imp, y_all, max_bins=8)

    gains_curves: Dict[str, Tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    for name in ("SLR", "GOR2", "GOR1", "AI-EIV"):
        gains_curves[name] = _cumulative_gains(y_all, oof_biv[name])
    for m_name in ("Ecuación Múltiple (L2)", "Random Forest", "GBDT (SHAP)"):
        if m_name in report.oof_probs:
            gains_curves[m_name] = _cumulative_gains(y_all, report.oof_probs[m_name])
        elif m_name in report.test_probs:
            gains_curves[m_name] = _cumulative_gains(report.y_test, report.test_probs[m_name])

    return CancerVsGORComparison(
        target_col=target_col,
        bivariate_x_col=ref_x_col,
        n_selected_features=report.n_features,
        eta=float(eta),
        comparison_table=comp_df,
        best_model=best_overall,
        best_discriminative_model=best_disc,
        best_calibrated_model=best_cal,
        best_classical_model=best_classical,
        gor2_collapsed=gor2_collapsed,
        verdict_title=verdict_title,
        justification_markdown=justification,
        markdown_report=md_report,
        trend_x_grid=grid_x,
        trend_curves=trend_curves,
        empirical_bins=empirical_bins,
        gains_curves=gains_curves,
    )
