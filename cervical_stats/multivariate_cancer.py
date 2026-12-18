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
from dataclasses import dataclass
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


def fit_multivariate_cancer_models(
    df: Optional[pd.DataFrame] = None,
    target_col: str = "Biopsy",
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
    """Ajusta la ecuación múltiple de predicción de cáncer y la compara con RF y GBDT en UCI."""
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
    excluded = set(DIAGNOSTIC_COLS)
    if drop_high_missing:
        excluded |= set(HIGH_MISSING_COLS)

    feature_cols = [c for c in data.columns if c not in excluded]
    # Eliminar columnas completamente constantes o vacías
    clean_features: List[str] = []
    for c in feature_cols:
        col_vals = pd.to_numeric(data[c], errors="coerce")
        if col_vals.notna().sum() >= 10 and col_vals.nunique(dropna=True) >= 2:
            clean_features.append(c)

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
    )
