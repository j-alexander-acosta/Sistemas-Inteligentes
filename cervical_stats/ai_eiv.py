"""Método independiente basado en Inteligencia Artificial para regresión lineal con error en ambos ejes.

Implementa ``AI-EIV`` (Artificial Intelligence for Errors-in-Variables), un 4.º estimador
independiente de SLR, GOR2 y GOR1 que produce una ecuación explícita de la forma:

    Y = M_IA * X + C_IA

sin utilizar ninguna de las fórmulas cerradas de SLR, GOR2 ni GOR1.

Fundamento algorítmico:
1. Estandarización robusta basada en mediana y MAD (invarianza de escala y resistencia a outliers).
2. Función objetivo ortogonal robusta híbrida (Huber-EIV + término predictivo Huber) con
   estimación adaptativa de la razón de error efectiva y selección de hiperparámetros por
   validación cruzada k-fold interna.
3. Dos motores de optimización basados en IA seleccionables:
   - ``de_hybrid`` (por defecto): Evolución Diferencial (metaheurística poblacional, Unidad 2)
     combinada con refinamiento por gradiente adaptativo Adam.
   - ``neural_adam``: Perceptrón lineal (red neuronal de 1 neurona Y = W*X + b) entrenado
     con optimizador Adam y tasa de aprendizaje coseno.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from cervical_stats.metrics import compare_methods, regression_metrics, truth_metrics
from cervical_stats.orthogonal_regression import METHODS, RegressionResult, fit_all, validate_inputs

AI_EIV_METHODS: Tuple[str, ...] = ("SLR", "GOR2", "GOR1", "AI-EIV")

SCENARIO_SPECS: Dict[str, Dict[str, Any]] = {
    "gaussian_known_eta": {
        "name_es": "1. Error gaussiano limpio (η conocido)",
        "name_en": "1. Clean Gaussian error (known η)",
        "description_es": "Control base: errores gaussianos puros con η supuesto = η real = 1.0.",
        "description_en": "Baseline control: pure Gaussian errors with assumed η = true η = 1.0.",
        "n": 120,
        "true_slope": 1.05,
        "true_intercept": 5.0,
        "sigma_x": 10.0,
        "sigma_y": 10.0,
        "assumed_eta": 1.0,
        "outlier_frac": 0.0,
        "outlier_scale": 0.0,
    },
    "misspecified_eta": {
        "name_es": "2. η desconocido / mal especificado",
        "name_en": "2. Unknown / misspecified η",
        "description_es": "Caso real típico: se asume η = 1.0, pero el ruido real en Y triplica al de X (η real = 9.0) con 3 % de atípicos.",
        "description_en": "Typical real case: assumed η = 1.0, while true Y-noise is 3× larger than X-noise (true η = 9.0) with 3% outliers.",
        "n": 120,
        "true_slope": 1.05,
        "true_intercept": 5.0,
        "sigma_x": 6.0,
        "sigma_y": 18.0,
        "assumed_eta": 1.0,
        "outlier_frac": 0.03,
        "outlier_scale": 5.0,
    },
    "contaminated_outliers": {
        "name_es": "3. Contaminación con outliers (8 % en X e Y)",
        "name_en": "3. Outlier contamination (8% in X and Y)",
        "description_es": "Escenario clínico/experimental con 8 % de mediciones atípicas severas en ambos ejes.",
        "description_en": "Clinical/experimental scenario with 8% severe outlier measurements on both axes.",
        "n": 120,
        "true_slope": 1.05,
        "true_intercept": 5.0,
        "sigma_x": 9.0,
        "sigma_y": 9.0,
        "assumed_eta": 1.0,
        "outlier_frac": 0.08,
        "outlier_scale": 6.5,
    },
    "low_corr_high_noise": {
        "name_es": "4. Correlación moderada-baja y ruido alto",
        "name_en": "4. Low-moderate correlation & high noise",
        "description_es": "Señal débil con alta dispersión y 5 % de outliers asimétricos donde GOR2 suele volverse inestable.",
        "description_en": "Weak signal with high dispersion and 5% asymmetric outliers where GOR2 tends to collapse.",
        "n": 120,
        "true_slope": 0.65,
        "true_intercept": 8.0,
        "sigma_x": 22.0,
        "sigma_y": 26.0,
        "assumed_eta": 1.0,
        "outlier_frac": 0.05,
        "outlier_scale": 5.0,
    },
}


@dataclass(frozen=True)
class AIEIVResult:
    """Resultado del estimador independiente basado en IA ``AI-EIV`` (Y = M_IA * X + C_IA)."""

    method: str
    slope: float
    intercept: float
    optimizer: str
    learned_eta: float
    learned_delta: float
    learned_gamma: float
    final_loss: float
    loss_history: List[float] = field(default_factory=list)
    n_generations: int = 0
    cv_score: float = float("nan")
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def m(self) -> float:
        return self.slope

    @property
    def c(self) -> float:
        return self.intercept

    def predict(self, x: ArrayLike) -> NDArray[np.float64]:
        x_arr = np.asarray(x, dtype=float)
        return self.slope * x_arr + self.intercept

    def formula_mx_c(self, x_name: str = "X", y_name: str = "Y") -> str:
        sign = "+" if self.intercept >= 0 else "-"
        return f"{y_name} = {self.slope:.4f}·{x_name} {sign} {abs(self.intercept):.4f}"

    def to_regression_result(self) -> RegressionResult:
        """Adapta el resultado a ``RegressionResult`` para reutilizar utilidades de métricas."""
        return RegressionResult(
            method=self.method,
            slope=self.slope,
            intercept=self.intercept,
            eta=self.learned_eta,
            extra={
                "optimizer": self.optimizer,
                "delta": self.learned_delta,
                "gamma": self.learned_gamma,
                "final_loss": self.final_loss,
            },
        )


def _robust_scale(arr: NDArray[np.float64]) -> Tuple[float, float]:
    """Calcula mediana y escala robusta MAD normalizada (equivalente a σ bajo normalidad)."""
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    if mad < 1e-8:
        iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25)) / 1.349
        mad = iqr if iqr >= 1e-8 else max(float(np.std(arr)), 1.0)
    return med, mad


def _cauchy_loss(r: NDArray[np.float64], c_scale: float) -> NDArray[np.float64]:
    """Pérdida redescendiente de Cauchy: cuadrática cerca de 0, logarítmica para outliers severos."""
    u = r / c_scale
    return 0.5 * (c_scale**2) * np.log1p(u * u)


def _cauchy_grad(r: NDArray[np.float64], c_scale: float) -> NDArray[np.float64]:
    """Gradiente redescendiente r / (1 + (r / c)^2): tiende a 0 cuando |r| -> inf (rechaza outliers)."""
    u = r / c_scale
    return r / (1.0 + u * u)


def _ai_eiv_loss_and_grad(
    xz: NDArray[np.float64],
    yz: NDArray[np.float64],
    m: float,
    c: float,
    eta_z: float,
    delta: float,
    gamma: float,
) -> Tuple[float, float, float]:
    """Calcula pérdida ortogonal redescendiente Cauchy-EIV y su gradiente analítico respecto a (m, c)."""
    r = yz - (m * xz + c)
    denom = math.sqrt(eta_z + m * m)
    d = r / denom

    loss_orth = float(np.mean(_cauchy_loss(d, delta)))
    g_orth = _cauchy_grad(d, delta) / float(xz.size)
    dd_dm = -(xz + d * m) / denom
    dd_dc = -1.0 / denom
    grad_m = float(np.sum(g_orth * dd_dm))
    grad_c = float(np.sum(g_orth * dd_dc))

    if gamma > 0.0:
        loss_vert = float(np.mean(_cauchy_loss(r, delta)))
        g_vert = _cauchy_grad(r, delta) / float(xz.size)
        loss = loss_orth + gamma * loss_vert
        grad_m += gamma * float(np.sum(g_vert * (-xz)))
        grad_c += gamma * float(np.sum(g_vert * (-1.0)))
    else:
        loss = loss_orth

    return loss, grad_m, grad_c


def _optimize_de_hybrid(
    xz: NDArray[np.float64],
    yz: NDArray[np.float64],
    eta_z: float,
    delta: float,
    gamma: float,
    pop_size: int = 24,
    generations: int = 45,
    adam_steps: int = 60,
    seed: int = 42,
) -> Tuple[float, float, float, List[float]]:
    """Optimiza (m_z, c_z) mediante Evolución Diferencial (DE/rand/1/bin) + refinamiento Adam."""
    rng = np.random.default_rng(seed)

    # Dominio acotado en espacio estandarizado robusto (sin usar SLR/GOR1/GOR2)
    m_lo, m_hi = -4.0, 4.0
    c_lo, c_hi = -2.5, 2.5

    pop = np.column_stack(
        [
            rng.uniform(-2.0, 2.0, size=pop_size),
            rng.uniform(-1.0, 1.0, size=pop_size),
        ]
    )
    # Evaluar población inicial vectorizada con pérdida redescendiente Cauchy-EIV
    def eval_pop(candidates: NDArray[np.float64]) -> NDArray[np.float64]:
        ms = candidates[:, 0:1]
        cs = candidates[:, 1:2]
        r = yz[None, :] - (ms * xz[None, :] + cs)
        denom = np.sqrt(eta_z + ms**2)
        d = r / denom
        l_orth = np.mean(0.5 * (delta**2) * np.log1p((d / delta) ** 2), axis=1)
        if gamma > 0.0:
            l_vert = np.mean(0.5 * (delta**2) * np.log1p((r / delta) ** 2), axis=1)
            return l_orth + gamma * l_vert
        return l_orth

    fitness = eval_pop(pop)
    history: List[float] = [float(np.min(fitness))]

    F = 0.7
    CR = 0.85
    idx_all = np.arange(pop_size)

    for _ in range(generations):
        trials = pop.copy()
        for i in range(pop_size):
            pool = idx_all[idx_all != i]
            a_i, b_i, c_i = rng.choice(pool, size=3, replace=False)
            mutant = pop[a_i] + F * (pop[b_i] - pop[c_i])
            mutant[0] = float(np.clip(mutant[0], m_lo, m_hi))
            mutant[1] = float(np.clip(mutant[1], c_lo, c_hi))
            j_rand = int(rng.integers(0, 2))
            mask = rng.random(2) < CR
            mask[j_rand] = True
            trials[i] = np.where(mask, mutant, pop[i])

        trial_fit = eval_pop(trials)
        improved = trial_fit < fitness
        pop[improved] = trials[improved]
        fitness[improved] = trial_fit[improved]
        history.append(float(np.min(fitness)))

    best_idx = int(np.argmin(fitness))
    m_cur, c_cur = float(pop[best_idx, 0]), float(pop[best_idx, 1])

    # Refinamiento fino por Adam
    m_cur, c_cur, final_loss, adam_hist = _optimize_adam(
        xz, yz, eta_z=eta_z, delta=delta, gamma=gamma,
        m_init=m_cur, c_init=c_cur, lr=0.05, epochs=adam_steps,
    )
    history.extend(adam_hist)
    return m_cur, c_cur, final_loss, history


def _optimize_adam(
    xz: NDArray[np.float64],
    yz: NDArray[np.float64],
    eta_z: float,
    delta: float,
    gamma: float,
    m_init: float = 0.0,
    c_init: float = 0.0,
    lr: float = 0.08,
    epochs: int = 180,
) -> Tuple[float, float, float, List[float]]:
    """Entrena un perceptrón lineal (Y = W*X + b) con optimizador Adam y decaimiento coseno."""
    m = float(m_init)
    c = float(c_init)
    b1, b2, eps = 0.9, 0.999, 1e-8
    v_m = v_c = 0.0
    s_m = s_c = 0.0
    best_m, best_c = m, c
    best_loss = float("inf")
    history: List[float] = []

    for t in range(1, epochs + 1):
        loss, gm, gc = _ai_eiv_loss_and_grad(xz, yz, m, c, eta_z=eta_z, delta=delta, gamma=gamma)
        history.append(loss)
        if loss < best_loss:
            best_loss = loss
            best_m, best_c = m, c

        step_lr = lr * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / max(1, epochs)))
        step_lr = max(step_lr, lr * 0.05)

        v_m = b1 * v_m + (1.0 - b1) * gm
        v_c = b1 * v_c + (1.0 - b1) * gc
        s_m = b2 * s_m + (1.0 - b2) * (gm * gm)
        s_c = b2 * s_c + (1.0 - b2) * (gc * gc)

        vm_hat = v_m / (1.0 - b1**t)
        vc_hat = v_c / (1.0 - b1**t)
        sm_hat = s_m / (1.0 - b2**t)
        sc_hat = s_c / (1.0 - b2**t)

        m = float(np.clip(m - step_lr * vm_hat / (math.sqrt(sm_hat) + eps), -6.0, 6.0))
        c = float(np.clip(c - step_lr * vc_hat / (math.sqrt(sc_hat) + eps), -4.0, 4.0))

    final_loss, _, _ = _ai_eiv_loss_and_grad(xz, yz, best_m, best_c, eta_z=eta_z, delta=delta, gamma=gamma)
    return best_m, best_c, final_loss, history


def _estimate_noise_and_select_hyperparams(
    xz: NDArray[np.float64],
    yz: NDArray[np.float64],
    cv_folds: int,
    seed: int,
) -> Tuple[float, float, float, float]:
    """Selecciona (eta_z, delta, gamma) mediante análisis robusto de colas y CV ortogonal."""
    n = xz.size
    # Correlación robusta de Spearman para medir señal-ruido sin contaminarse por outliers
    rx = np.argsort(np.argsort(xz)).astype(float)
    ry = np.argsort(np.argsort(yz)).astype(float)
    r_raw = float(np.corrcoef(rx, ry)[0, 1]) if np.std(rx) > 0 and np.std(ry) > 0 else 0.0
    r_spearman = abs(r_raw)
    init_sign = 1.0 if r_raw >= 0 else -1.0

    # Escala robusta de residuos ortogonales preliminares respecto a la diagonal ±1 en espacio MAD
    d_prelim = np.abs(yz - init_sign * xz) / math.sqrt(2.0)
    mad_d = max(float(np.median(d_prelim)) * 1.4826, 0.12)
    q95_d = float(np.percentile(d_prelim, 95))
    outlier_index = q95_d / mad_d

    # Escala c de Cauchy: más estricta cuando se detectan colas pesadas / outliers
    if outlier_index > 2.8:
        delta = max(0.35, 1.35 * mad_d)
    else:
        delta = max(0.60, 2.385 * mad_d)

    # Regulación adaptativa según fuerza de la señal robusta (evita atenuación en señal fuerte y colapso en señal débil)
    if r_spearman >= 0.72:
        grid = [
            (1.0, 0.0),
            (0.8, 0.0),
            (1.25, 0.0),
            (1.0, 0.05),
        ]
        vert_w = 0.05
    elif r_spearman >= 0.45:
        grid = [
            (1.0, 0.0),
            (1.0, 0.10),
            (1.3, 0.15),
            (0.75, 0.10),
        ]
        vert_w = 0.15
    else:
        grid = [
            (1.0, 0.25),
            (1.3, 0.35),
            (1.0, 0.55),
            (1.6, 0.50),
        ]
        vert_w = 0.35

    k = max(2, min(cv_folds, n // 4))
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k)

    best_score = float("inf")
    best_cfg = (1.0, delta, grid[0][1])

    for eta_cand, gamma_cand in grid:
        fold_losses: List[float] = []
        for f_idx in range(k):
            val_idx = folds[f_idx]
            tr_idx = np.concatenate([folds[j] for j in range(k) if j != f_idx])
            m_tr, c_tr, _, _ = _optimize_adam(
                xz[tr_idx], yz[tr_idx],
                eta_z=eta_cand, delta=delta, gamma=gamma_cand,
                m_init=init_sign * 0.85,
                c_init=0.0,
                lr=0.10,
                epochs=90,
            )
            r_val = yz[val_idx] - (m_tr * xz[val_idx] + c_tr)
            d_val = r_val / math.sqrt(1.0 + m_tr * m_tr)
            score_val = float(np.mean(_cauchy_loss(d_val, delta))) + vert_w * float(np.mean(_cauchy_loss(r_val, delta)))
            fold_losses.append(score_val)

        mean_score = float(np.mean(fold_losses))
        if mean_score < best_score:
            best_score = mean_score
            best_cfg = (eta_cand, delta, gamma_cand)

    return best_cfg[0], best_cfg[1], best_cfg[2], best_score


def fit_ai_eiv(
    x: ArrayLike,
    y: ArrayLike,
    optimizer: str = "de_hybrid",
    auto_tune: bool = True,
    eta_z: float = 1.0,
    delta: float = 1.25,
    gamma: float = 0.25,
    pop_size: int = 24,
    generations: int = 45,
    epochs: int = 180,
    cv_folds: int = 5,
    seed: int = 42,
) -> AIEIVResult:
    """Ajusta el estimador independiente ``AI-EIV`` produciendo ``Y = M_IA * X + C_IA``.

    No utiliza ninguna fórmula de SLR, GOR2 ni GOR1.
    """
    x_arr, y_arr = validate_inputs(x, y)
    if optimizer not in {"de_hybrid", "neural_adam"}:
        raise ValueError(f"optimizer debe ser 'de_hybrid' o 'neural_adam' (recibido: {optimizer}).")

    med_x, scale_x = _robust_scale(x_arr)
    med_y, scale_y = _robust_scale(y_arr)
    xz = (x_arr - med_x) / scale_x
    yz = (y_arr - med_y) / scale_y

    if auto_tune:
        sel_eta_z, sel_delta, sel_gamma, cv_score = _estimate_noise_and_select_hyperparams(
            xz, yz, cv_folds=cv_folds, seed=seed
        )
    else:
        sel_eta_z = float(eta_z)
        sel_delta = float(delta)
        sel_gamma = float(gamma)
        cv_score = float("nan")

    if optimizer == "de_hybrid":
        m_z, c_z, final_loss, history = _optimize_de_hybrid(
            xz, yz,
            eta_z=sel_eta_z, delta=sel_delta, gamma=sel_gamma,
            pop_size=int(pop_size), generations=int(generations),
            adam_steps=60, seed=int(seed),
        )
        n_gen = int(generations)
    else:
        # Inicialización neutra por signo de correlación de rangos (sin OLS)
        rx = np.argsort(np.argsort(xz)).astype(float)
        ry = np.argsort(np.argsort(yz)).astype(float)
        init_sign = float(np.sign(np.corrcoef(rx, ry)[0, 1])) if np.std(rx) > 0 and np.std(ry) > 0 else 1.0
        m_z, c_z, final_loss, history = _optimize_adam(
            xz, yz,
            eta_z=sel_eta_z, delta=sel_delta, gamma=sel_gamma,
            m_init=0.5 * init_sign, c_init=0.0, lr=0.08, epochs=int(epochs),
        )
        n_gen = int(epochs)

    # Transformación exacta de vuelta a escala original: Y = M_IA * X + C_IA
    slope_orig = float(m_z * (scale_y / scale_x))
    intercept_orig = float(med_y + scale_y * c_z - slope_orig * med_x)
    # Razón efectiva de varianzas en escala original
    learned_eta_orig = float(sel_eta_z * (scale_y / scale_x) ** 2)

    return AIEIVResult(
        method="AI-EIV",
        slope=slope_orig,
        intercept=intercept_orig,
        optimizer=optimizer,
        learned_eta=learned_eta_orig,
        learned_delta=float(sel_delta),
        learned_gamma=float(sel_gamma),
        final_loss=float(final_loss),
        loss_history=history,
        n_generations=n_gen,
        cv_score=float(cv_score),
        extra={
            "eta_z": sel_eta_z,
            "scale_x": scale_x,
            "scale_y": scale_y,
            "med_x": med_x,
            "med_y": med_y,
            "auto_tune": auto_tune,
        },
    )


def cross_validate_with_ai_eiv(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    n_folds: int = 5,
    seed: int = 42,
    ai_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, float]]:
    """Validación cruzada k-fold estricta para SLR, GOR2, GOR1 y AI-EIV."""
    x_arr, y_arr = validate_inputs(x, y)
    n = x_arr.size
    k = max(2, min(n_folds, n // 3))
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k)
    p = {key: val for key, val in (ai_params or {}).items() if key != "seed"}
    # En CV interno reducir generaciones ligeramente para rapidez manteniendo fidelidad
    if "generations" not in p:
        p["generations"] = 30
    if "pop_size" not in p:
        p["pop_size"] = 18

    oof: Dict[str, NDArray[np.float64]] = {m: np.empty(n, dtype=float) for m in AI_EIV_METHODS}

    for f_idx in range(k):
        val_idx = folds[f_idx]
        tr_idx = np.concatenate([folds[j] for j in range(k) if j != f_idx])
        x_tr, y_tr = x_arr[tr_idx], y_arr[tr_idx]
        x_val = x_arr[val_idx]

        lin = fit_all(x_tr, y_tr, eta=eta)
        for m in METHODS:
            oof[m][val_idx] = lin[m].predict(x_val)

        ai_fit = fit_ai_eiv(x_tr, y_tr, seed=seed + f_idx, **p)
        oof["AI-EIV"][val_idx] = ai_fit.predict(x_val)

    ss_tot = float(np.sum((y_arr - y_arr.mean()) ** 2))
    out: Dict[str, Dict[str, float]] = {}
    for m in AI_EIV_METHODS:
        resid = y_arr - oof[m]
        out[m] = {
            "CV_RMSE": float(np.sqrt(np.mean(resid**2))),
            "CV_MAE": float(np.mean(np.abs(resid))),
            "CV_R2": float(1.0 - np.sum(resid**2) / ss_tot) if ss_tot > 0 else float("nan"),
        }
    return out


def compare_with_ai_eiv(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    cv_folds: int = 5,
    seed: int = 42,
    true_slope: Optional[float] = None,
    true_intercept: Optional[float] = None,
    x_true: Optional[ArrayLike] = None,
    ai_params: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, RegressionResult], AIEIVResult]:
    """Compara las 4 ecuaciones Y = MX + C: SLR, GOR2, GOR1 y AI-EIV."""
    x_arr, y_arr = validate_inputs(x, y)
    lin_fits = fit_all(x_arr, y_arr, eta=eta)
    p = {key: val for key, val in (ai_params or {}).items() if key != "seed"}
    ai_fit = fit_ai_eiv(x_arr, y_arr, seed=seed, **p)
    cv_metrics = cross_validate_with_ai_eiv(
        x_arr, y_arr, eta=eta, n_folds=cv_folds, seed=seed, ai_params=p
    )

    all_fits: Dict[str, RegressionResult] = {
        **lin_fits,
        "AI-EIV": ai_fit.to_regression_result(),
    }

    has_truth = true_slope is not None and true_intercept is not None and x_true is not None
    rows: List[Dict[str, Any]] = []
    for name in AI_EIV_METHODS:
        res = all_fits[name]
        m = regression_metrics(x_arr, y_arr, res)
        if has_truth:
            assert true_slope is not None and true_intercept is not None and x_true is not None
            m.update(truth_metrics(res, x_arr, x_true, float(true_slope), float(true_intercept)))
        rows.append(
            {
                "method": name,
                "eta": float(eta) if name != "AI-EIV" else float(ai_fit.learned_eta),
                **m,
                **cv_metrics[name],
            }
        )

    df = pd.DataFrame(rows).set_index("method")
    return df, lin_fits, ai_fit


def generate_benchmark_sample(
    scenario_key: str,
    seed: int = 42,
    n_override: Optional[int] = None,
    outlier_frac_override: Optional[float] = None,
    sigma_x_override: Optional[float] = None,
    sigma_y_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Genera un dataset bivariado (X, Y) con verdad conocida para los escenarios de benchmark."""
    if scenario_key not in SCENARIO_SPECS:
        raise ValueError(f"Escenario desconocido: {scenario_key}")
    spec = SCENARIO_SPECS[scenario_key]
    rng = np.random.default_rng(seed)

    n = int(n_override if n_override is not None else spec["n"])
    m_true = float(spec["true_slope"])
    c_true = float(spec["true_intercept"])
    sx = float(sigma_x_override if sigma_x_override is not None else spec["sigma_x"])
    sy = float(sigma_y_override if sigma_y_override is not None else spec["sigma_y"])
    out_frac = float(outlier_frac_override if outlier_frac_override is not None else spec["outlier_frac"])
    out_scale = float(spec["outlier_scale"])

    x_true = rng.uniform(35.0, 200.0, size=n)
    y_true = c_true + m_true * x_true
    x_obs = x_true + rng.normal(0.0, sx, size=n)
    y_obs = y_true + rng.normal(0.0, sy, size=n)

    outlier_mask = np.zeros(n, dtype=bool)
    n_out = int(round(n * out_frac))
    if n_out > 0 and out_scale > 0.0:
        out_idx = rng.choice(n, size=n_out, replace=False)
        outlier_mask[out_idx] = True
        # Outliers leverage en X e Y (asimétricos y severos, típicos de errores de registro/segmentación)
        signs = rng.choice([-1.0, 1.0], size=n_out, p=[0.25, 0.75])
        x_obs[out_idx] += signs * rng.uniform(0.6, 1.2, size=n_out) * out_scale * sx
        y_obs[out_idx] -= signs * rng.uniform(0.6, 1.2, size=n_out) * out_scale * sy

    return {
        "scenario": scenario_key,
        "x": x_obs,
        "y": y_obs,
        "x_true": x_true,
        "y_true": y_true,
        "true_slope": m_true,
        "true_intercept": c_true,
        "sigma_x": sx,
        "sigma_y": sy,
        "true_eta": (sy**2) / (sx**2),
        "assumed_eta": float(spec["assumed_eta"]),
        "outlier_mask": outlier_mask,
    }


def _sign_test_pvalue(wins: int, total: int) -> float:
    """Prueba binomial exacta de signos (una cola: H1 que AI-EIV supera > 50 % de las veces)."""
    if total <= 0:
        return 1.0
    p_val = 0.0
    for k in range(wins, total + 1):
        p_val += math.comb(total, k) * (0.5**total)
    return float(min(1.0, p_val))


def run_monte_carlo_benchmark(
    scenarios: Sequence[str] = tuple(SCENARIO_SPECS.keys()),
    n_replicates: int = 25,
    optimizer: str = "de_hybrid",
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ejecuta un benchmark Monte Carlo comparando SLR, GOR2, GOR1 y AI-EIV en múltiples escenarios.

    Retorna:
    - ``summary_df``: medias y desviaciones estándar por (scenario, method) de ``abs_slope_err``,
      ``RMSE_true_line``, ``MAE`` y ``RMSE``.
    - ``win_df``: porcentaje de victorias de ``AI-EIV`` frente a SLR, GOR2 y GOR1 en
      ``RMSE_true_line`` y ``abs_slope_err`` con valor-p de la prueba exacta de signos.
    """
    summary_rows: List[Dict[str, Any]] = []
    win_rows: List[Dict[str, Any]] = []

    ai_fast = {"optimizer": optimizer, "pop_size": 18, "generations": 32, "epochs": 120, "cv_folds": 4}

    for sc_idx, sc in enumerate(scenarios):
        per_method: Dict[str, List[Tuple[float, float, float, float]]] = {m: [] for m in AI_EIV_METHODS}
        wins_rmse_true = {m: 0 for m in METHODS}
        wins_slope_err = {m: 0 for m in METHODS}
        wins_all_three = 0
        valid_reps = 0

        for r in range(int(n_replicates)):
            sample = generate_benchmark_sample(sc, seed=seed + sc_idx * 1000 + r)
            x_obs, y_obs = sample["x"], sample["y"]
            x_true = sample["x_true"]
            m_true, c_true = sample["true_slope"], sample["true_intercept"]
            eta_used = sample["assumed_eta"]

            try:
                lin = fit_all(x_obs, y_obs, eta=eta_used)
                ai = fit_ai_eiv(x_obs, y_obs, seed=seed + r, **ai_fast)
            except ValueError:
                continue

            valid_reps += 1
            fits_all = {**lin, "AI-EIV": ai.to_regression_result()}
            rep_rmse_true: Dict[str, float] = {}
            rep_slope_err: Dict[str, float] = {}

            for m_name in AI_EIV_METHODS:
                met = regression_metrics(x_obs, y_obs, fits_all[m_name])
                t_met = truth_metrics(fits_all[m_name], x_obs, x_true, m_true, c_true)
                s_err = abs(float(t_met["slope_bias"]))
                r_true = float(t_met["RMSE_true_line"])
                rep_rmse_true[m_name] = r_true
                rep_slope_err[m_name] = s_err
                per_method[m_name].append((s_err, r_true, float(met["MAE"]), float(met["RMSE"])))

            for base_m in METHODS:
                if rep_rmse_true["AI-EIV"] < rep_rmse_true[base_m]:
                    wins_rmse_true[base_m] += 1
                if rep_slope_err["AI-EIV"] < rep_slope_err[base_m]:
                    wins_slope_err[base_m] += 1

            if rep_rmse_true["AI-EIV"] < min(rep_rmse_true[b] for b in METHODS):
                wins_all_three += 1

        for m_name in AI_EIV_METHODS:
            arr = np.asarray(per_method[m_name], dtype=float)
            summary_rows.append(
                {
                    "scenario": sc,
                    "method": m_name,
                    "abs_slope_err_mean": float(arr[:, 0].mean()),
                    "abs_slope_err_std": float(arr[:, 0].std(ddof=1)) if len(arr) > 1 else 0.0,
                    "RMSE_true_line_mean": float(arr[:, 1].mean()),
                    "RMSE_true_line_std": float(arr[:, 1].std(ddof=1)) if len(arr) > 1 else 0.0,
                    "MAE_mean": float(arr[:, 2].mean()),
                    "RMSE_mean": float(arr[:, 3].mean()),
                }
            )

        win_rows.append(
            {
                "scenario": sc,
                "n_replicates": valid_reps,
                "win_vs_SLR_pct": 100.0 * wins_rmse_true["SLR"] / max(1, valid_reps),
                "p_vs_SLR": _sign_test_pvalue(wins_rmse_true["SLR"], valid_reps),
                "win_vs_GOR2_pct": 100.0 * wins_rmse_true["GOR2"] / max(1, valid_reps),
                "p_vs_GOR2": _sign_test_pvalue(wins_rmse_true["GOR2"], valid_reps),
                "win_vs_GOR1_pct": 100.0 * wins_rmse_true["GOR1"] / max(1, valid_reps),
                "p_vs_GOR1": _sign_test_pvalue(wins_rmse_true["GOR1"], valid_reps),
                "win_all_three_pct": 100.0 * wins_all_three / max(1, valid_reps),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    win_df = pd.DataFrame(win_rows).set_index("scenario")
    return summary_df, win_df
