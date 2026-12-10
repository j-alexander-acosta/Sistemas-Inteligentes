"""Regresión lineal con error de medición en ambos ejes: SLR, GOR2 y GOR1.

Este módulo contiene exclusivamente la lógica estadística. No lee archivos ni
genera datos: recibe dos vectores continuos observados ``X`` e ``Y`` y la razón
de varianzas de error ``eta = sigma_y^2 / sigma_x^2``.

Métodos implementados
---------------------
1. **SLR** (Standard Least-Squares Regression): mínimos cuadrados ordinarios de
   ``Y`` sobre ``X``. Supone que ``X`` se mide sin error.
2. **GOR2** (General Orthogonal Regression convencional, regresión de Deming):

   .. math::

       \\beta_1 = \\frac{S_y^2 - \\eta S_x^2
                 + \\sqrt{(S_y^2 - \\eta S_x^2)^2 + 4\\eta S_{xy}^2}}{2 S_{xy}},
       \\qquad \\beta_0 = \\bar{Y} - \\beta_1 \\bar{X}

3. **GOR1** (GOR modificada, Das et al., 2018, *BSSA*):

   a. Proyección ortogonal ponderada de ``X`` sobre la recta GOR2:
      ``x_i = X_i + beta1 (Y_i - beta1 X_i - beta0) / (eta + beta1^2)``.
   b. SLR de ``x_i`` sobre ``X_i``: ``x_i = a X_i + b``.
   c. Parámetros finales sobre ``X`` observado:
      ``beta1_GOR1 = beta1 * a`` y ``beta0_GOR1 = beta1 * b + beta0``.

Notas
-----
* Las varianzas y la covarianza muestrales se calculan con el mismo divisor
  (``n - 1``); como la pendiente GOR2 es un cociente, el divisor se cancela.
* Las tres rectas pasan por el centroide ``(X̄, Ȳ)``.
* Algebraicamente, ``beta1_GOR1 = beta1 (eta + beta1 b_SLR) / (eta + beta1^2)``,
  de modo que (si ``S_xy > 0``) la pendiente GOR1 siempre queda entre SLR y GOR2.

Referencia
----------
Das, R., Wason, H. R., Gonzalez, G., Sharma, M. L., Choudhury, D., Lindholm, C.,
Roy, N., & Salazar, P. (2018). Earthquake magnitude conversion problem.
*Bulletin of the Seismological Society of America*, 108(4), 1995-2007.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

METHODS: Tuple[str, ...] = ("SLR", "GOR2", "GOR1")
"""Orden canónico de los métodos en todas las salidas del módulo."""

_EPS = 1e-12


@dataclass(frozen=True)
class RegressionResult:
    """Resultado de un ajuste lineal ``Y = intercept + slope * X``.

    Attributes:
        method: Nombre del método (``"SLR"``, ``"GOR2"`` o ``"GOR1"``).
        slope: Pendiente estimada.
        intercept: Intercepto estimado.
        eta: Razón de varianzas de error usada (``None`` para SLR).
        extra: Parámetros auxiliares (p. ej. ``a`` y ``b`` en GOR1).
    """

    method: str
    slope: float
    intercept: float
    eta: Optional[float] = None
    extra: Dict[str, float] = field(default_factory=dict)

    def predict(self, x: ArrayLike) -> NDArray[np.float64]:
        """Evalúa la recta ajustada en los valores ``x``."""
        return self.intercept + self.slope * np.asarray(x, dtype=float)


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


def validate_inputs(x: ArrayLike, y: ArrayLike) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convierte y valida un par de vectores observados.

    Args:
        x: Variable observada en el eje horizontal.
        y: Variable observada en el eje vertical.

    Returns:
        Tupla ``(x, y)`` como arreglos ``float64`` unidimensionales.

    Raises:
        ValueError: Si las longitudes difieren, hay menos de 3 pares, existen
            valores no finitos o ``x`` es constante.
    """
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    if x_arr.shape != y_arr.shape:
        raise ValueError(f"X e Y deben tener la misma longitud ({x_arr.size} != {y_arr.size}).")
    if x_arr.size < 3:
        raise ValueError("Se requieren al menos 3 pares de observaciones.")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("X e Y contienen valores NaN o infinitos; límpielos antes de ajustar.")
    if np.var(x_arr) < _EPS:
        raise ValueError("X es constante; la regresión no está definida.")
    return x_arr, y_arr


def _validate_eta(eta: float) -> float:
    eta = float(eta)
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError(f"eta debe ser un número finito y positivo (recibido: {eta}).")
    return eta


def sample_moments(x: ArrayLike, y: ArrayLike) -> Dict[str, float]:
    """Calcula medias, varianzas y covarianza muestrales (divisor ``n - 1``)."""
    x_arr, y_arr = validate_inputs(x, y)
    cov = np.cov(x_arr, y_arr, ddof=1)
    return {
        "mean_x": float(x_arr.mean()),
        "mean_y": float(y_arr.mean()),
        "s2_x": float(cov[0, 0]),
        "s2_y": float(cov[1, 1]),
        "s_xy": float(cov[0, 1]),
    }


# ---------------------------------------------------------------------------
# Métodos de regresión
# ---------------------------------------------------------------------------


def fit_slr(x: ArrayLike, y: ArrayLike) -> RegressionResult:
    """Regresión por mínimos cuadrados ordinarios de ``Y`` sobre ``X`` (SLR)."""
    m = sample_moments(x, y)
    slope = m["s_xy"] / m["s2_x"]
    intercept = m["mean_y"] - slope * m["mean_x"]
    return RegressionResult("SLR", float(slope), float(intercept))


def fit_gor2(x: ArrayLike, y: ArrayLike, eta: float = 1.0) -> RegressionResult:
    """Regresión ortogonal general convencional (GOR2 / Deming).

    Args:
        x: Variable observada con error (varianza de error ``sigma_x^2``).
        y: Variable observada con error (varianza de error ``sigma_y^2``).
        eta: Razón ``sigma_y^2 / sigma_x^2``. ``eta = 1`` equivale a la
            regresión ortogonal (total least squares) clásica.

    Raises:
        ValueError: Si ``S_xy`` es (numéricamente) cero: la pendiente GOR2 no
            está identificada cuando ``X`` e ``Y`` no covarían.
    """
    eta = _validate_eta(eta)
    m = sample_moments(x, y)
    s2x, s2y, sxy = m["s2_x"], m["s2_y"], m["s_xy"]
    if abs(sxy) < _EPS * max(1.0, s2x, s2y):
        raise ValueError("S_xy ≈ 0: la pendiente GOR2 no está definida.")
    diff = s2y - eta * s2x
    slope = (diff + np.sqrt(diff**2 + 4.0 * eta * sxy**2)) / (2.0 * sxy)
    intercept = m["mean_y"] - slope * m["mean_x"]
    return RegressionResult("GOR2", float(slope), float(intercept), eta=eta)


def gor1_projection(
    x: ArrayLike, y: ArrayLike, slope: float, intercept: float, eta: float = 1.0
) -> NDArray[np.float64]:
    """Proyección ortogonal ponderada de ``X`` sobre una recta (paso 1 de GOR1).

    ``x_i = X_i + slope * (Y_i - slope * X_i - intercept) / (eta + slope^2)``

    Corresponde a la estimación de máxima verosimilitud del valor verdadero de
    ``X`` bajo errores gaussianos con razón de varianzas ``eta``.
    """
    x_arr, y_arr = validate_inputs(x, y)
    eta = _validate_eta(eta)
    residual = y_arr - slope * x_arr - intercept
    return x_arr + slope * residual / (eta + slope**2)


def fit_gor1(x: ArrayLike, y: ArrayLike, eta: float = 1.0) -> RegressionResult:
    """GOR modificada (GOR1) de Das et al. (2018), expresada sobre ``X`` observado.

    Pasos: (1) ajustar GOR2; (2) proyectar ``X`` sobre la recta GOR2;
    (3) SLR ``x_proj = a X + b``; (4) ``slope = beta1 a``,
    ``intercept = beta1 b + beta0``.
    """
    x_arr, y_arr = validate_inputs(x, y)
    gor2 = fit_gor2(x_arr, y_arr, eta)
    x_proj = gor1_projection(x_arr, y_arr, gor2.slope, gor2.intercept, eta)
    aux = fit_slr(x_arr, x_proj)  # x_proj = a * X + b
    a, b = aux.slope, aux.intercept
    slope = gor2.slope * a
    intercept = gor2.slope * b + gor2.intercept
    return RegressionResult(
        "GOR1",
        float(slope),
        float(intercept),
        eta=gor2.eta,
        extra={"a": float(a), "b": float(b), "gor2_slope": gor2.slope, "gor2_intercept": gor2.intercept},
    )


def fit_all(x: ArrayLike, y: ArrayLike, eta: float = 1.0) -> Dict[str, RegressionResult]:
    """Ajusta SLR, GOR2 y GOR1 sobre el mismo par de vectores.

    Returns:
        Diccionario ``{"SLR": ..., "GOR2": ..., "GOR1": ...}``.
    """
    x_arr, y_arr = validate_inputs(x, y)
    return {
        "SLR": fit_slr(x_arr, y_arr),
        "GOR2": fit_gor2(x_arr, y_arr, eta),
        "GOR1": fit_gor1(x_arr, y_arr, eta),
    }


class OrthogonalRegressionComparator:
    """Interfaz orientada a objetos para comparar SLR, GOR2 y GOR1.

    Example:
        >>> comp = OrthogonalRegressionComparator(eta=1.0).fit(X, Y)
        >>> comp.results_["GOR1"].slope
        >>> comp.metrics()  # DataFrame comparativo
    """

    def __init__(self, eta: float = 1.0) -> None:
        self.eta = _validate_eta(eta)
        self.results_: Dict[str, RegressionResult] = {}
        self._x: Optional[NDArray[np.float64]] = None
        self._y: Optional[NDArray[np.float64]] = None

    def fit(self, x: ArrayLike, y: ArrayLike) -> "OrthogonalRegressionComparator":
        """Ajusta los tres métodos y guarda los resultados en ``results_``."""
        self._x, self._y = validate_inputs(x, y)
        self.results_ = fit_all(self._x, self._y, self.eta)
        return self

    def predict(self, x: ArrayLike, method: str = "GOR1") -> NDArray[np.float64]:
        """Predice ``Y`` a partir de ``X`` con el método indicado."""
        if not self.results_:
            raise RuntimeError("Llame a fit() antes de predict().")
        return self.results_[method].predict(x)

    def metrics(self, **kwargs: object):  # -> pandas.DataFrame
        """Atajo a :func:`cervical_stats.metrics.compare_methods` con los datos ajustados."""
        from cervical_stats.metrics import compare_methods

        if self._x is None or self._y is None:
            raise RuntimeError("Llame a fit() antes de metrics().")
        return compare_methods(self._x, self._y, eta=self.eta, **kwargs)  # type: ignore[arg-type]
