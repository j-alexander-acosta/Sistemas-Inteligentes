"""Generador de datos sintéticos controlados de morfología celular cervical.

Escenario simulado: concordancia entre el **área nuclear medida manualmente**
por un citotecnólogo (``X``) y el **área nuclear segmentada automáticamente**
(``Y``), ambas en µm². El área nuclear verdadera se distribuye uniformemente
entre 40 y 200 µm² (desde núcleos intermedios normales hasta núcleos
agrandados de lesiones de alto grado) y ambos instrumentos añaden ruido
gaussiano independiente:

    x_true ~ U(40, 200)
    y_true = true_intercept + true_slope * x_true
    X = x_true + N(0, sigma_x^2)
    Y = y_true + N(0, sigma_y^2)

La razón de varianzas de error verdadera es ``eta = sigma_y^2 / sigma_x^2``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

X_COL = "area_manual_um2"
"""Columna con la variable observada X (área nuclear manual)."""
Y_COL = "area_auto_um2"
"""Columna con la variable observada Y (área nuclear segmentada automáticamente)."""
X_TRUE_COL = "area_true_um2"
Y_TRUE_COL = "area_auto_true_um2"

DEFAULT_SYNTHETIC_CSV = Path(__file__).resolve().parent.parent / "data" / "synthetic" / "cervical_nuclear_area_synthetic.csv"


def generate_synthetic_cervical_data(
    n: int = 100,
    true_slope: float = 1.05,
    true_intercept: float = 5.0,
    sigma_x: float = 8.0,
    sigma_y: float = 8.0,
    seed: int = 42,
    x_range: tuple = (40.0, 200.0),
) -> pd.DataFrame:
    """Genera pares (área manual, área automática) con error en ambos ejes.

    Args:
        n: Número de núcleos simulados.
        true_slope: Pendiente verdadera entre área manual y automática.
        true_intercept: Sesgo aditivo verdadero de la segmentación (µm²).
        sigma_x: Desviación estándar del error de medición manual (µm²).
        sigma_y: Desviación estándar del error de segmentación automática (µm²).
        seed: Semilla para reproducibilidad.
        x_range: Rango (mín, máx) del área nuclear verdadera (µm²).

    Returns:
        ``DataFrame`` con columnas ``nucleus_id``, ``area_true_um2``,
        ``area_auto_true_um2``, ``area_manual_um2`` (X) y ``area_auto_um2`` (Y).
        Los parámetros de simulación quedan en ``df.attrs``.
    """
    if n < 3:
        raise ValueError("n debe ser al menos 3.")
    if sigma_x < 0 or sigma_y < 0:
        raise ValueError("Las desviaciones estándar de error deben ser no negativas.")
    rng = np.random.default_rng(seed)
    x_true = rng.uniform(x_range[0], x_range[1], size=n)
    y_true = true_intercept + true_slope * x_true
    x_obs = x_true + rng.normal(0.0, sigma_x, size=n)
    y_obs = y_true + rng.normal(0.0, sigma_y, size=n)
    df = pd.DataFrame(
        {
            "nucleus_id": np.arange(1, n + 1),
            X_TRUE_COL: x_true,
            Y_TRUE_COL: y_true,
            X_COL: x_obs,
            Y_COL: y_obs,
        }
    )
    df.attrs.update(
        {
            "true_slope": float(true_slope),
            "true_intercept": float(true_intercept),
            "sigma_x": float(sigma_x),
            "sigma_y": float(sigma_y),
            "true_eta": float(sigma_y**2 / sigma_x**2) if sigma_x > 0 else float("inf"),
            "seed": seed,
        }
    )
    return df


def save_synthetic_csv(df: pd.DataFrame, path: Union[str, Path] = DEFAULT_SYNTHETIC_CSV) -> Path:
    """Guarda el conjunto sintético en CSV (crea la carpeta si no existe)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.4f")
    return out
