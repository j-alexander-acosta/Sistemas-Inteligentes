"""Carga desacoplada de pares de variables continuas desde CSV.

Permite conectar los datos clínicos reales sin tocar la lógica estadística:
basta con indicar el archivo y los nombres de columna de ``X`` e ``Y``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from numpy.typing import NDArray


@dataclass(frozen=True)
class PairedData:
    """Par de vectores observados listo para los métodos de regresión.

    Attributes:
        x, y: Vectores observados (sin valores faltantes).
        x_name, y_name: Nombres de las columnas de origen.
        n_dropped: Filas descartadas por valores faltantes o no numéricos.
        x_true: ``x`` verdadero, si el CSV lo incluye (solo datos sintéticos).
    """

    x: NDArray[np.float64]
    y: NDArray[np.float64]
    x_name: str
    y_name: str
    n_dropped: int = 0
    x_true: Optional[NDArray[np.float64]] = None


def load_paired_csv(
    path: Union[str, Path],
    x_col: str,
    y_col: str,
    x_true_col: Optional[str] = None,
    **read_csv_kwargs: object,
) -> PairedData:
    """Lee un CSV y extrae el par ``(X, Y)``.

    Manejo de faltantes: la regresión es bivariada y requiere ambos valores en
    cada observación, por lo que se descartan (eliminación por pares) las filas
    con ``X`` o ``Y`` faltante o no numérico. Imputar podría sesgar la
    estimación del error de medición, que es precisamente lo que se modela. Se
    emite una advertencia con el número de filas descartadas.

    Raises:
        KeyError: Si alguna columna no existe en el archivo.
    """
    df = pd.read_csv(path, **read_csv_kwargs)  # type: ignore[arg-type]
    cols = [x_col, y_col] + ([x_true_col] if x_true_col else [])
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Columnas no encontradas en {path}: {missing}. Disponibles: {list(df.columns)}")
    numeric = df[cols].apply(pd.to_numeric, errors="coerce")
    mask = numeric[[x_col, y_col]].notna().all(axis=1) & np.isfinite(numeric[[x_col, y_col]]).all(axis=1)
    n_dropped = int((~mask).sum())
    if n_dropped:
        warnings.warn(
            f"Se descartaron {n_dropped} de {len(df)} filas con valores faltantes o no numéricos en {x_col}/{y_col}.",
            stacklevel=2,
        )
    clean = numeric[mask]
    return PairedData(
        x=clean[x_col].to_numpy(dtype=float),
        y=clean[y_col].to_numpy(dtype=float),
        x_name=x_col,
        y_name=y_col,
        n_dropped=n_dropped,
        x_true=clean[x_true_col].to_numpy(dtype=float) if x_true_col else None,
    )
