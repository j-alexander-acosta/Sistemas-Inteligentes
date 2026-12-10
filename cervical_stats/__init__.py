"""Análisis estadístico de concordancia con error de medición (cáncer cervicouterino).

Compara SLR, GOR2 (Deming) y GOR1 (Das et al., 2018) sobre pares de variables
continuas medidas con error en ambos ejes.
"""

from cervical_stats.data_io import PairedData, load_paired_csv
from cervical_stats.metrics import (
    bootstrap_parameters,
    compare_methods,
    eta_sensitivity,
    export_table,
    regression_metrics,
)
from cervical_stats.orthogonal_regression import (
    METHODS,
    OrthogonalRegressionComparator,
    RegressionResult,
    fit_all,
    fit_gor1,
    fit_gor2,
    fit_slr,
    gor1_projection,
)
from cervical_stats.synthetic_data import generate_synthetic_cervical_data, save_synthetic_csv

__all__ = [
    "METHODS",
    "OrthogonalRegressionComparator",
    "PairedData",
    "RegressionResult",
    "bootstrap_parameters",
    "compare_methods",
    "eta_sensitivity",
    "export_table",
    "fit_all",
    "fit_gor1",
    "fit_gor2",
    "fit_slr",
    "generate_synthetic_cervical_data",
    "gor1_projection",
    "load_paired_csv",
    "regression_metrics",
    "save_synthetic_csv",
]
