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
from cervical_stats.shap_comparison import (
    ALL_COMPARED_METHODS,
    DEFAULT_UCI_CSV,
    RECOMMENDED_SHAP_PAIRS,
    RF_COMPARED_METHODS,
    SHAP_COMPARED_METHODS,
    SHAP_TOP5_FEATURES,
    GlobalSHAPReport,
    RFRegressorResult,
    SHAPRegressorResult,
    bootstrap_comparison_with_rf,
    bootstrap_comparison_with_shap,
    compare_with_rf,
    compare_with_shap,
    compute_global_shap_ranking,
    eta_sensitivity_with_rf,
    eta_sensitivity_with_shap,
    fit_rf_regressor,
    fit_shap_regressor,
    linear_shap_values,
    load_uci_cervical_dataset,
    load_uci_pair,
)
from cervical_stats.synthetic_data import generate_synthetic_cervical_data, save_synthetic_csv

__all__ = [
    "ALL_COMPARED_METHODS",
    "DEFAULT_UCI_CSV",
    "GlobalSHAPReport",
    "METHODS",
    "OrthogonalRegressionComparator",
    "PairedData",
    "RECOMMENDED_SHAP_PAIRS",
    "RFRegressorResult",
    "RF_COMPARED_METHODS",
    "RegressionResult",
    "SHAPRegressorResult",
    "SHAP_COMPARED_METHODS",
    "SHAP_TOP5_FEATURES",
    "bootstrap_comparison_with_rf",
    "bootstrap_comparison_with_shap",
    "bootstrap_parameters",
    "compare_methods",
    "compare_with_rf",
    "compare_with_shap",
    "compute_global_shap_ranking",
    "eta_sensitivity",
    "eta_sensitivity_with_rf",
    "eta_sensitivity_with_shap",
    "export_table",
    "fit_all",
    "fit_gor1",
    "fit_gor2",
    "fit_rf_regressor",
    "fit_shap_regressor",
    "fit_slr",
    "generate_synthetic_cervical_data",
    "gor1_projection",
    "linear_shap_values",
    "load_paired_csv",
    "load_uci_cervical_dataset",
    "load_uci_pair",
    "regression_metrics",
    "save_synthetic_csv",
]
