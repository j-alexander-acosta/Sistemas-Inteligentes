"""Pruebas unitarias y de interfaz para la comparación SLR/GOR2/GOR1 vs SHAP y Random Forest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cervical_stats import (
    DEFAULT_UCI_CSV,
    bootstrap_comparison_with_shap,
    compare_with_shap,
    compute_global_shap_ranking,
    eta_sensitivity_with_shap,
    load_uci_cervical_dataset,
    load_uci_pair,
)
from cervical_stats.plotting import (
    plot_eta_sensitivity_with_shap,
    plot_global_shap_attribution,
    plot_regression_with_shap,
)

APP_PATH = Path(__file__).resolve().parents[2] / "app.py"


def test_uci_dataset_loading_and_global_shap_rf_gini() -> None:
    assert DEFAULT_UCI_CSV.exists(), f"Falta {DEFAULT_UCI_CSV}"
    df = load_uci_cervical_dataset(DEFAULT_UCI_CSV)
    assert df.shape == (858, 36)

    report = compute_global_shap_ranking(df, target_col="Biopsy", seed=42)
    assert report.max_efficiency_error < 1e-10
    assert report.n_train + report.n_test == 858
    assert np.isclose(report.ranking["rf_gini_importance"].sum(), 1.0, atol=1e-6)
    top5_shap = set(report.ranking.head(5)["feature"])
    top5_rf = set(report.ranking.sort_values("rf_gini_importance", ascending=False).head(5)["feature"])
    assert "Age" in top5_shap and "Num of pregnancies" in top5_shap
    assert "Age" in top5_rf and "Num of pregnancies" in top5_rf


def test_five_model_comparison_and_shap_efficiency_on_uci_pair() -> None:
    pair = load_uci_pair("Age", "Num of pregnancies", path=DEFAULT_UCI_CSV)
    assert pair.x.size == 802
    assert pair.n_dropped == 56

    table, lin_fits, shap_fit, rf_fit = compare_with_shap(pair.x, pair.y, eta=1.0, cv_folds=5, seed=42)
    assert list(table.index) == ["SLR", "GOR2", "GOR1", "SHAP", "RF"]
    assert {"slope", "intercept", "RMSE", "MAE", "R_xy", "R2", "CV_RMSE", "CV_MAE", "CV_R2", "mean_abs_SHAP"} <= set(
        table.columns
    )
    assert lin_fits["SLR"].slope <= lin_fits["GOR1"].slope <= lin_fits["GOR2"].slope

    # Axioma de eficiencia exacto en TreeSHAP para GBRT y Random Forest
    assert np.allclose(shap_fit.expected_value + shap_fit.shap_values(pair.x), shap_fit.predict(pair.x), atol=1e-10)
    assert np.allclose(rf_fit.expected_value + rf_fit.shap_values(pair.x), rf_fit.predict(pair.x), atol=1e-10)

    import matplotlib.pyplot as plt

    fig1 = plot_regression_with_shap(pair.x, pair.y, lin_fits, shap_fit, rf_result=rf_fit)
    plt.close(fig1)

    sens = eta_sensitivity_with_shap(pair.x, pair.y, etas=[0.5, 1.0, 2.0], cv_folds=3, seed=42)
    assert len(sens) == 15  # 3 etas x 5 modelos
    fig2 = plot_eta_sensitivity_with_shap(sens)
    plt.close(fig2)

    boot = bootstrap_comparison_with_shap(pair.x, pair.y, eta=1.0, n_boot=15, seed=42)
    assert list(boot.index) == ["SLR", "GOR2", "GOR1", "SHAP", "RF"]


def test_global_shap_rf_plot() -> None:
    import matplotlib.pyplot as plt

    df = load_uci_cervical_dataset(DEFAULT_UCI_CSV)
    report = compute_global_shap_ranking(df, target_col="Biopsy", n_estimators=15, rf_estimators=20, seed=42)
    fig = plot_global_shap_attribution(report.ranking, selected_pair=("Age", "Num of pregnancies"))
    plt.close(fig)


def test_app_regression_lab_uci_shap_rf_mode() -> None:
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("Laboratorios Interactivos").run()
    at.radio(key="reg_source").set_value("uci").run()
    assert not at.exception, at.exception
    labels = {m.label for m in at.metric}
    assert {"Pendiente SLR", "Pendiente GOR2", "Pendiente GOR1", "Pendiente ef. SHAP", "Pendiente ef. RF"} <= labels
