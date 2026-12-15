"""Pruebas unitarias y de interfaz para la comparación SLR/GOR2/GOR1 vs SHAP en datos UCI."""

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
    fit_shap_regressor,
    load_uci_cervical_dataset,
    load_uci_pair,
)
from cervical_stats.plotting import (
    plot_eta_sensitivity_with_shap,
    plot_global_shap_attribution,
    plot_regression_with_shap,
)

APP_PATH = Path(__file__).resolve().parents[2] / "app.py"


def test_uci_dataset_loading_and_global_shap_efficiency() -> None:
    assert DEFAULT_UCI_CSV.exists(), f"Falta {DEFAULT_UCI_CSV}"
    df = load_uci_cervical_dataset(DEFAULT_UCI_CSV)
    assert df.shape == (858, 36)

    report = compute_global_shap_ranking(df, target_col="Biopsy", seed=42)
    assert report.max_efficiency_error < 1e-10
    assert report.n_train + report.n_test == 858
    top5 = set(report.ranking.head(5)["feature"])
    assert "Age" in top5 and "Num of pregnancies" in top5


def test_four_model_comparison_and_shap_efficiency_on_uci_pair() -> None:
    pair = load_uci_pair("Age", "Num of pregnancies", path=DEFAULT_UCI_CSV)
    assert pair.x.size == 802
    assert pair.n_dropped == 56

    table, lin_fits, shap_fit = compare_with_shap(pair.x, pair.y, eta=1.0, cv_folds=5, seed=42)
    assert list(table.index) == ["SLR", "GOR2", "GOR1", "SHAP"]
    assert {"slope", "intercept", "RMSE", "MAE", "R_xy", "R2", "CV_RMSE", "CV_MAE", "CV_R2", "mean_abs_SHAP"} <= set(
        table.columns
    )
    # GOR1 siempre entre SLR y GOR2
    assert lin_fits["SLR"].slope <= lin_fits["GOR1"].slope <= lin_fits["GOR2"].slope

    # Axioma de eficiencia exacto en TreeSHAP 1D
    preds = shap_fit.predict(pair.x)
    phis = shap_fit.shap_values(pair.x)
    assert np.allclose(shap_fit.expected_value + phis, preds, atol=1e-10)

    # Gráficos sin error
    import matplotlib.pyplot as plt

    fig1 = plot_regression_with_shap(pair.x, pair.y, lin_fits, shap_fit)
    plt.close(fig1)

    sens = eta_sensitivity_with_shap(pair.x, pair.y, etas=[0.5, 1.0, 2.0], cv_folds=3, seed=42)
    assert len(sens) == 12  # 3 etas x 4 modelos
    fig2 = plot_eta_sensitivity_with_shap(sens)
    plt.close(fig2)

    boot = bootstrap_comparison_with_shap(pair.x, pair.y, eta=1.0, n_boot=20, seed=42)
    assert list(boot.index) == ["SLR", "GOR2", "GOR1", "SHAP"]


def test_global_shap_plot() -> None:
    import matplotlib.pyplot as plt

    df = load_uci_cervical_dataset(DEFAULT_UCI_CSV)
    report = compute_global_shap_ranking(df, target_col="Biopsy", n_estimators=15, seed=42)
    fig = plot_global_shap_attribution(report.ranking, selected_pair=("Age", "Num of pregnancies"))
    plt.close(fig)


def test_app_regression_lab_uci_shap_mode() -> None:
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("Laboratorios Interactivos").run()
    at.radio(key="reg_source").set_value("uci").run()
    assert not at.exception, at.exception
    labels = {m.label for m in at.metric}
    assert {"Pendiente SLR", "Pendiente GOR2", "Pendiente GOR1", "Pendiente ef. SHAP"} <= labels
