"""Pruebas unitarias y de interfaz para las opciones separadas UCI (SHAP) y UCI (Random Forest)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cervical_stats import (
    DEFAULT_UCI_CSV,
    bootstrap_comparison_with_rf,
    bootstrap_comparison_with_rf_gor1,
    bootstrap_comparison_with_shap,
    compare_with_rf,
    compare_with_rf_gor1,
    compare_with_shap,
    compute_global_shap_ranking,
    eta_sensitivity_with_rf,
    eta_sensitivity_with_rf_gor1,
    eta_sensitivity_with_shap,
    fit_rf_gor1,
    generate_comparative_analysis,
    load_uci_cervical_dataset,
    load_uci_pair,
)
from cervical_stats.plotting import (
    plot_eta_sensitivity_with_shap,
    plot_global_rf_importance,
    plot_global_shap_attribution,
    plot_regression_with_rf,
    plot_regression_with_rf_gor1,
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


def test_separate_shap_and_rf_comparisons_on_uci_pair() -> None:
    pair = load_uci_pair("Age", "Num of pregnancies", path=DEFAULT_UCI_CSV)
    assert pair.x.size == 802
    assert pair.n_dropped == 56

    # 1) Comparación SHAP (4 modelos)
    tbl_s, lin_s, shap_fit = compare_with_shap(pair.x, pair.y, eta=1.0, cv_folds=5, seed=42)
    assert list(tbl_s.index) == ["SLR", "GOR2", "GOR1", "SHAP"]
    assert lin_s["SLR"].slope <= lin_s["GOR1"].slope <= lin_s["GOR2"].slope
    assert np.allclose(shap_fit.expected_value + shap_fit.shap_values(pair.x), shap_fit.predict(pair.x), atol=1e-10)

    # 2) Comparación Random Forest (4 modelos)
    tbl_r, lin_r, rf_fit = compare_with_rf(pair.x, pair.y, eta=1.0, cv_folds=5, seed=42)
    assert list(tbl_r.index) == ["SLR", "GOR2", "GOR1", "RF"]
    assert np.allclose(rf_fit.expected_value + rf_fit.shap_values(pair.x), rf_fit.predict(pair.x), atol=1e-10)

    import matplotlib.pyplot as plt

    plt.close(plot_regression_with_shap(pair.x, pair.y, lin_s, shap_fit))
    plt.close(plot_regression_with_rf(pair.x, pair.y, lin_r, rf_fit))

    sens_s = eta_sensitivity_with_shap(pair.x, pair.y, etas=[0.5, 1.0, 2.0], cv_folds=3, seed=42)
    sens_r = eta_sensitivity_with_rf(pair.x, pair.y, etas=[0.5, 1.0, 2.0], cv_folds=3, seed=42)
    assert len(sens_s) == 12
    assert len(sens_r) == 12
    plt.close(plot_eta_sensitivity_with_shap(sens_s))
    plt.close(plot_eta_sensitivity_with_shap(sens_r))

    assert list(bootstrap_comparison_with_shap(pair.x, pair.y, eta=1.0, n_boot=15, seed=42).index) == [
        "SLR", "GOR2", "GOR1", "SHAP"
    ]
    assert list(bootstrap_comparison_with_rf(pair.x, pair.y, eta=1.0, n_boot=15, seed=42).index) == [
        "SLR", "GOR2", "GOR1", "RF"
    ]


def test_global_shap_and_rf_plots() -> None:
    import matplotlib.pyplot as plt

    df = load_uci_cervical_dataset(DEFAULT_UCI_CSV)
    report = compute_global_shap_ranking(df, target_col="Biopsy", n_estimators=15, rf_estimators=20, seed=42)
    plt.close(plot_global_shap_attribution(report.ranking, selected_pair=("Age", "Num of pregnancies")))
    plt.close(plot_global_rf_importance(report.ranking, selected_pair=("Age", "Num of pregnancies")))


def test_rf_gor1_mathematical_limits_and_comparison() -> None:
    import matplotlib.pyplot as plt

    pair = load_uci_pair("Num of pregnancies", "Hormonal Contraceptives (years)", path=DEFAULT_UCI_CSV)
    assert pair.x.size == 701

    # Límite exacto alpha = 1.0: RF-GOR1 debe coincidir exactamente con GOR1
    fit_exact = fit_rf_gor1(pair.x, pair.y, eta=1.0, alpha=1.0, n_estimators=40, max_depth=3, seed=42)
    rmse_exact = float(np.sqrt(np.mean((fit_exact.predict(pair.x) - fit_exact.gor1_result.predict(pair.x)) ** 2)))
    assert rmse_exact < 1e-10
    assert np.isclose(fit_exact.m, fit_exact.gor1_result.slope, atol=1e-10)
    assert np.isclose(fit_exact.c, fit_exact.gor1_result.intercept, atol=1e-10)
    assert fit_exact.linear_rmse_vs_full < 1e-12
    assert np.isclose(fit_exact.linear_r2_fidelity, 1.0, atol=1e-12)
    assert np.allclose(fit_exact.expected_value + fit_exact.shap_values(pair.x), fit_exact.predict(pair.x), atol=1e-10)

    # Límite alpha = 0.0: RF puro sobre el eje proyectado de GOR1
    fit_proj = fit_rf_gor1(pair.x, pair.y, eta=1.0, alpha=0.0, n_estimators=40, max_depth=3, seed=42)
    rmse_proj = float(np.sqrt(np.mean((fit_proj.predict(pair.x) - fit_proj.gor1_result.predict(pair.x)) ** 2)))
    assert np.allclose(fit_proj.expected_value + fit_proj.shap_values(pair.x), fit_proj.predict(pair.x), atol=1e-10)
    assert rmse_proj > 0.0

    # Descomposición exacta Y = mX + c + (1-alpha)*delta_RF*(aX+b)
    fit_mid = fit_rf_gor1(pair.x, pair.y, eta=1.0, alpha=0.5, n_estimators=40, max_depth=3, seed=42)
    y_lin = fit_mid.predict_linear(pair.x)
    y_nl = fit_mid.nonlinear_residual(pair.x)
    assert np.allclose(y_lin + y_nl, fit_mid.predict(pair.x), atol=1e-12)
    assert abs(float(np.mean(y_nl))) < 1e-10
    assert abs(float(np.cov(pair.x, y_nl, ddof=1)[0, 1])) < 1e-10
    assert np.isclose(
        fit_mid.m,
        (1.0 - fit_mid.alpha) * (fit_mid.rf_proj_slope * fit_mid.a) + fit_mid.alpha * fit_mid.gor1_result.slope,
        atol=1e-12,
    )
    assert np.isclose(
        fit_mid.c,
        (1.0 - fit_mid.alpha) * (fit_mid.rf_proj_slope * fit_mid.b + fit_mid.rf_proj_intercept)
        + fit_mid.alpha * fit_mid.gor1_result.intercept,
        atol=1e-12,
    )
    assert "=" in fit_mid.formula_mx_c("X", "Y")

    # Comparación completa (5 modelos) con alpha intermedio = 0.5
    rf_p = {"n_estimators": 40, "max_depth": 3}
    tbl, lin, rf_fit, rf_g1_fit = compare_with_rf_gor1(
        pair.x, pair.y, eta=1.0, alpha=0.5, cv_folds=5, seed=42, rf_params=rf_p
    )
    assert list(tbl.index) == ["SLR", "GOR2", "GOR1", "RF", "RF-GOR1"]
    assert "RMSE_vs_GOR1" in tbl.columns and "slope_diff_GOR1" in tbl.columns
    assert np.isclose(tbl.loc["GOR1", "RMSE_vs_GOR1"], 0.0, atol=1e-12)
    assert tbl.loc["RF-GOR1", "RMSE_vs_GOR1"] < tbl.loc["RF", "RMSE_vs_GOR1"]
    assert np.allclose(
        rf_g1_fit.expected_value + rf_g1_fit.shap_values(pair.x), rf_g1_fit.predict(pair.x), atol=1e-10
    )

    plt.close(plot_regression_with_rf_gor1(pair.x, pair.y, lin, rf_fit, rf_g1_fit))

    sens = eta_sensitivity_with_rf_gor1(
        pair.x, pair.y, etas=[0.5, 1.0, 2.0], alpha=0.5, cv_folds=3, seed=42, rf_params={"n_estimators": 30, "max_depth": 3}
    )
    assert len(sens) == 15
    assert set(sens.index.get_level_values("method").unique()) == {"SLR", "GOR2", "GOR1", "RF", "RF-GOR1"}
    plt.close(plot_eta_sensitivity_with_shap(sens))

    boot = bootstrap_comparison_with_rf_gor1(
        pair.x, pair.y, eta=1.0, alpha=0.5, n_boot=10, seed=42, rf_params={"n_estimators": 20, "max_depth": 3}
    )
    assert list(boot.index) == ["SLR", "GOR2", "GOR1", "RF", "RF-GOR1"]

    # Verificar generación del análisis comparativo dinámico en español e inglés
    for lang in ("es", "en"):
        analysis = generate_comparative_analysis(
            tbl, eta=1.0, alpha=0.5, x_label="Num of pregnancies", y_label="Hormonal Contraceptives (years)", lang=lang
        )
        assert analysis["gor2_collapsed"] is True
        assert [c["method"] for c in analysis["models"]] == ["SLR", "GOR2", "GOR1", "RF", "RF-GOR1"]
        gor2_card = next(c for c in analysis["models"] if c["method"] == "GOR2")
        assert gor2_card["status"] == "error"
        assert len(analysis["summary_df"]) == 5
        assert "RF-GOR1" in analysis["markdown_report"]


def test_app_regression_lab_separate_uci_shap_and_rf_modes() -> None:
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("Laboratorios Interactivos").run()

    # Opción UCI Cervical Cancer (SHAP) + verificación de parámetros expuestos
    at.radio(key="reg_source").set_value("uci_shap").run()
    assert not at.exception, at.exception
    labels_shap = {m.label for m in at.metric}
    assert {"Pendiente SLR", "Pendiente GOR2", "Pendiente GOR1", "Pendiente ef. SHAP"} <= labels_shap
    assert "Pendiente ef. RF" not in labels_shap
    at.slider(key="p_shap_depth_uci_shap").set_value(2).run()
    assert not at.exception, at.exception

    # Opción UCI Cervical Cancer (Random Forest) + verificación de parámetros expuestos
    at.radio(key="reg_source").set_value("uci_rf").run()
    assert not at.exception, at.exception
    labels_rf = {m.label for m in at.metric}
    assert {"Pendiente SLR", "Pendiente GOR2", "Pendiente GOR1", "Pendiente ef. RF"} <= labels_rf
    assert "Pendiente ef. SHAP" not in labels_rf
    at.slider(key="p_rf_depth_uci_rf").set_value(3).run()
    assert not at.exception, at.exception

    # Opción UCI Cervical Cancer (RF ≈ GOR1)
    at.radio(key="reg_source").set_value("uci_rf_gor1").run()
    assert not at.exception, at.exception
    labels_rfg1 = {m.label for m in at.metric}
    assert {
        "Pendiente SLR",
        "Pendiente GOR2",
        "Pendiente GOR1",
        "Pendiente ef. RF",
        "Pendiente ef. RF-GOR1",
    } <= labels_rfg1
    assert "Pendiente ef. SHAP" not in labels_rfg1
    at.slider(key="p_rfg1_alpha").set_value(0.8).run()
    assert not at.exception, at.exception
