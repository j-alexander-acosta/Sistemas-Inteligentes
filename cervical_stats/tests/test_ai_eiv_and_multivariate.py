"""Pruebas unitarias y de interfaz para el método independiente AI-EIV (Y=MX+C) y la Ecuación Múltiple UCI."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from cervical_stats import (
    DEFAULT_UCI_CSV,
    DIAGNOSTIC_COLS,
    compare_cancer_with_gor_slr,
    compare_with_ai_eiv,
    fit_ai_eiv,
    fit_multivariate_cancer_models,
    generate_benchmark_sample,
    generate_comparative_analysis,
    run_monte_carlo_benchmark,
)
from cervical_stats.plotting import (
    plot_cancer_model_trends,
    plot_cancer_vs_gor_slr,
    plot_monte_carlo_benchmark,
    plot_multivariate_cancer_roc_pr,
    plot_multivariate_coefficients,
    plot_regression_with_ai_eiv,
)

APP_PATH = Path(__file__).resolve().parents[2] / "app.py"


def test_ai_eiv_optimizers_and_superiority_under_outliers() -> None:
    sample = generate_benchmark_sample("contaminated_outliers", seed=42)
    x, y, x_true = sample["x"], sample["y"], sample["x_true"]
    m_true, c_true = sample["true_slope"], sample["true_intercept"]

    # Ambos motores IA deben converger y producir ecuación explícita Y = M*X + C
    for opt in ("de_hybrid", "neural_adam"):
        res = fit_ai_eiv(x, y, optimizer=opt, auto_tune=True, seed=42)
        assert np.isfinite(res.slope) and np.isfinite(res.intercept)
        assert len(res.loss_history) >= 10
        assert res.loss_history[-1] <= res.loss_history[0] + 1e-6
        assert "=" in res.formula_mx_c("X", "Y")

    # Comparación directa frente a SLR, GOR2 y GOR1 en presencia de outliers
    tbl, lin, ai_fit = compare_with_ai_eiv(
        x, y, eta=1.0, cv_folds=5, seed=42, true_slope=m_true, true_intercept=c_true, x_true=x_true
    )
    assert list(tbl.index) == ["SLR", "GOR2", "GOR1", "AI-EIV"]
    # AI-EIV debe superar a SLR, GOR2 y GOR1 en recuperación de la recta verdadera bajo outliers
    assert tbl.loc["AI-EIV", "RMSE_true_line"] < tbl.loc["SLR", "RMSE_true_line"]
    assert tbl.loc["AI-EIV", "RMSE_true_line"] < tbl.loc["GOR2", "RMSE_true_line"]
    assert tbl.loc["AI-EIV", "RMSE_true_line"] < tbl.loc["GOR1", "RMSE_true_line"]

    plt.close(
        plot_regression_with_ai_eiv(
            x, y, lin, ai_fit, true_slope=m_true, true_intercept=c_true, outlier_mask=sample["outlier_mask"]
        )
    )

    for lang in ("es", "en"):
        analysis = generate_comparative_analysis(tbl, eta=1.0, has_truth=True, lang=lang)
        assert [c["method"] for c in analysis["models"]] == ["SLR", "GOR2", "GOR1", "AI-EIV"]
        assert analysis["best_overall"] == "AI-EIV"


def test_monte_carlo_benchmark_global_superiority() -> None:
    summary, wins = run_monte_carlo_benchmark(n_replicates=10, optimizer="de_hybrid", seed=42)
    assert set(summary["method"].unique()) == {"SLR", "GOR2", "GOR1", "AI-EIV"}
    assert len(wins) == 4
    # Error promedio global a través de los 4 escenarios: AI-EIV supera a los 3 clásicos
    global_rmse = summary.groupby("method")["RMSE_true_line_mean"].mean()
    assert global_rmse["AI-EIV"] < global_rmse["SLR"]
    assert global_rmse["AI-EIV"] < global_rmse["GOR2"]
    assert global_rmse["AI-EIV"] < global_rmse["GOR1"]
    assert wins.loc["contaminated_outliers", "win_vs_SLR_pct"] >= 80.0
    assert wins.loc["contaminated_outliers", "win_vs_GOR1_pct"] >= 80.0
    plt.close(plot_monte_carlo_benchmark(summary, wins))


def test_multivariate_cancer_equation_no_leakage() -> None:
    assert DEFAULT_UCI_CSV.exists()
    rep = fit_multivariate_cancer_models(target_col="Biopsy", l2_reg=40.0, cv_folds=3, seed=42)

    # Cero fuga de datos: ninguna prueba diagnóstica puede entrar como predictor X
    for diag_col in DIAGNOSTIC_COLS:
        assert diag_col not in rep.equation.feature_names

    assert rep.n_features >= 25
    assert list(rep.metrics_table.index) == ["Ecuación Múltiple (L2)", "Random Forest", "GBDT (SHAP)"]
    for col in ("ROC_AUC", "PR_AUC", "CV_ROC_AUC", "CV_PR_AUC", "Brier"):
        assert rep.metrics_table[col].notna().all()

    eq_txt = rep.equation.format_equation(top_k=6)
    assert "logit(P(Biopsy=1 | X))" in eq_txt

    single = rep.equation.predict_single(rep.medians_map)
    assert 0.0 < single["probability"] < 1.0
    reconstructed_logit = rep.equation.intercept_orig + float(single["contributions"]["contribution_logit"].sum())
    assert np.isclose(single["logit"], reconstructed_logit, atol=1e-10)

    plt.close(plot_multivariate_cancer_roc_pr(rep))
    plt.close(plot_multivariate_coefficients(rep.coefficients_df))

    # Selección explícita de solo 1 variable y solo 2 variables
    rep_1 = fit_multivariate_cancer_models(
        target_col="Biopsy", selected_features=["Hormonal Contraceptives (years)"], cv_folds=3, seed=42
    )
    assert rep_1.n_features == 1
    assert rep_1.equation.feature_names == ("Hormonal Contraceptives (years)",)
    assert "adicionales" not in rep_1.equation.format_equation()
    plt.close(plot_multivariate_coefficients(rep_1.coefficients_df))

    rep_2 = fit_multivariate_cancer_models(
        target_col="Biopsy", selected_features=["Num of pregnancies", "Hormonal Contraceptives (years)"], cv_folds=3, seed=42
    )
    assert rep_2.n_features == 2
    assert len(rep_2.coefficients_df) == 2
    plt.close(plot_multivariate_coefficients(rep_2.coefficients_df))

    # Comparación directa frente a SLR, GOR2, GOR1 y AI-EIV + demostración de mejor modelo
    for lang in ("es", "en"):
        cmp = compare_cancer_with_gor_slr(report=rep_2, eta=1.0, cv_folds=3, seed=42, lang=lang)
        assert list(cmp.comparison_table.index) == [
            "SLR", "GOR2", "GOR1", "AI-EIV", "Ecuación Múltiple (L2)", "Random Forest", "GBDT (SHAP)"
        ]
        assert cmp.best_model in cmp.comparison_table.index
        assert len(cmp.justification_markdown) > 200
        assert "| SLR |" in cmp.markdown_report
        assert set(cmp.trend_curves.keys()) == set(cmp.comparison_table.index)
        assert set(cmp.gains_curves.keys()) == set(cmp.comparison_table.index)
        plt.close(plot_cancer_vs_gor_slr(cmp, lang=lang))
        plt.close(plot_cancer_model_trends(cmp, lang=lang))

    with pytest.raises(ValueError):
        fit_multivariate_cancer_models(target_col="Biopsy", selected_features=["Schiller"], cv_folds=3, seed=42)


def test_app_ai_eiv_and_multivariate_tabs() -> None:
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("Laboratorios Interactivos").run()
    assert not at.exception, at.exception

    # Cambiar al nuevo método independiente AI-EIV (Y = MX + C)
    at.radio(key="reg_source").set_value("ai_eiv").run()
    assert not at.exception, at.exception
    metric_labels = {m.label for m in at.metric}
    assert {"Pendiente SLR", "Pendiente GOR2", "Pendiente GOR1", "Pendiente AI-EIV"} <= metric_labels

    # Probar selección de solo 1 variable y solo 2 variables en la pestaña Ecuación Múltiple UCI
    at.radio(key="multi_feat_mode").set_value("one").run()
    assert not at.exception, at.exception
    at.radio(key="multi_feat_mode").set_value("two").run()
    assert not at.exception, at.exception

    # Probar también cambio a inglés en ambos laboratorios
    at.sidebar.button[0].click().run()
    assert not at.exception, at.exception
