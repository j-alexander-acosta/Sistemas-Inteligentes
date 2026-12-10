"""Pruebas unitarias (pytest) de SLR, GOR2 y GOR1."""

from __future__ import annotations

import warnings
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from cervical_stats import (
    bootstrap_parameters,
    compare_methods,
    eta_sensitivity,
    export_table,
    fit_all,
    fit_gor1,
    fit_gor2,
    fit_slr,
    generate_synthetic_cervical_data,
    gor1_projection,
    load_paired_csv,
    OrthogonalRegressionComparator,
)
from cervical_stats.synthetic_data import X_COL, X_TRUE_COL, Y_COL

TRUE_SLOPE = 1.05
TRUE_INTERCEPT = 5.0


def _monte_carlo(n_rep: int = 300, sigma: float = 20.0, eta: float = 1.0, n: int = 100) -> Dict[str, np.ndarray]:
    """Repite el ajuste sobre ``n_rep`` muestras sintéticas independientes."""
    out: Dict[str, List[List[float]]] = {"SLR": [], "GOR2": [], "GOR1": []}
    for seed in range(n_rep):
        df = generate_synthetic_cervical_data(n=n, sigma_x=sigma, sigma_y=sigma, seed=seed)
        tab = compare_methods(df[X_COL], df[Y_COL], eta=eta, true_slope=TRUE_SLOPE,
                              true_intercept=TRUE_INTERCEPT, x_true=df[X_TRUE_COL])
        for m in out:
            out[m].append([tab.loc[m, "slope"], tab.loc[m, "RMSE"], tab.loc[m, "MAE"]])
    return {m: np.asarray(v) for m, v in out.items()}


@pytest.fixture(scope="module")
def mc() -> Dict[str, np.ndarray]:
    return _monte_carlo()


# ---------------------------------------------------------------------------
# Convergencia sin ruido
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("eta", [0.5, 1.0, 2.0])
def test_all_methods_converge_without_noise(eta: float) -> None:
    df = generate_synthetic_cervical_data(n=50, sigma_x=0.0, sigma_y=0.0, seed=1)
    fits = fit_all(df[X_COL], df[Y_COL], eta=eta)
    for name, r in fits.items():
        assert r.slope == pytest.approx(TRUE_SLOPE, abs=1e-9), name
        assert r.intercept == pytest.approx(TRUE_INTERCEPT, abs=1e-7), name
    # GOR1: la proyección es la identidad (a = 1, b = 0)
    assert fits["GOR1"].extra["a"] == pytest.approx(1.0, abs=1e-12)
    assert fits["GOR1"].extra["b"] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Corrección de las fórmulas
# ---------------------------------------------------------------------------


def test_gor2_formula_and_limits() -> None:
    df = generate_synthetic_cervical_data(seed=3, sigma_x=15, sigma_y=15)
    x, y = df[X_COL].to_numpy(), df[Y_COL].to_numpy()
    sx2, sy2 = np.var(x, ddof=1), np.var(y, ddof=1)
    sxy = np.cov(x, y, ddof=1)[0, 1]
    eta = 1.7
    expected = (sy2 - eta * sx2 + np.sqrt((sy2 - eta * sx2) ** 2 + 4 * eta * sxy**2)) / (2 * sxy)
    assert fit_gor2(x, y, eta).slope == pytest.approx(expected, rel=1e-12)
    # eta -> inf  => SLR de Y sobre X ; eta -> 0 => inversa de SLR de X sobre Y
    assert fit_gor2(x, y, 1e9).slope == pytest.approx(sxy / sx2, rel=1e-6)
    assert fit_gor2(x, y, 1e-9).slope == pytest.approx(sy2 / sxy, rel=1e-6)
    # eta = 1: coincide con la primera componente principal (TLS)
    _, vecs = np.linalg.eigh(np.cov(x, y))
    assert fit_gor2(x, y, 1.0).slope == pytest.approx(vecs[1, 1] / vecs[0, 1], rel=1e-10)


def test_gor1_steps_and_closed_form() -> None:
    df = generate_synthetic_cervical_data(seed=7, sigma_x=12, sigma_y=10)
    x, y = df[X_COL].to_numpy(), df[Y_COL].to_numpy()
    eta = (10 / 12) ** 2
    g2, g1, slr = fit_gor2(x, y, eta), fit_gor1(x, y, eta), fit_slr(x, y)
    xp = gor1_projection(x, y, g2.slope, g2.intercept, eta)
    a, b = np.polyfit(x, xp, 1)
    assert g1.slope == pytest.approx(g2.slope * a, rel=1e-10)
    assert g1.intercept == pytest.approx(g2.slope * b + g2.intercept, rel=1e-10)
    closed = g2.slope * (eta + g2.slope * slr.slope) / (eta + g2.slope**2)
    assert g1.slope == pytest.approx(closed, rel=1e-10)
    # Las tres rectas pasan por el centroide
    for r in (slr, g2, g1):
        assert r.predict(x.mean()) == pytest.approx(y.mean(), rel=1e-10)


def test_slr_matches_numpy_polyfit() -> None:
    df = generate_synthetic_cervical_data(seed=11)
    slope, intercept = np.polyfit(df[X_COL], df[Y_COL], 1)
    r = fit_slr(df[X_COL], df[Y_COL])
    assert (r.slope, r.intercept) == pytest.approx((slope, intercept), rel=1e-10)


# ---------------------------------------------------------------------------
# Comportamiento ante ruido en ambos ejes (Monte Carlo, 300 réplicas)
# ---------------------------------------------------------------------------


def test_slr_underestimates_slope(mc: Dict[str, np.ndarray]) -> None:
    """Sesgo de atenuación: E[b_SLR] ≈ beta · var(x)/(var(x)+sigma_x²) < beta."""
    slr_slopes = mc["SLR"][:, 0]
    assert slr_slopes.mean() < TRUE_SLOPE
    assert np.mean(slr_slopes < TRUE_SLOPE) > 0.9
    reliability = (160**2 / 12) / (160**2 / 12 + 20.0**2)
    assert slr_slopes.mean() == pytest.approx(TRUE_SLOPE * reliability, abs=0.01)


def test_gor2_overestimates_relative_to_observed_x(mc: Dict[str, np.ndarray]) -> None:
    """GOR2 estima la pendiente estructural, que excede la óptima para predecir
    desde X observado: su pendiente supera siempre la de SLR y su RMSE es mayor."""
    assert np.all(mc["GOR2"][:, 0] > mc["SLR"][:, 0])
    assert np.all(mc["GOR2"][:, 1] > mc["SLR"][:, 1])
    # Con eta correcto es (aprox.) insesgado para la pendiente verdadera
    assert mc["GOR2"][:, 0].mean() == pytest.approx(TRUE_SLOPE, abs=0.01)


def test_gor2_overestimates_true_slope_when_eta_underestimated() -> None:
    res = _monte_carlo(n_rep=150, eta=0.5)
    assert res["GOR2"][:, 0].mean() > TRUE_SLOPE
    assert np.mean(res["GOR2"][:, 0] > TRUE_SLOPE) > 0.75


def test_gor1_is_intermediate_and_more_precise_than_gor2(mc: Dict[str, np.ndarray]) -> None:
    slr, gor2, gor1 = mc["SLR"], mc["GOR2"], mc["GOR1"]
    # Pendiente estrictamente entre SLR y GOR2 en cada réplica
    assert np.all((slr[:, 0] < gor1[:, 0]) & (gor1[:, 0] < gor2[:, 0]))
    # Ajuste sobre X observado: menor RMSE que GOR2 en cada réplica, y menor MAE en promedio
    assert np.all(gor1[:, 1] < gor2[:, 1])
    assert gor1[:, 2].mean() < gor2[:, 2].mean()
    # Menor sesgo absoluto de pendiente que SLR
    assert abs(gor1[:, 0].mean() - TRUE_SLOPE) < abs(slr[:, 0].mean() - TRUE_SLOPE)


def test_gor2_slope_decreases_with_eta() -> None:
    df = generate_synthetic_cervical_data(seed=5, sigma_x=15, sigma_y=15)
    sens = eta_sensitivity(df[X_COL], df[Y_COL], etas=[0.25, 0.5, 1.0, 2.0, 4.0])
    slopes = sens.xs("GOR2", level="method")["slope"].to_numpy()
    assert np.all(np.diff(slopes) < 0)
    slr_slopes = sens.xs("SLR", level="method")["slope"].to_numpy()
    assert np.allclose(slr_slopes, slr_slopes[0])  # SLR no depende de eta


# ---------------------------------------------------------------------------
# Generador, E/S, métricas y validación
# ---------------------------------------------------------------------------


def test_generator_reproducible_and_in_range() -> None:
    a = generate_synthetic_cervical_data(seed=42)
    b = generate_synthetic_cervical_data(seed=42)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 100
    assert a[X_TRUE_COL].between(40, 200).all()
    assert a.attrs["true_eta"] == pytest.approx(1.0)


def test_compare_methods_table_and_export(tmp_path) -> None:
    df = generate_synthetic_cervical_data()
    tab = compare_methods(df[X_COL], df[Y_COL], true_slope=TRUE_SLOPE,
                          true_intercept=TRUE_INTERCEPT, x_true=df[X_TRUE_COL])
    assert list(tab.index) == ["SLR", "GOR2", "GOR1"]
    for col in ["slope", "intercept", "RMSE", "MAE", "R_xy", "R2", "slope_bias", "RMSE_true_line"]:
        assert col in tab.columns
    # R_xy es invariante entre métodos; SLR maximiza R2 dentro de la muestra
    assert np.allclose(tab["R_xy"], tab["R_xy"].iloc[0])
    assert tab["R2"].idxmax() == "SLR"
    latex = export_table(tab, tmp_path / "t.csv", tmp_path / "t.tex")
    assert (tmp_path / "t.csv").exists() and "\\begin{table}" in latex
    assert pd.read_csv(tmp_path / "t.csv", index_col=0).shape == tab.shape


def test_load_paired_csv_drops_missing(tmp_path) -> None:
    path = tmp_path / "real.csv"
    pd.DataFrame({"m": [50, 60, None, 80, 90, "x"], "a": [52, 61, 70, None, 95, 100]}).to_csv(path, index=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        data = load_paired_csv(path, "m", "a")
    assert data.n_dropped == 3 and data.x.size == 3
    assert any("descartaron 3" in str(i.message) for i in w)
    with pytest.raises(KeyError):
        load_paired_csv(path, "m", "inexistente")


def test_comparator_and_bootstrap() -> None:
    df = generate_synthetic_cervical_data()
    comp = OrthogonalRegressionComparator(eta=1.0).fit(df[X_COL], df[Y_COL])
    assert comp.predict([100.0], "GOR2")[0] == pytest.approx(comp.results_["GOR2"].predict(100.0))
    assert comp.metrics().shape[0] == 3
    boot = bootstrap_parameters(df[X_COL], df[Y_COL], n_boot=200)
    for m in ["SLR", "GOR2", "GOR1"]:
        assert boot.loc[m, "slope_lo"] < comp.results_[m].slope < boot.loc[m, "slope_hi"]


@pytest.mark.parametrize(
    "x, y, eta",
    [([1, 2], [1, 2], 1.0), ([1, 2, 3], [1, 2], 1.0), ([1, np.nan, 3], [1, 2, 3], 1.0),
     ([2, 2, 2], [1, 2, 3], 1.0), ([1, 2, 3], [1, 2, 3], 0.0), ([1, 2, 3], [1, 2, 3], -1.0)],
)
def test_invalid_inputs_raise(x, y, eta) -> None:
    with pytest.raises(ValueError):
        fit_all(x, y, eta)
