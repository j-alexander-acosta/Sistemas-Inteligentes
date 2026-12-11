"""Prueba headless (Streamlit AppTest) de la pestaña de regresión en Laboratorios."""

from __future__ import annotations

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP_PATH = Path(__file__).resolve().parents[2] / "app.py"


def _open_labs() -> "AppTest":
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("Laboratorios Interactivos").run()
    return at


def test_regression_tab_renders_with_synthetic_data() -> None:
    at = _open_labs()
    assert not at.exception, at.exception
    assert any("Regresión con Error de Medición" in s.value for s in at.subheader)
    labels = [m.label for m in at.metric]
    assert {"Pendiente SLR", "Pendiente GOR2", "Pendiente GOR1"} <= set(labels)


def test_regression_tab_reacts_to_eta_and_bootstrap() -> None:
    at = _open_labs()
    slope_before = next(m.value for m in at.metric if m.label == "Pendiente GOR2")
    at.number_input(key="reg_eta").set_value(0.5).run()
    slope_after = next(m.value for m in at.metric if m.label == "Pendiente GOR2")
    assert float(slope_after) > float(slope_before)  # menor eta => pendiente GOR2 mayor
    at.checkbox(key="reg_boot").check().run()
    at.slider(key="reg_nboot").set_value(200).run()
    assert not at.exception, at.exception


def test_language_toggle_switches_to_english_and_back() -> None:
    at = _open_labs()
    assert at.button(key="toggle_lang_btn").label == "🌐 Switch to English"

    at.button(key="toggle_lang_btn").click().run()
    assert not at.exception, at.exception
    assert at.session_state["lang"] == "en"
    assert at.button(key="toggle_lang_btn").label == "🌐 Cambiar a Español"
    assert any("Measurement-Error Regression" in s.value for s in at.subheader)
    labels = {m.label for m in at.metric}
    assert {"SLR Slope", "GOR2 Slope", "GOR1 Slope"} <= labels

    at.button(key="toggle_lang_btn").click().run()
    assert not at.exception, at.exception
    assert at.session_state["lang"] == "es"
    assert any("Regresión con Error de Medición" in s.value for s in at.subheader)

