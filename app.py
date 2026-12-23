"""Aplicación web interactiva en Streamlit para el curso Sistemas Inteligentes.

Doctorado en Inteligencia Artificial — Áreas Temáticas (Página 2 del programa):
  1. Inteligencia Artificial (1.a - 1.b)
  2. Resolución de Problemas por Búsquedas (2.a - 2.f)
  3. Ingeniería del Conocimiento (3.a - 3.f)
  4. Razonamiento Artificial (4.a - 4.e) — integrado con `bayes_reasoning.py`
  5. Sistemas Expertos (5.a)

Ejecución:
    streamlit run app.py
"""

from __future__ import annotations

import importlib
import io
import os
import random
import tempfile
import warnings
from typing import Any, Dict, List, Tuple

# Evitar warnings de Matplotlib si ~/.matplotlib no es escribible
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_sistemas_inteligentes"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from cervical_stats import (
    CANCER_TARGETS,
    DEFAULT_UCI_CSV,
    RECOMMENDED_SHAP_PAIRS,
    SCENARIO_SPECS,
    available_cancer_predictors,
    bootstrap_comparison_with_rf,
    bootstrap_comparison_with_rf_gor1,
    bootstrap_comparison_with_shap,
    bootstrap_parameters,
    compare_methods,
    compare_cancer_with_gor_slr,
    compare_with_ai_eiv,
    compare_with_rf,
    compare_with_rf_gor1,
    compare_with_shap,
    compute_global_shap_ranking,
    eta_sensitivity,
    eta_sensitivity_with_rf,
    eta_sensitivity_with_rf_gor1,
    eta_sensitivity_with_shap,
    fit_all,
    fit_multivariate_cancer_models,
    generate_benchmark_sample,
    generate_comparative_analysis,
    generate_synthetic_cervical_data,
    load_paired_csv,
    load_uci_cervical_dataset,
    load_uci_pair,
    run_monte_carlo_benchmark,
)
from cervical_stats.plotting import (
    plot_eta_sensitivity,
    plot_eta_sensitivity_with_shap,
    plot_cancer_model_trends,
    plot_cancer_vs_gor_slr,
    plot_global_rf_importance,
    plot_global_shap_attribution,
    plot_monte_carlo_benchmark,
    plot_multivariate_cancer_roc_pr,
    plot_multivariate_coefficients,
    plot_regression_comparison,
    plot_regression_with_ai_eiv,
    plot_regression_with_rf,
    plot_regression_with_rf_gor1,
    plot_regression_with_shap,
)
from cervical_stats.synthetic_data import X_COL, X_TRUE_COL, Y_COL

from si_module.content import (
    UNITS,
    get_all_questions,
    get_all_subtopics,
    get_module_stats,
    get_subtopic_by_id,
    get_unit_by_id,
    get_unit_questions,
    search_subtopics,
)
from si_module.i18n import t as _i18n_t, unit_title as _i18n_unit_title
from si_module.models import Question, Subtopic, Unit
from si_module.simulators import (
    BAYES_PRESETS,
    ROMANIA_GRAPH,
    bayes_sensitivity_curve,
    multimodal_objective,
    run_bayes_simulation,
    run_genetic_algorithm,
    run_graph_search,
    run_hill_climbing,
    run_mamdani_thermal_controller,
    run_tabu_search,
)
from si_module.storage import (
    load_progress,
    record_quiz_attempt,
    reset_progress,
    set_exercise_completed,
    set_subtopic_completed,
)
from si_module.videos import RECOMMENDED_CHANNEL_URL, REGRESSION_LAB_VIDEOS

# ---------------------------------------------------------------------------
# Configuración de página y estilos visuales
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Sistemas Inteligentes | Módulo de Posgrado",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}
.hero-card {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #f8fafc;
    padding: 1.5rem 1.8rem;
    border-radius: 14px;
    margin-bottom: 1.25rem;
    border: 1px solid rgba(148, 163, 184, 0.25);
}
.hero-card h1, .hero-card h2, .hero-card p {
    color: #f8fafc !important;
    margin-bottom: 0.35rem;
}
.badge {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: #dbeafe;
    color: #1e40af;
    margin-right: 0.4rem;
}
.badge-adv {
    background: #fee2e2;
    color: #991b1b;
}
.badge-mid {
    background: #fef3c7;
    color: #92400e;
}
.badge-bas {
    background: #dcfce7;
    color: #166534;
}
.case-box {
    background: #f8fafc;
    border-left: 4px solid #2563eb;
    padding: 1rem 1.25rem;
    border-radius: 0 10px 10px 0;
    margin: 0.8rem 0;
    color: #0f172a;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Utilidades de estado y formato
# ---------------------------------------------------------------------------

NAV_KEY_MAP: Dict[str, str] = {
    "Inicio y Progreso": "nav_home",
    "Estudio por Tema": "nav_study",
    "Evaluaciones Integradoras": "nav_exams",
    "Laboratorios Interactivos": "nav_labs",
}


def _lang() -> str:
    return str(st.session_state.get("lang", "es"))


def _t(key: str, **kwargs: Any) -> str:
    return _i18n_t(key, lang=_lang(), **kwargs)


def _unit_title(unit: Unit) -> str:
    return _i18n_unit_title(unit.id, unit.title, lang=_lang())


def _init_session_state() -> None:
    if "lang" not in st.session_state:
        st.session_state["lang"] = "es"
    if "nav_section" not in st.session_state:
        st.session_state["nav_section"] = "Inicio y Progreso"
    if "selected_unit_id" not in st.session_state:
        st.session_state["selected_unit_id"] = UNITS[0].id
    if "selected_subtopic_id" not in st.session_state:
        st.session_state["selected_subtopic_id"] = UNITS[0].subtopics[0].id
    if "quiz_seeds" not in st.session_state:
        st.session_state["quiz_seeds"] = {}


def _go_to_subtopic(unit_id: str, subtopic_id: str) -> None:
    st.session_state["nav_section"] = "Estudio por Tema"
    st.session_state["selected_unit_id"] = unit_id
    st.session_state["selected_subtopic_id"] = subtopic_id


def _difficulty_badge(difficulty: str) -> str:
    cls = "badge-bas"
    if difficulty == "Intermedio":
        cls = "badge-mid"
    elif difficulty == "Avanzado":
        cls = "badge-adv"
    label = _t(f"diff_{difficulty}") if f"diff_{difficulty}" in ("diff_Básico", "diff_Intermedio", "diff_Avanzado") else difficulty
    return f'<span class="badge {cls}">{label}</span>'


# ---------------------------------------------------------------------------
# Renderizado de Simuladores Interactivos
# ---------------------------------------------------------------------------

def render_search_simulator() -> None:
    st.subheader(_t("search_lab_title"))
    st.caption(_t("search_lab_caption"))

    cities = sorted(ROMANIA_GRAPH.keys())
    col1, col2, col3 = st.columns([2, 2, 3])
    with col1:
        start = st.selectbox(_t("search_start"), cities, index=cities.index("Arad"), key="sim_search_start")
    with col2:
        goal = st.selectbox(_t("search_goal"), cities, index=cities.index("Bucharest"), key="sim_search_goal")
    with col3:
        selected_algos = st.multiselect(
            _t("search_algos"),
            ["BFS", "DFS", "UCS", "Greedy", "A*"],
            default=["BFS", "UCS", "Greedy", "A*"],
            key="sim_search_algos",
        )

    if goal != "Bucharest":
        st.info(_t("search_bucharest_note"))

    if not selected_algos:
        st.warning(_t("search_select_one"))
        return

    rows = []
    results = []
    for algo in selected_algos:
        res = run_graph_search(algo, start=start, goal=goal)
        results.append(res)
        rows.append(
            {
                _t("col_algo"): res["algorithm"],
                _t("col_cost"): res["cost"],
                _t("col_steps"): res["steps"],
                _t("col_expanded"): res["nodes_expanded"],
                _t("col_frontier"): res["max_frontier"],
                _t("col_path"): " → ".join(res["path"]),
            }
        )

    st.dataframe(rows, width="stretch", hide_index=True)

    c_chart, c_trace = st.columns([1.2, 1.0])
    with c_chart:
        fig, ax = plt.subplots(figsize=(6.0, 3.4))
        names = [r["algorithm"] for r in results]
        expanded = [r["nodes_expanded"] for r in results]
        costs = [r["cost"] for r in results]

        x = np.arange(len(names))
        width = 0.36
        ax.bar(x - width / 2, expanded, width, label=_t("col_expanded"), color="#2563eb")
        ax2 = ax.twinx()
        ax2.bar(x + width / 2, costs, width, label=_t("search_plot_cost"), color="#10b981", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel(_t("col_expanded"), color="#1d4ed8")
        ax2.set_ylabel(_t("search_plot_cost_y"), color="#047857")
        ax.set_title(_t("search_plot_title", start=start, goal=goal))
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c_trace:
        st.markdown(_t("search_trace_header"))
        for r in results:
            with st.expander(
                _t("search_trace_exp", algo=r["algorithm"], nodes=r["nodes_expanded"], cost=r["cost"]),
                expanded=(r["algorithm"] == "A*"),
            ):
                st.code(" → ".join(r["expanded_order"]), language="text")


def render_metaheuristics_simulator() -> None:
    st.subheader(_t("meta_lab_title"))
    st.caption(_t("meta_lab_caption"))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        x0 = st.slider(_t("meta_x0"), -3.8, 3.8, -2.8, 0.1, key="sim_meta_x0")
    with c2:
        tabu_tenure = st.slider(_t("meta_tenure"), 2, 20, 8, 1, key="sim_meta_tenure")
    with c3:
        pop_size = st.slider(_t("meta_pop"), 10, 60, 24, 2, key="sim_meta_pop")
    with c4:
        mut_rate = st.slider(_t("meta_mut"), 0.0, 0.6, 0.2, 0.05, key="sim_meta_mut")

    hc = run_hill_climbing(x0=x0)
    ts = run_tabu_search(x0=x0, tabu_tenure=tabu_tenure)
    ga = run_genetic_algorithm(pop_size=pop_size, mutation_rate=mut_rate)

    xs_grid = np.linspace(-4.0, 4.0, 1000)
    ys_grid = multimodal_objective(xs_grid)
    global_idx = int(np.argmax(ys_grid))
    true_x, true_fx = float(xs_grid[global_idx]), float(ys_grid[global_idx])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(_t("meta_global_ref"), f"f({true_x:.2f}) = {true_fx:.3f}")
    m2.metric("Hill Climbing", f"{hc['best_fx']:.3f}", f"x = {hc['best_x']:.2f}")
    m3.metric("Tabu Search", f"{ts['best_fx']:.3f}", f"x = {ts['best_x']:.2f}")
    m4.metric(_t("meta_ga_name"), f"{ga['best_fx']:.3f}", f"x = {ga['best_x']:.2f}")

    col_left, col_right = st.columns(2)
    with col_left:
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        ax.plot(xs_grid, ys_grid, color="#334155", linewidth=1.8, label="f(x)")
        ax.scatter([x0], [multimodal_objective(x0)], color="#64748b", s=70, marker="s", zorder=5, label=_t("meta_start_lbl"))
        ax.scatter([hc["best_x"]], [hc["best_fx"]], color="#ef4444", s=95, marker="o", zorder=6, label=_t("meta_hc_lbl"))
        ax.scatter([ts["best_x"]], [ts["best_fx"]], color="#f59e0b", s=110, marker="^", zorder=7, label=_t("meta_ts_lbl"))
        ax.scatter([ga["best_x"]], [ga["best_fx"]], color="#10b981", s=120, marker="*", zorder=8, label=_t("meta_ga_lbl"))
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.set_title(_t("meta_landscape_title"))
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=0.3, linestyle="--")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        fig2, ax2 = plt.subplots(figsize=(6.2, 3.8))
        ax2.plot(ga["best_fx_history"], color="#10b981", linewidth=2.0, label=_t("meta_ga_best"))
        ax2.plot(ga["mean_fx_history"], color="#3b82f6", linestyle="--", linewidth=1.6, label=_t("meta_ga_mean"))
        ax2.axhline(true_fx, color="#0f172a", linestyle=":", linewidth=1.2, label=_t("meta_global_opt"))
        ax2.set_xlabel(_t("meta_gen"))
        ax2.set_ylabel(_t("meta_fit_y"))
        ax2.set_title(_t("meta_conv_title"))
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.3, linestyle="--")
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)


def render_bayes_simulator() -> None:
    st.subheader(_t("bayes_lab_title"))
    st.caption(_t("bayes_lab_caption"))

    preset_name = st.selectbox(
        _t("bayes_preset"),
        list(BAYES_PRESETS.keys()),
        key="sim_bayes_preset",
    )
    preset = BAYES_PRESETS[preset_name]
    st.caption(f"📌 {preset['descripcion']}")

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        st.markdown(_t("bayes_s1"))
        prev1 = st.slider(_t("bayes_prev1"), 0.05, 50.0, float(preset["prevalencia"] * 100), 0.05, key="b_p1") / 100.0
        sens1 = st.slider(_t("bayes_sens1"), 50.0, 99.9, float(preset["sensibilidad"] * 100), 0.1, key="b_s1") / 100.0
        esp1 = st.slider(_t("bayes_esp1"), 50.0, 99.9, float(preset["especificidad"] * 100), 0.1, key="b_e1") / 100.0
        pob1 = st.number_input(_t("bayes_cohort"), min_value=1000, max_value=1_000_000, value=int(preset["poblacion"]), step=10_000, key="b_n1")
        res1 = run_bayes_simulation(prev1, sens1, esp1, int(pob1))

    with col_e2:
        st.markdown(_t("bayes_s2"))
        prev2 = st.slider(_t("bayes_prev2"), 0.05, 50.0, 15.0, 0.05, key="b_p2") / 100.0
        sens2 = st.slider(_t("bayes_sens2"), 50.0, 99.9, 95.0, 0.1, key="b_s2") / 100.0
        esp2 = st.slider(_t("bayes_esp2"), 50.0, 99.9, 90.0, 0.1, key="b_e2") / 100.0
        res2 = run_bayes_simulation(prev2, sens2, esp2, int(pob1))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(_t("bayes_vpp1"), f"{res1['vpp'] * 100:.2f}%", f"FPR: {res1['tasa_falsos_positivos'] * 100:.1f}%")
    k2.metric(_t("bayes_vpn1"), f"{res1['vpn'] * 100:.2f}%", f"P(+): {res1['evidencia_positiva'] * 100:.2f}%")
    k3.metric(_t("bayes_vpp2"), f"{res2['vpp'] * 100:.2f}%", f"Δ {(res2['vpp'] - res1['vpp']) * 100:+.2f} pp")
    fn1 = res1["frecuencias_naturales"]
    k4.metric(_t("bayes_tp_fp"), f"{fn1['verdaderos_positivos']:,} TP", f"{fn1['falsos_positivos']:,} FP")

    g1, g2 = st.columns(2)
    with g1:
        prevals, vpps = bayes_sensitivity_curve(sens1, esp1)
        fig, ax = plt.subplots(figsize=(6.0, 3.6))
        ax.plot(prevals * 100, vpps * 100, color="#2563eb", linewidth=2.2, label=_t("bayes_curve_lbl"))
        ax.scatter([prev1 * 100], [res1["vpp"] * 100], color="#dc2626", s=85, zorder=6, label=_t("bayes_s1_lbl"))
        ax.scatter([prev2 * 100], [res2["vpp"] * 100], color="#10b981", s=85, zorder=6, label=_t("bayes_s2_lbl"))
        ax.set_xlabel(_t("bayes_xlabel"))
        ax.set_ylabel(_t("bayes_ylabel"))
        ax.set_title(_t("bayes_title1"))
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, linestyle="--")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with g2:
        fig2, ax2 = plt.subplots(figsize=(6.0, 3.6))
        fn2 = res2["frecuencias_naturales"]
        labels = [_t("bayes_s1_lbl"), _t("bayes_s2_lbl")]
        vps = [fn1["verdaderos_positivos"], fn2["verdaderos_positivos"]]
        fps = [fn1["falsos_positivos"], fn2["falsos_positivos"]]
        x = np.arange(len(labels))
        ax2.bar(x, vps, width=0.45, label=_t("bayes_tp_bar"), color="#10b981")
        ax2.bar(x, fps, width=0.45, bottom=vps, label=_t("bayes_fp_bar"), color="#ef4444", alpha=0.85)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        ax2.set_ylabel(_t("bayes_bar_y"))
        ax2.set_title(_t("bayes_title2", n=int(pob1)))
        ax2.legend(fontsize=8)
        ax2.grid(axis="y", alpha=0.3, linestyle="--")
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)


def render_fuzzy_simulator() -> None:
    st.subheader(_t("fuzzy_lab_title"))
    st.caption(_t("fuzzy_lab_caption"))

    c1, c2 = st.columns(2)
    with c1:
        temp = st.slider(_t("fuzzy_temp"), 0.0, 45.0, 26.0, 0.5, key="sim_fuzzy_temp")
    with c2:
        hum = st.slider(_t("fuzzy_hum"), 0.0, 100.0, 55.0, 1.0, key="sim_fuzzy_hum")

    out = run_mamdani_thermal_controller(temp, hum)

    m1, m2, m3 = st.columns(3)
    m1.metric(_t("fuzzy_m_temp"), f"{out['temperature_c']:.1f} °C")
    m2.metric(_t("fuzzy_m_hum"), f"{out['humidity_pct']:.0f} %")
    m3.metric(_t("fuzzy_m_pow"), f"{out['crisp_power_pct']:.2f} %")

    col_info, col_plot = st.columns([1.0, 1.4])
    with col_info:
        st.markdown(_t("fuzzy_step1"))
        st.dataframe(
            [{_t("fuzzy_col_set"): k, _t("fuzzy_col_deg"): v} for k, v in out["fuzzification"].items()],
            width="stretch",
            hide_index=True,
        )
        st.markdown(_t("fuzzy_step2"))
        st.dataframe(
            [{_t("fuzzy_col_rule"): k, _t("fuzzy_col_alpha"): v} for k, v in out["rules"].items()],
            width="stretch",
            hide_index=True,
        )

    with col_plot:
        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        u = out["u_power"]
        ax.plot(u, out["mf_low"], linestyle="--", color="#3b82f6", alpha=0.65, label=_t("fuzzy_low"))
        ax.plot(u, out["mf_med"], linestyle="--", color="#f59e0b", alpha=0.65, label=_t("fuzzy_med"))
        ax.plot(u, out["mf_high"], linestyle="--", color="#ef4444", alpha=0.65, label=_t("fuzzy_high"))
        ax.fill_between(u, 0, out["aggregated"], color="#6366f1", alpha=0.35, label=_t("fuzzy_agg"))
        ax.plot(u, out["aggregated"], color="#312e81", linewidth=2.0)
        ax.axvline(
            out["crisp_power_pct"], color="#dc2626", linewidth=2.2, linestyle="-",
            label=_t("fuzzy_centroid", val=out["crisp_power_pct"]),
        )
        ax.set_xlabel(_t("fuzzy_xlabel"))
        ax.set_ylabel(_t("fuzzy_ylabel"))
        ax.set_ylim(-0.02, 1.08)
        ax.set_title(_t("fuzzy_plot_title"))
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3, linestyle="--")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def _fig_to_png_bytes(fig: Any, dpi: int = 300) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def _cached_uci_dataset(_schema_version: int = 3) -> pd.DataFrame:
    import cervical_stats.shap_comparison as _sc

    return _sc.load_uci_cervical_dataset(DEFAULT_UCI_CSV)


@st.cache_data(show_spinner=False)
def _cached_uci_global_report(
    test_size: float = 0.25,
    n_estimators: int = 55,
    learning_rate: float = 0.08,
    max_depth: int = 3,
    min_samples_leaf: int = 12,
    l2_reg: float = 3.0,
    rf_estimators: int = 80,
    rf_max_depth: int = 6,
    rf_min_samples_leaf: int = 5,
    rf_max_features: str = "sqrt",
    seed: int = 42,
    _schema_version: int = 3,
) -> Any:
    import cervical_stats.shap_comparison as _sc

    if (
        not hasattr(_sc.GlobalSHAPReport, "__dataclass_fields__")
        or "rf_roc_auc_test" not in _sc.GlobalSHAPReport.__dataclass_fields__
    ):
        importlib.reload(_sc)
    df_uci = _sc.load_uci_cervical_dataset(DEFAULT_UCI_CSV)
    return _sc.compute_global_shap_ranking(
        df_uci,
        target_col="Biopsy",
        test_size=test_size,
        n_estimators=n_estimators,
        rf_estimators=rf_estimators,
        rf_max_depth=rf_max_depth,
        rf_min_samples_leaf=rf_min_samples_leaf,
        rf_max_features=rf_max_features,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        l2_reg=l2_reg,
        seed=seed,
    )


def render_regression_lab() -> None:
    """Laboratorio SLR vs GOR2 vs GOR1 vs SHAP (paquete `cervical_stats`)."""
    lang = _lang()
    st.subheader(_t("reg_title"))
    st.caption(_t("reg_caption"))

    with st.expander(_t("reg_math_exp"), expanded=False):
        st.markdown(_t("reg_math_slr"))
        st.markdown(_t("reg_math_gor2"))
        st.latex(
            r"\beta_1 = \frac{S_y^2 - \eta S_x^2 + \sqrt{(S_y^2 - \eta S_x^2)^2 + 4\eta S_{xy}^2}}{2 S_{xy}},"
            r"\qquad \beta_0 = \bar{Y} - \beta_1 \bar{X}"
        )
        st.markdown(_t("reg_math_gor1"))
        st.latex(
            r"x_i = X_i + \frac{\beta_1 (Y_i - \beta_1 X_i - \beta_0)}{\eta + \beta_1^2},\qquad"
            r"\beta_{1,\mathrm{GOR1}} = \beta_1 a,\quad \beta_{0,\mathrm{GOR1}} = \beta_1 b + \beta_0"
        )
        st.info(_t("reg_math_info"))

    source_labels = {
        "synthetic": _t("reg_src_synth"),
        "ai_eiv": _t("reg_src_ai_eiv"),
        "csv": _t("reg_src_csv"),
        "uci_shap": _t("reg_src_uci_shap"),
        "uci_rf": _t("reg_src_uci_rf"),
        "uci_rf_gor1": _t("reg_src_uci_rf_gor1"),
    }
    source = st.radio(
        _t("reg_source_label"),
        ["synthetic", "ai_eiv", "csv", "uci_shap", "uci_rf", "uci_rf_gor1"],
        format_func=source_labels.__getitem__,
        horizontal=True,
        key="reg_source",
    )

    if source == "ai_eiv":
        _render_ai_eiv_mode(lang)
        return

    truth: Dict[str, Any] = {}
    x_label, y_label = _t("reg_xlabel_default"), _t("reg_ylabel_default")
    if source == "synthetic":
        c1, c2, c3 = st.columns(3)
        with c1:
            n = st.slider(_t("reg_n"), 20, 500, 100, 10, key="reg_n")
            seed = int(st.number_input(_t("reg_seed"), min_value=0, max_value=10_000, value=42, step=1, key="reg_seed"))
        with c2:
            true_slope = st.slider(_t("reg_true_slope"), 0.50, 1.50, 1.05, 0.01, key="reg_slope")
            true_intercept = st.slider(_t("reg_true_intercept"), -20.0, 30.0, 5.0, 0.5, key="reg_intercept")
        with c3:
            sigma_x = st.slider(_t("reg_sx"), 0.0, 30.0, 8.0, 0.5, key="reg_sx")
            sigma_y = st.slider(_t("reg_sy"), 0.0, 30.0, 8.0, 0.5, key="reg_sy")
        df = generate_synthetic_cervical_data(
            n=n, true_slope=true_slope, true_intercept=true_intercept, sigma_x=sigma_x, sigma_y=sigma_y, seed=seed
        )
        x, y = df[X_COL].to_numpy(), df[Y_COL].to_numpy()
        truth = {"true_slope": true_slope, "true_intercept": true_intercept, "x_true": df[X_TRUE_COL].to_numpy()}
        if sigma_x > 0 and sigma_y > 0:
            st.caption(_t("reg_true_eta", val=sigma_y**2 / sigma_x**2))
        with st.expander(_t("reg_view_data")):
            st.dataframe(df, hide_index=True, width="stretch")
            st.download_button(
                _t("reg_dl_synth"),
                df.to_csv(index=False, float_format="%.4f").encode("utf-8"),
                file_name="cervical_nuclear_area_synthetic.csv",
                mime="text/csv",
                key="reg_dl_synth",
            )
    elif source in {"uci_shap", "uci_rf", "uci_rf_gor1"}:
        is_rf_mode = source in {"uci_rf", "uci_rf_gor1"}
        is_rf_gor1_mode = source == "uci_rf_gor1"
        if not DEFAULT_UCI_CSV.exists():
            st.error(_t("reg_uci_missing_err", path=DEFAULT_UCI_CSV))
            return
        df_uci = _cached_uci_dataset(3)

        if is_rf_gor1_mode:
            with st.expander(_t("reg_rf_gor1_math_exp"), expanded=True):
                st.markdown(_t("reg_rf_gor1_math_intro"))
                st.markdown("---")
                st.markdown(_t("reg_rf_gor1_step1"))
                st.latex(
                    r"x_i = X_i + \frac{\beta_1 (Y_i - \beta_1 X_i - \beta_0)}{\eta + \beta_1^2}, \qquad "
                    r"x_i = a X_i + b, \qquad "
                    r"m_{\mathrm{GOR1}} = \beta_1 a, \qquad c_{\mathrm{GOR1}} = \beta_1 b + \beta_0"
                )
                st.markdown(_t("reg_rf_gor1_step2"))
                st.latex(
                    r"\hat{Y}_{\mathrm{RF\text{-}GOR1}}(X) = (1 - \alpha)\,\hat{f}_{\mathrm{RF}}^{\star}(aX + b) "
                    r"+ \alpha\,\bigl(m_{\mathrm{GOR1}} X + c_{\mathrm{GOR1}}\bigr)"
                )
                st.markdown(_t("reg_rf_gor1_step3"))
                st.latex(
                    r"m_{\mathrm{RF},X} = \frac{\operatorname{Cov}\!\bigl(X,\, \hat{f}_{\mathrm{RF}}^{\star}(aX+b)\bigr)}{\operatorname{Var}(X)}, "
                    r"\qquad c_{\mathrm{RF},X} = \overline{\hat{f}_{\mathrm{RF}}^{\star}} - m_{\mathrm{RF},X}\bar{X}"
                )
                st.latex(
                    r"\hat{f}_{\mathrm{RF}}^{\star}(aX + b) = "
                    r"\underbrace{m_{\mathrm{RF}}^{\star}(aX + b) + c_{\mathrm{RF}}^{\star}}_{\text{Tendencia lineal de RF}}"
                    r" + \underbrace{\delta_{\mathrm{RF}}^{\star}(aX + b)}_{\text{Desviación no lineal pura}}"
                    if lang == "es"
                    else r"\hat{f}_{\mathrm{RF}}^{\star}(aX + b) = "
                    r"\underbrace{m_{\mathrm{RF}}^{\star}(aX + b) + c_{\mathrm{RF}}^{\star}}_{\text{RF linear trend}}"
                    r" + \underbrace{\delta_{\mathrm{RF}}^{\star}(aX + b)}_{\text{Pure non-linear deviation}}"
                )
                st.markdown(_t("reg_rf_gor1_step3_ortho"))
                st.latex(
                    r"\overline{\delta_{\mathrm{RF}}^{\star}} = 0, \qquad "
                    r"\operatorname{Cov}\!\bigl(X,\, \delta_{\mathrm{RF}}^{\star}(aX + b)\bigr) = 0"
                )
                st.markdown(_t("reg_rf_gor1_step4"))
                st.latex(
                    r"\hat{Y}_{\mathrm{RF\text{-}GOR1}}(X) = (1 - \alpha)\Bigl[m_{\mathrm{RF}}^{\star}(aX + b) + c_{\mathrm{RF}}^{\star} + \delta_{\mathrm{RF}}^{\star}(aX + b)\Bigr]"
                    r" + \alpha\,\bigl(m_{\mathrm{GOR1}} X + c_{\mathrm{GOR1}}\bigr)"
                )
                st.latex(
                    r"\hat{Y}_{\mathrm{RF\text{-}GOR1}}(X) = "
                    r"\underbrace{\Bigl[(1 - \alpha)(m_{\mathrm{RF}}^{\star}\,a) + \alpha\,m_{\mathrm{GOR1}}\Bigr]}_{m_{\mathrm{RF\text{-}GOR1}}}\,X"
                    r" + \underbrace{\Bigl[(1 - \alpha)(m_{\mathrm{RF}}^{\star}\,b + c_{\mathrm{RF}}^{\star}) + \alpha\,c_{\mathrm{GOR1}}\Bigr]}_{c_{\mathrm{RF\text{-}GOR1}}}"
                    r" + \underbrace{(1 - \alpha)\,\delta_{\mathrm{RF}}^{\star}(aX + b)}_{\text{Corrección no lineal}}"
                    if lang == "es"
                    else r"\hat{Y}_{\mathrm{RF\text{-}GOR1}}(X) = "
                    r"\underbrace{\Bigl[(1 - \alpha)(m_{\mathrm{RF}}^{\star}\,a) + \alpha\,m_{\mathrm{GOR1}}\Bigr]}_{m_{\mathrm{RF\text{-}GOR1}}}\,X"
                    r" + \underbrace{\Bigl[(1 - \alpha)(m_{\mathrm{RF}}^{\star}\,b + c_{\mathrm{RF}}^{\star}) + \alpha\,c_{\mathrm{GOR1}}\Bigr]}_{c_{\mathrm{RF\text{-}GOR1}}}"
                    r" + \underbrace{(1 - \alpha)\,\delta_{\mathrm{RF}}^{\star}(aX + b)}_{\text{Non-linear correction}}"
                )
                st.markdown(_t("reg_rf_gor1_step4_final"))
                st.latex(
                    r"\hat{Y}_{\mathrm{RF\text{-}GOR1}}(X) = "
                    r"\underbrace{m_{\mathrm{RF\text{-}GOR1}}\,X + c_{\mathrm{RF\text{-}GOR1}}}_{\text{Recta adaptada } Y = mx + c}"
                    r" + (1 - \alpha)\,\delta_{\mathrm{RF}}^{\star}(aX + b)"
                    if lang == "es"
                    else r"\hat{Y}_{\mathrm{RF\text{-}GOR1}}(X) = "
                    r"\underbrace{m_{\mathrm{RF\text{-}GOR1}}\,X + c_{\mathrm{RF\text{-}GOR1}}}_{\text{Adapted line } Y = mx + c}"
                    r" + (1 - \alpha)\,\delta_{\mathrm{RF}}^{\star}(aX + b)"
                )
                st.markdown("---")
                st.markdown(_t("reg_rf_gor1_glossary"))
                st.info(_t("reg_rf_gor1_math_note"))
        preset_labels = [f"{a}  vs  {b}  —  {desc}" for a, b, desc in RECOMMENDED_SHAP_PAIRS]
        custom_pair = st.checkbox(_t("reg_uci_custom_pair"), value=False, key=f"reg_uci_custom_{source}")
        if not custom_pair:
            p_idx = st.selectbox(
                _t("reg_uci_rf_pair_preset" if is_rf_mode else "reg_uci_pair_preset"),
                range(len(RECOMMENDED_SHAP_PAIRS)),
                format_func=lambda i: preset_labels[i],
                key=f"reg_uci_preset_idx_{source}",
            )
            x_col, y_col, _ = RECOMMENDED_SHAP_PAIRS[p_idx]
        else:
            numeric_cols = [c for c in df_uci.columns if df_uci[c].notna().sum() >= 10 and df_uci[c].nunique(dropna=True) > 2]
            cx, cy = st.columns(2)
            x_col = cx.selectbox(
                _t("reg_xcol"),
                numeric_cols,
                index=numeric_cols.index("Age") if "Age" in numeric_cols else 0,
                key=f"reg_uci_xcol_{source}",
            )
            y_default = numeric_cols.index("Num of pregnancies") if "Num of pregnancies" in numeric_cols else 1
            y_col = cy.selectbox(_t("reg_ycol"), numeric_cols, index=y_default, key=f"reg_uci_ycol_{source}")
            if x_col == y_col:
                st.warning(_t("reg_diff_cols"))
                return

        if is_rf_mode:
            with st.expander(_t("reg_uci_rf_global_exp"), expanded=False):
                st.markdown(_t("reg_params_global_rf"))
                gp1, gp2, gp3 = st.columns(3)
                g_rf_test = gp1.slider(_t("reg_p_test_size"), 0.15, 0.40, 0.25, 0.05, key="g_rf_test")
                g_rf_nest = gp1.slider(_t("reg_p_nest"), 20, 200, 80, 10, key="g_rf_nest")
                g_rf_depth = gp2.slider(_t("reg_p_depth"), 2, 12, 6, 1, key="g_rf_depth")
                g_rf_leaf = gp2.slider(_t("reg_p_leaf"), 1, 25, 5, 1, key="g_rf_leaf")
                g_rf_mf = gp3.selectbox(_t("reg_p_max_feat"), ["sqrt", "log2", "all"], index=0, key="g_rf_mf")
                g_rf_seed = int(gp3.number_input(_t("reg_p_seed"), 0, 10_000, 42, 1, key="g_rf_seed"))

                global_report = _cached_uci_global_report(
                    test_size=g_rf_test,
                    rf_estimators=g_rf_nest,
                    rf_max_depth=g_rf_depth,
                    rf_min_samples_leaf=g_rf_leaf,
                    rf_max_features=g_rf_mf,
                    seed=g_rf_seed,
                    _schema_version=3,
                )
                st.caption(_t("reg_uci_rf_global_caption", rf_auc=global_report.rf_roc_auc_test))
                gc1, gc2 = st.columns([1.25, 1.0])
                with gc1:
                    fig_g = plot_global_rf_importance(
                        global_report.ranking, selected_pair=(x_col, y_col), lang=lang
                    )
                    st.pyplot(fig_g)
                    plt.close(fig_g)
                with gc2:
                    rf_tbl = (
                        global_report.ranking[["rf_rank", "feature", "rf_gini_importance", "missing_pct"]]
                        .sort_values("rf_gini_importance", ascending=False)
                        .head(10)
                    )
                    st.dataframe(
                        rf_tbl.style.format({"rf_gini_importance": "{:.4f}", "missing_pct": "{:.1f}%"}),
                        hide_index=True,
                        width="stretch",
                    )
        else:
            with st.expander(_t("reg_uci_global_exp"), expanded=False):
                st.markdown(_t("reg_params_global_shap"))
                gs1, gs2, gs3 = st.columns(3)
                g_s_test = gs1.slider(_t("reg_p_test_size"), 0.15, 0.40, 0.25, 0.05, key="g_s_test")
                g_s_nest = gs1.slider(_t("reg_p_nest"), 15, 120, 55, 5, key="g_s_nest")
                g_s_lr = gs2.slider(_t("reg_p_lr"), 0.01, 0.30, 0.08, 0.01, key="g_s_lr")
                g_s_depth = gs2.slider(_t("reg_p_depth"), 1, 6, 3, 1, key="g_s_depth")
                g_s_leaf = gs3.slider(_t("reg_p_leaf"), 3, 30, 12, 1, key="g_s_leaf")
                g_s_l2 = gs3.slider(_t("reg_p_l2"), 0.0, 20.0, 3.0, 0.5, key="g_s_l2")
                g_s_seed = int(st.number_input(_t("reg_p_seed"), 0, 10_000, 42, 1, key="g_s_seed"))

                global_report = _cached_uci_global_report(
                    test_size=g_s_test,
                    n_estimators=g_s_nest,
                    learning_rate=g_s_lr,
                    max_depth=g_s_depth,
                    min_samples_leaf=g_s_leaf,
                    l2_reg=g_s_l2,
                    seed=g_s_seed,
                    _schema_version=3,
                )
                st.caption(
                    _t(
                        "reg_uci_global_caption",
                        auc=global_report.roc_auc_test,
                        err=global_report.max_efficiency_error,
                    )
                )
                gc1, gc2 = st.columns([1.25, 1.0])
                with gc1:
                    fig_g = plot_global_shap_attribution(
                        global_report.ranking, selected_pair=(x_col, y_col), lang=lang
                    )
                    st.pyplot(fig_g)
                    plt.close(fig_g)
                with gc2:
                    shap_tbl = global_report.ranking[["rank", "feature", "mean_abs_shap", "share_pct", "missing_pct"]].head(10)
                    st.dataframe(
                        shap_tbl.style.format(
                            {"mean_abs_shap": "{:.4f}", "share_pct": "{:.2f}%", "missing_pct": "{:.1f}%"}
                        ),
                        hide_index=True,
                        width="stretch",
                    )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            data = load_uci_pair(x_col=x_col, y_col=y_col, path=DEFAULT_UCI_CSV)
        for w in caught:
            st.caption(f"ℹ️ {w.message}")
        x, y = data.x, data.y
        x_label, y_label = f"{x_col} (X)", f"{y_col} (Y)"
        st.caption(_t("reg_valid_pairs", valid=x.size, dropped=data.n_dropped))
    else:
        uploaded = st.file_uploader(_t("reg_upload"), type=["csv"], key="reg_upload")
        if uploaded is None:
            st.info(_t("reg_upload_info"))
            return
        raw = uploaded.getvalue()
        try:
            preview = pd.read_csv(io.BytesIO(raw), na_values=["?", " ? ", "NA", ""])
        except Exception as exc:  # noqa: BLE001 - mostrar cualquier error de lectura al usuario
            st.error(_t("reg_read_err", err=exc))
            return
        numeric_cols = [c for c in preview.columns if pd.to_numeric(preview[c], errors="coerce").notna().any()]
        if len(numeric_cols) < 2:
            st.error(_t("reg_two_cols_err"))
            return
        cx, cy = st.columns(2)
        x_col = cx.selectbox(_t("reg_xcol"), numeric_cols, index=0, key="reg_xcol")
        y_col = cy.selectbox(_t("reg_ycol"), numeric_cols, index=1, key="reg_ycol")
        if x_col == y_col:
            st.warning(_t("reg_diff_cols"))
            return
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            data = load_paired_csv(io.BytesIO(raw), x_col, y_col, na_values=["?", " ? ", "NA", ""])
        for w in caught:
            st.warning(str(w.message))
        x, y = data.x, data.y
        x_label, y_label = f"{x_col} (X)", f"{y_col} (Y)"
        st.caption(_t("reg_valid_pairs", valid=x.size, dropped=data.n_dropped))
        if st.checkbox(_t("ai_csv_toggle"), value=True, key="csv_include_ai_eiv"):
            eta_csv = float(
                st.number_input(_t("reg_eta_input"), 0.01, 100.0, 1.0, 0.25, key="csv_ai_eta")
            )
            tbl_c, lin_c, ai_c = compare_with_ai_eiv(x, y, eta=eta_csv, cv_folds=5, seed=42)
            m_cols = st.columns(4)
            for col, name in zip(m_cols, ("SLR", "GOR2", "GOR1", "AI-EIV")):
                col.metric(
                    _t("reg_slope_metric", name=name),
                    f"{tbl_c.loc[name, 'slope']:.4f}",
                    f"c = {tbl_c.loc[name, 'intercept']:+.3f}",
                    delta_color="off",
                )
            st.success(f"**AI-EIV ($Y = MX + C$):** `{ai_c.formula_mx_c(x_col, y_col)}`")
            fig_c = plot_regression_with_ai_eiv(
                x, y, lin_c, ai_c, x_label=x_label, y_label=y_label, lang=lang
            )
            st.pyplot(fig_c)
            plt.close(fig_c)
            st.dataframe(tbl_c.drop(columns=["eta"]).T.style.format("{:.4f}"), width="stretch")
            analysis_c = generate_comparative_analysis(
                tbl_c, eta=eta_csv, x_label=x_label, y_label=y_label, has_truth=False, lang=lang
            )
            st.info(analysis_c["synthesis"])
            st.dataframe(analysis_c["summary_df"], width="stretch", hide_index=True)
            return

    ce1, ce2, ce3 = st.columns([1.1, 1.4, 1.2])
    with ce1:
        eta = float(
            st.number_input(
                _t("reg_eta_input"), min_value=0.01, max_value=100.0, value=1.0, step=0.25, key="reg_eta"
            )
        )
    with ce2:
        sens_etas = st.multiselect(
            _t("reg_sens_etas"),
            [0.25, 0.5, 1.0, 2.0, 4.0],
            default=[0.5, 1.0, 2.0],
            key="reg_sens_etas",
        )
    with ce3:
        st.write("")
        if source == "uci_rf_gor1":
            active_ml = "RF-GOR1"
        elif source == "uci_rf":
            include_ml = st.checkbox(_t("reg_rf_chk"), value=True, key="reg_include_rf_uci")
            active_ml = "RF" if include_ml else None
        else:
            include_ml = st.checkbox(_t("reg_shap_chk"), value=(source == "uci_shap"), key=f"reg_include_shap_{source}")
            active_ml = "SHAP" if include_ml else None

    shap_params: Dict[str, Any] = {}
    rf_params: Dict[str, Any] = {}
    rf_gor1_alpha = 0.5
    cv_folds = 5
    ml_seed = 42

    if active_ml == "SHAP":
        with st.expander(_t("reg_params_shap_exp"), expanded=True):
            sp1, sp2, sp3, sp4 = st.columns(4)
            s_nest = sp1.slider(_t("reg_p_nest"), 10, 200, 75, 5, key=f"p_shap_nest_{source}")
            s_lr = sp1.slider(_t("reg_p_lr"), 0.01, 0.30, 0.06, 0.01, key=f"p_shap_lr_{source}")
            s_depth = sp2.slider(_t("reg_p_depth"), 1, 6, 3, 1, key=f"p_shap_depth_{source}")
            s_leaf = sp2.slider(_t("reg_p_leaf"), 3, 40, 15, 1, key=f"p_shap_leaf_{source}")
            s_l2 = sp3.slider(_t("reg_p_l2"), 0.0, 20.0, 3.0, 0.5, key=f"p_shap_l2_{source}")
            cv_folds = sp3.slider(_t("reg_p_cv"), 3, 10, 5, 1, key=f"p_shap_cv_{source}")
            ml_seed = int(sp4.number_input(_t("reg_p_seed"), 0, 10_000, 42, 1, key=f"p_shap_seed_{source}"))
            shap_params = {
                "n_estimators": s_nest,
                "learning_rate": s_lr,
                "max_depth": s_depth,
                "min_samples_leaf": s_leaf,
                "l2_reg": s_l2,
            }
            summary_txt = (
                f"n_estimators={s_nest}, learning_rate={s_lr:.2f}, max_depth={s_depth}, "
                f"min_samples_leaf={s_leaf}, l2_reg={s_l2:.1f}, cv_folds={cv_folds}, seed={ml_seed}"
            )
            st.caption(_t("reg_p_active_summary", summary=summary_txt))
    elif active_ml == "RF":
        with st.expander(_t("reg_params_rf_exp"), expanded=True):
            rp1, rp2, rp3 = st.columns(3)
            r_nest = rp1.slider(_t("reg_p_nest"), 10, 200, 60, 5, key=f"p_rf_nest_{source}")
            r_depth = rp1.slider(_t("reg_p_depth"), 1, 8, 4, 1, key=f"p_rf_depth_{source}")
            r_leaf = rp2.slider(_t("reg_p_leaf"), 2, 40, 12, 1, key=f"p_rf_leaf_{source}")
            cv_folds = rp2.slider(_t("reg_p_cv"), 3, 10, 5, 1, key=f"p_rf_cv_{source}")
            ml_seed = int(rp3.number_input(_t("reg_p_seed"), 0, 10_000, 42, 1, key=f"p_rf_seed_{source}"))
            rf_params = {
                "n_estimators": r_nest,
                "max_depth": r_depth,
                "min_samples_leaf": r_leaf,
            }
            summary_txt = (
                f"n_estimators={r_nest}, max_depth={r_depth}, min_samples_leaf={r_leaf}, "
                f"cv_folds={cv_folds}, seed={ml_seed}"
            )
            st.caption(_t("reg_p_active_summary", summary=summary_txt))
    elif active_ml == "RF-GOR1":
        with st.expander(_t("reg_rf_gor1_params_exp"), expanded=True):
            rg1, rg2, rg3 = st.columns(3)
            rf_gor1_alpha = rg1.slider(_t("reg_p_alpha"), 0.0, 1.0, 0.50, 0.05, key="p_rfg1_alpha")
            r_nest = rg1.slider(_t("reg_p_nest"), 10, 200, 60, 5, key="p_rfg1_nest")
            r_depth = rg2.slider(_t("reg_p_depth"), 1, 8, 4, 1, key="p_rfg1_depth")
            r_leaf = rg2.slider(_t("reg_p_leaf"), 2, 40, 12, 1, key="p_rfg1_leaf")
            cv_folds = rg3.slider(_t("reg_p_cv"), 3, 10, 5, 1, key="p_rfg1_cv")
            ml_seed = int(rg3.number_input(_t("reg_p_seed"), 0, 10_000, 42, 1, key="p_rfg1_seed"))
            rf_params = {
                "n_estimators": r_nest,
                "max_depth": r_depth,
                "min_samples_leaf": r_leaf,
            }
            summary_txt = (
                f"alpha={rf_gor1_alpha:.2f}, eta={eta:g}, n_estimators={r_nest}, max_depth={r_depth}, "
                f"min_samples_leaf={r_leaf}, cv_folds={cv_folds}, seed={ml_seed}"
            )
            st.caption(_t("reg_p_active_summary", summary=summary_txt))

    ml_fit = None
    rf_std_fit = None
    try:
        if active_ml == "SHAP":
            table, fits, ml_fit = compare_with_shap(
                x, y, eta=eta, cv_folds=cv_folds, seed=ml_seed, shap_params=shap_params
            )
        elif active_ml == "RF":
            table, fits, ml_fit = compare_with_rf(
                x, y, eta=eta, cv_folds=cv_folds, seed=ml_seed, rf_params=rf_params
            )
        elif active_ml == "RF-GOR1":
            table, fits, rf_std_fit, ml_fit = compare_with_rf_gor1(
                x, y, eta=eta, alpha=rf_gor1_alpha, cv_folds=cv_folds, seed=ml_seed, rf_params=rf_params
            )
        else:
            fits = fit_all(x, y, eta)
            table = compare_methods(x, y, eta=eta, results=fits, **truth)
    except ValueError as exc:
        st.error(_t("reg_fit_err", err=exc))
        return

    if active_ml == "RF-GOR1" and ml_fit is not None and rf_std_fit is not None:
        m1, m2, m3, m4, m5 = st.columns(5)
        for col, name in zip((m1, m2, m3), ("SLR", "GOR2", "GOR1")):
            col.metric(
                _t("reg_slope_metric", name=name),
                f"{fits[name].slope:.4f}",
                _t("reg_rf_gor1_delta", val=table.loc[name, "slope_diff_GOR1"]),
                delta_color="off",
            )
        m4.metric(
            _t("reg_rf_slope_metric"),
            f"{rf_std_fit.effective_slope:.4f}",
            _t("reg_rf_gor1_delta", val=table.loc["RF", "slope_diff_GOR1"]),
            delta_color="off",
        )
        m5.metric(
            _t("reg_rf_gor1_metric"),
            f"{ml_fit.effective_slope:.4f}",
            _t("reg_rf_gor1_delta", val=table.loc["RF-GOR1", "slope_diff_GOR1"]),
            delta_color="off",
        )
        st.success(
            _t(
                "reg_rf_gor1_eq_box",
                w_rf=1.0 - ml_fit.alpha,
                a=ml_fit.a,
                b=ml_fit.b,
                alpha=ml_fit.alpha,
                b0=ml_fit.gor1_result.intercept,
                b1=ml_fit.gor1_result.slope,
                eb0=ml_fit.effective_intercept,
                eb1=ml_fit.effective_slope,
                fid=ml_fit.linear_r2_fidelity,
                lin_rmse=ml_fit.linear_rmse_vs_full,
                dist=table.loc["RF-GOR1", "RMSE_vs_GOR1"],
                dist_rf=table.loc["RF", "RMSE_vs_GOR1"],
            )
        )
        with st.container(border=True):
            st.markdown(_t("reg_rf_gor1_mxc_title"))
            st.markdown(
                _t(
                    "reg_rf_gor1_mxc_deriv",
                    w_rf=1.0 - ml_fit.alpha,
                    m_rf=ml_fit.rf_proj_slope,
                    c_rf=ml_fit.rf_proj_intercept,
                    a=ml_fit.a,
                    b=ml_fit.b,
                    alpha=ml_fit.alpha,
                    m_g1=ml_fit.gor1_result.slope,
                    c_g1=ml_fit.gor1_result.intercept,
                    m=ml_fit.m,
                    c=ml_fit.c,
                    formula=ml_fit.formula_mx_c(x_name=x_col, y_name=y_col),
                )
            )
            x_min_v, x_max_v = float(np.min(x)), float(np.max(x))
            x_probe = st.number_input(
                f"{_t('reg_rf_gor1_calc_x')} ({x_col})",
                min_value=float(x_min_v - 0.5 * max(1.0, x_max_v - x_min_v)),
                max_value=float(x_max_v + 0.5 * max(1.0, x_max_v - x_min_v)),
                value=float(round(float(np.mean(x)), 2)),
                step=0.5,
                key=f"rfg1_calc_x_{x_col}_{y_col}",
            )
            y_lin_p = float(ml_fit.predict_linear([x_probe])[0])
            y_nl_p = float(ml_fit.nonlinear_residual([x_probe])[0])
            y_full_p = float(ml_fit.predict([x_probe])[0])
            y_g1_p = float(ml_fit.gor1_result.predict([x_probe])[0])
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(_t("reg_rf_gor1_calc_lin"), f"{y_lin_p:.4f}")
            c2.metric(_t("reg_rf_gor1_calc_nl"), f"{y_nl_p:+.4f}")
            c3.metric(_t("reg_rf_gor1_calc_full"), f"{y_full_p:.4f}")
            c4.metric(_t("reg_rf_gor1_calc_gor1"), f"{y_g1_p:.4f}")

            alpha_regime = (
                _t("reg_rf_gor1_regime_0")
                if ml_fit.alpha <= 1e-9
                else (_t("reg_rf_gor1_regime_1") if ml_fit.alpha >= 1.0 - 1e-9 else _t("reg_rf_gor1_regime_mid"))
            )
            linearity_note = (
                _t("reg_rf_gor1_lin_high") if ml_fit.linear_r2_fidelity >= 0.95 else _t("reg_rf_gor1_lin_mod")
            )
            with st.expander(_t("reg_rf_gor1_interp_exp"), expanded=True):
                st.markdown(
                    _t(
                        "reg_rf_gor1_interp_body",
                        m=ml_fit.m,
                        c=ml_fit.c,
                        w_rf=1.0 - ml_fit.alpha,
                        a=ml_fit.a,
                        b=ml_fit.b,
                        x_col=x_col,
                        y_col=y_col,
                        m_g1=ml_fit.gor1_result.slope,
                        m_slr=fits["SLR"].slope,
                        m_rf=rf_std_fit.effective_slope,
                        alpha=ml_fit.alpha,
                        alpha_regime=alpha_regime,
                        fid_pct=ml_fit.linear_r2_fidelity * 100.0,
                        fid=ml_fit.linear_r2_fidelity,
                        lin_rmse=ml_fit.linear_rmse_vs_full,
                        linearity_note=linearity_note,
                        cv_rfg1=table.loc["RF-GOR1", "CV_RMSE"],
                        cv_rf=table.loc["RF", "CV_RMSE"],
                    )
                )
    elif active_ml is not None and ml_fit is not None:
        m1, m2, m3, m4 = st.columns(4)
        for col, name in zip((m1, m2, m3), ("SLR", "GOR2", "GOR1")):
            col.metric(
                _t("reg_slope_metric", name=name),
                f"{fits[name].slope:.4f}",
                _t("reg_shap_delta", val=table.loc[name, "mean_abs_SHAP"]),
                delta_color="off",
            )
        m4.metric(
            _t("reg_rf_slope_metric" if active_ml == "RF" else "reg_shap_slope_metric"),
            f"{ml_fit.effective_slope:.4f}",
            _t("reg_shap_delta", val=table.loc[active_ml, "mean_abs_SHAP"]),
            delta_color="off",
        )
    else:
        m1, m2, m3 = st.columns(3)
        for col, name in zip((m1, m2, m3), ("SLR", "GOR2", "GOR1")):
            delta = _t("reg_bias_delta", val=table.loc[name, "slope_bias"]) if truth else None
            col.metric(_t("reg_slope_metric", name=name), f"{fits[name].slope:.4f}", delta, delta_color="off")

    if active_ml is not None and ml_fit is not None:
        if active_ml == "RF-GOR1" and rf_std_fit is not None:
            fig = plot_regression_with_rf_gor1(
                x, y, fits, rf_std_fit, ml_fit, x_label=x_label, y_label=y_label, lang=lang
            )
        elif active_ml == "RF":
            fig = plot_regression_with_rf(x, y, fits, ml_fit, x_label=x_label, y_label=y_label, lang=lang)
        else:
            fig = plot_regression_with_shap(x, y, fits, ml_fit, x_label=x_label, y_label=y_label, lang=lang)
        st.pyplot(fig)
        png_main = _fig_to_png_bytes(fig)
        plt.close(fig)

        st.markdown(_t("reg_table_header", eta=eta))
        st.dataframe(table.drop(columns=["eta"]).T.style.format("{:.4f}"), width="stretch")
        best_rmse = table["RMSE"].idxmin()
        best_cv = table["CV_RMSE"].idxmin()
        st.caption(_t("reg_best_rmse", best=best_rmse) + _t("reg_best_cv", best=best_cv))
    else:
        g1, g2 = st.columns([1.25, 1.0])
        with g1:
            fig = plot_regression_comparison(
                x, y, fits, x_label=x_label, y_label=y_label,
                true_slope=truth.get("true_slope"), true_intercept=truth.get("true_intercept"),
                lang=lang,
            )
            st.pyplot(fig)
            png_main = _fig_to_png_bytes(fig)
            plt.close(fig)
        with g2:
            st.markdown(_t("reg_table_header", eta=eta))
            st.dataframe(table.drop(columns=["eta"]).T.style.format("{:.4f}"), width="stretch")
            best_rmse = table["RMSE"].idxmin()
            msg = _t("reg_best_rmse", best=best_rmse)
            if truth:
                msg += _t("reg_best_true", best=table["RMSE_true_line"].idxmin())
            st.caption(msg)

    tag = (
        "rf_gor1"
        if active_ml == "RF-GOR1"
        else ("rf" if active_ml == "RF" else ("shap" if active_ml == "SHAP" else ""))
    )
    caption_key = (
        "reg_latex_caption_rf_gor1"
        if active_ml == "RF-GOR1"
        else ("reg_latex_caption_rf" if active_ml == "RF" else ("reg_latex_caption_shap" if active_ml == "SHAP" else "reg_latex_caption"))
    )
    latex = table.to_latex(
        float_format=lambda v: f"{v:.4f}",
        caption=_t(caption_key, eta=eta),
        label=f"tab:gor_vs_{tag}" if tag else "tab:gor_comparison",
    )
    d1, d2, d3 = st.columns(3)
    d1.download_button(_t("reg_dl_csv"), table.to_csv(float_format="%.4f").encode("utf-8"),
                       file_name=f"comparison_table_{tag}.csv" if tag else "comparison_table.csv",
                       mime="text/csv", key="reg_dl_csv")
    d2.download_button(_t("reg_dl_tex"), latex.encode("utf-8"),
                       file_name=f"comparison_table_{tag}.tex" if tag else "comparison_table.tex",
                       mime="text/x-tex", key="reg_dl_tex")
    d3.download_button(_t("reg_dl_png"), png_main,
                       file_name=f"comparison_{tag}_eta_{eta:g}.png" if tag else f"comparison_eta_{eta:g}.png",
                       mime="image/png", key="reg_dl_png")

    # Análisis comparativo dinámico y detallado de cada modelo
    analysis = generate_comparative_analysis(
        table,
        eta=eta,
        alpha=rf_gor1_alpha if active_ml == "RF-GOR1" else None,
        x_label=x_label,
        y_label=y_label,
        has_truth=bool(truth),
        lang=lang,
    )
    st.markdown(_t("reg_analysis_header"))
    st.info(analysis["synthesis"])

    st.markdown(_t("reg_analysis_matrix_title"))
    st.dataframe(analysis["summary_df"], width="stretch", hide_index=True)

    model_cards = analysis["models"]
    for idx in range(0, len(model_cards), 2):
        row_cards = model_cards[idx : idx + 2]
        cols = st.columns(len(row_cards))
        for col, card in zip(cols, row_cards):
            with col:
                with st.container(border=True):
                    st.markdown(f"##### {card['method']} — {card['badge']}")
                    st.caption(card["role"])
                    if card["status"] == "error":
                        st.error(card["metrics_summary"])
                    elif card["status"] == "warning":
                        st.warning(card["metrics_summary"])
                    elif card["status"] == "success":
                        st.success(card["metrics_summary"])
                    else:
                        st.info(card["metrics_summary"])
                    st.markdown(f"- {_t('reg_analysis_strengths')} {card['strengths']}")
                    st.markdown(f"- {_t('reg_analysis_limitations')} {card['limitations']}")
                    st.markdown(f"- {_t('reg_analysis_when')} {card['when_to_use']}")

    st.download_button(
        _t("reg_dl_analysis_md"),
        analysis["markdown_report"].encode("utf-8"),
        file_name=f"comparative_analysis_{tag or 'linear'}_eta_{eta:g}.md",
        mime="text/markdown",
        key="reg_dl_analysis_md",
    )

    st.markdown(_t("reg_sens_header"))
    if not sens_etas:
        st.caption(_t("reg_sens_select"))
    else:
        if active_ml is not None:
            if active_ml == "RF-GOR1":
                sens = eta_sensitivity_with_rf_gor1(
                    x, y, etas=sorted(sens_etas), alpha=rf_gor1_alpha, cv_folds=cv_folds, seed=ml_seed, rf_params=rf_params
                )
            elif active_ml == "RF":
                sens = eta_sensitivity_with_rf(
                    x, y, etas=sorted(sens_etas), cv_folds=cv_folds, seed=ml_seed, rf_params=rf_params
                )
            else:
                sens = eta_sensitivity_with_shap(
                    x, y, etas=sorted(sens_etas), cv_folds=cv_folds, seed=ml_seed, shap_params=shap_params
                )
            fig_s = plot_eta_sensitivity_with_shap(sens, lang=lang)
            st.pyplot(fig_s)
            png_sens = _fig_to_png_bytes(fig_s)
            plt.close(fig_s)
            cols = ["slope", "intercept", "RMSE", "MAE", "CV_RMSE", "CV_R2", "mean_abs_SHAP"]
            if "RMSE_vs_GOR1" in sens.columns:
                cols.append("RMSE_vs_GOR1")
            st.dataframe(sens[cols].style.format("{:.4f}"), width="stretch")
            dc1, dc2 = st.columns(2)
            dc1.download_button(_t("reg_dl_sens"), sens.to_csv(float_format="%.4f").encode("utf-8"),
                                file_name=f"eta_sensitivity_{tag}.csv", mime="text/csv", key="reg_dl_sens")
            dc2.download_button(_t("reg_dl_sens_png"), png_sens, file_name=f"eta_sensitivity_{tag}.png",
                                mime="image/png", key="reg_dl_sens_png")
        else:
            sens = eta_sensitivity(x, y, etas=sorted(sens_etas), **truth)
            s1, s2 = st.columns([1.3, 1.0])
            with s1:
                fig_s = plot_eta_sensitivity(sens, true_slope=truth.get("true_slope"), lang=lang)
                st.pyplot(fig_s)
                png_sens = _fig_to_png_bytes(fig_s)
                plt.close(fig_s)
            with s2:
                cols = ["slope", "intercept", "RMSE", "MAE"] + (["slope_bias", "RMSE_true_line"] if truth else [])
                st.dataframe(sens[cols].style.format("{:.4f}"), width="stretch")
                st.download_button(_t("reg_dl_sens"), sens.to_csv(float_format="%.4f").encode("utf-8"),
                                   file_name="eta_sensitivity.csv", mime="text/csv", key="reg_dl_sens")
                st.download_button(_t("reg_dl_sens_png"), png_sens, file_name="eta_sensitivity.png",
                                   mime="image/png", key="reg_dl_sens_png")

    st.markdown(_t("reg_boot_header"))
    if st.checkbox(_t("reg_boot_chk"), value=False, key="reg_boot"):
        if active_ml == "RF-GOR1":
            n_boot = st.slider(_t("reg_boot_n"), 50, 500, 150, 50, key="reg_nboot")
            with st.spinner(_t("reg_boot_spin")):
                boot = bootstrap_comparison_with_rf_gor1(
                    x, y, eta=eta, alpha=rf_gor1_alpha, n_boot=n_boot, seed=ml_seed, rf_params=rf_params
                )
        elif active_ml == "RF":
            n_boot = st.slider(_t("reg_boot_n"), 50, 500, 150, 50, key="reg_nboot")
            with st.spinner(_t("reg_boot_spin")):
                boot = bootstrap_comparison_with_rf(
                    x, y, eta=eta, n_boot=n_boot, seed=ml_seed, rf_params=rf_params
                )
        elif active_ml == "SHAP":
            n_boot = st.slider(_t("reg_boot_n"), 50, 500, 150, 50, key="reg_nboot")
            with st.spinner(_t("reg_boot_spin")):
                boot = bootstrap_comparison_with_shap(
                    x, y, eta=eta, n_boot=n_boot, seed=ml_seed, shap_params=shap_params
                )
        else:
            n_boot = st.slider(_t("reg_boot_n"), 200, 3000, 1000, 100, key="reg_nboot")
            with st.spinner(_t("reg_boot_spin")):
                boot = bootstrap_parameters(x, y, eta=eta, n_boot=n_boot, seed=0)
        st.dataframe(boot.style.format("{:.4f}"), width="stretch")

    with st.expander(_t("reg_videos_exp"), expanded=False):
        v_cols = st.columns(len(REGRESSION_LAB_VIDEOS))
        for col, v in zip(v_cols, REGRESSION_LAB_VIDEOS):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{v.title}**")
                    st.caption(
                        f"{_t('topic_video_channel', channel=v.channel)} · "
                        f"{_t('topic_video_duration', duration=v.duration)}"
                    )
                    st.video(v.url)
                    st.caption(v.summary)
                    st.markdown(f"[{_t('topic_video_open_yt')}]({v.url})")
        st.caption(f"[{_t('topic_video_farall_link')}]({RECOMMENDED_CHANNEL_URL})")


def _render_ai_eiv_walkthrough(lang: str) -> None:
    """Renderiza el desarrollo matemático paso a paso de AI-EIV con datos de ejemplo (sin programación)."""
    is_en = lang == "en"
    tag = r"\mathrm{AI}" if is_en else r"\mathrm{IA}"
    exp_title = (
        "🧮 Step-by-Step Mathematical Walkthrough with Example Dataset (No Code)"
        if is_en
        else "🧮 Desarrollo Matemático Paso a Paso con Datos de Ejemplo (Sin Programación)"
    )

    with st.expander(exp_title, expanded=False):
        st.info(
            "Illustrative didactic example (synthetic 8-observation dataset) showing the complete mathematical "
            "derivation of AI-EIV without code. Reproducible experimental benchmarks with controlled noise, "
            "outliers, and Monte Carlo validation are executed interactively below."
            if is_en
            else "Ejemplo didáctico ilustrativo (conjunto sintético de 8 observaciones) que muestra el desarrollo "
            "matemático completo de AI-EIV sin programación. Las comparaciones experimentales reproducibles con ruido, "
            "outliers y validación Monte Carlo se ejecutan interactivamente más abajo."
        )

        # 1. Dataset experimental ilustrativo + tabla estandarizada
        st.markdown(
            "#### 1. Example Dataset & Robust Standardization (Median / MAD)"
            if is_en
            else "#### 1. Dataset de Ejemplo y Estandarización Robusta (Mediana / MAD)"
        )
        st.markdown(
            "Synthetic example relating study hours ($X$) and exam score ($Y$), searching for $Y = M_{\\mathrm{AI}} X + C_{\\mathrm{AI}}$:"
            if is_en
            else "Ejemplo sintético que relaciona horas de estudio ($X$) y puntaje de examen ($Y$), buscando $Y = M_{\\mathrm{IA}} X + C_{\\mathrm{IA}}$:"
        )

        df_ex = pd.DataFrame(
            {
                "Obs.": [1, 2, 3, 4, 5, 6, 7, 8],
                "X (hours)" if is_en else "X (horas)": [1, 2, 3, 4, 5, 6, 7, 8],
                "Y (score)" if is_en else "Y (puntaje)": [5.1, 6.9, 9.2, 10.8, 13.1, 14.9, 17.2, 18.8],
                "X'": [-1.1807, -0.8439, -0.5067, -0.1686, 0.1686, 0.5067, 0.8439, 1.1807],
                "Y'": [-1.1554, -0.8511, -0.4636, -0.1939, 0.1939, 0.4974, 0.8851, 1.1554],
            }
        )
        col_tbl, col_mad = st.columns([1.25, 1.15])
        with col_tbl:
            st.dataframe(df_ex, hide_index=True, width="stretch")
        with col_mad:
            st.markdown(
                (
                    "- $\\mathrm{Med}_X = (4 + 5)/2 = 4.5$, $\\mathrm{Med}_Y = (10.8 + 13.1)/2 = 11.95$\n"
                    "- Absolute deviations of $X$: $3.5, 2.5, 1.5, 0.5, 0.5, 1.5, 2.5, 3.5 \\Rightarrow \\mathrm{MAD}_X = (1.5+2.5)/2 = 2$\n"
                    "- Sorted abs. deviations of $Y$: $1.15, 1.15, 2.75, 2.95, 5.05, 5.25, 6.85, 6.85 \\Rightarrow \\mathrm{MAD}_Y = (2.95+5.05)/2 = 4$\n"
                    "- Normalized scale $S = 1.4826 \\times \\mathrm{MAD}$:\n"
                    "  $S_X = 1.4826 \\times 2 = 2.9652$, $\\;S_Y = 1.4826 \\times 4 = 5.9304$"
                )
                if is_en
                else (
                    "- $\\mathrm{Med}_X = (4 + 5)/2 = 4.5$, $\\mathrm{Med}_Y = (10.8 + 13.1)/2 = 11.95$\n"
                    "- Desviaciones absolutas de $X$: $3.5, 2.5, 1.5, 0.5, 0.5, 1.5, 2.5, 3.5 \\Rightarrow \\mathrm{MAD}_X = (1.5+2.5)/2 = 2$\n"
                    "- Desviaciones absolutas ordenadas de $Y$: $1.15, 1.15, 2.75, 2.95, 5.05, 5.25, 6.85, 6.85 \\Rightarrow \\mathrm{MAD}_Y = (2.95+5.05)/2 = 4$\n"
                    "- Escala normalizada $S = 1.4826 \\times \\mathrm{MAD}$:\n"
                    "  $S_X = 1.4826 \\times 2 = 2.9652$, $\\;S_Y = 1.4826 \\times 4 = 5.9304$"
                )
            )
            st.latex(r"X' = \frac{X - 4.5}{2.9652}, \qquad Y' = \frac{Y - 11.95}{5.9304}")

        # 2. Ecuación candidata, residuo ortogonal, pérdida de Cauchy y objetivo total
        st.markdown(
            "#### 2. Candidate Line, Orthogonal Residual, Cauchy Loss & Total Objective"
            if is_en
            else "#### 2. Ecuación Candidata, Residuo Ortogonal, Pérdida de Cauchy y Objetivo Total"
        )
        st.markdown(
            "In standardized space we evaluate candidate lines $Y' = M X' + C$ — e.g., $(M, C) \\in \\{(0.50, 0.20), (0.80, 0.10), (1.00, 0.00), (1.20, 0.10), (1.50, 0.20)\\}$:"
            if is_en
            else "En el espacio estandarizado se evalúan rectas candidatas $Y' = M X' + C$ — p. ej. $(M, C) \\in \\{(0.50, 0.20), (0.80, 0.10), (1.00, 0.00), (1.20, 0.10), (1.50, 0.20)\\}$:"
        )
        st.latex(
            rf"d_i(M, C) = \frac{{Y'_i - (M X'_i + C)}}{{\sqrt{{\hat{{\eta}}_{{{tag}}} + M^2}}}}, \qquad "
            r"\rho_c(d) = \frac{c^2}{2}\ln\!\left(1 + \frac{d^2}{c^2}\right), \qquad "
            r"r_i = Y'_i - M X'_i - C"
        )
        st.latex(
            r"L_O = \frac{1}{n}\sum_{i=1}^{n}\rho_c(d_i), \qquad "
            r"L_V = \frac{1}{n}\sum_{i=1}^{n}\rho_c(r_i), \qquad "
            r"J(M, C) = L_O + \gamma L_V"
        )
        st.markdown(
            (
                "- **Worked example (Observation 4):** with $X'_4 = -0.1686$, $Y'_4 = -0.1939$, $M = 1$, $C = 0$, $\\hat{\\eta}_{\\mathrm{AI}} = 0.05$, and $c \\equiv \\delta = 1.5$:\n"
                "  $d_4 = \\frac{-0.1939 - (-0.1686)}{\\sqrt{1.05}} \\approx -0.0247 \\;\\Longrightarrow\\; \\rho_{1.5}(-0.0247) \\approx 0.000305$.\n"
                "- **Objective evaluation for a candidate:** for $(M, C) = (0.99376, 0.00843)$ with $\\hat{\\eta}_{\\mathrm{AI}} = 0.05$, $c = 1.5$, $\\gamma = 0.2$: "
                "$L_O \\approx 0.00032804$, $L_V \\approx 0.00034035 \\;\\Longrightarrow\\; J = 0.00032804 + 0.2(0.00034035) = 0.00039611$."
            )
            if is_en
            else (
                "- **Ejemplo numérico (Observación 4):** con $X'_4 = -0.1686$, $Y'_4 = -0.1939$, $M = 1$, $C = 0$, $\\hat{\\eta}_{\\mathrm{IA}} = 0.05$ y $c \\equiv \\delta = 1.5$:\n"
                "  $d_4 = \\frac{-0.1939 - (-0.1686)}{\\sqrt{1.05}} \\approx -0.0247 \\;\\Longrightarrow\\; \\rho_{1.5}(-0.0247) \\approx 0.000305$.\n"
                "- **Evaluación del objetivo para un candidato:** para $(M, C) = (0.99376, 0.00843)$ con $\\hat{\\eta}_{\\mathrm{IA}} = 0.05$, $c = 1.5$, $\\gamma = 0.2$: "
                "$L_O \\approx 0.00032804$, $L_V \\approx 0.00034035 \\;\\Longrightarrow\\; J = 0.00032804 + 0.2(0.00034035) = 0.00039611$."
            )
        )

        # 3. Differential Evolution, Adam y Validación Cruzada Interna
        st.markdown(
            "#### 3. AI Optimization: Differential Evolution, Adam Refinement & Internal CV"
            if is_en
            else "#### 3. Optimización por IA: Evolución Diferencial, Refinamiento Adam y CV Interna"
        )
        c_de, c_adam = st.columns(2)
        with c_de:
            st.markdown(
                "**Differential Evolution (`DE/rand/1/bin`):** each individual is $P_i = (M_i, C_i)$ and mutation creates a new candidate:"
                if is_en
                else "**Evolución Diferencial (`DE/rand/1/bin`):** cada individuo es $P_i = (M_i, C_i)$ y la mutación genera un nuevo candidato:"
            )
            st.latex(r"V_i = P_{r_1} + F\,(P_{r_2} - P_{r_3})")
            st.markdown(
                "Example with $P_{r_1}=(0.8, 0.1)$, $P_{r_2}=(1.0, 0.0)$, $P_{r_3}=(0.5, 0.2)$, $F=0.5$:\n"
                "$V_i = (0.8, 0.1) + 0.5[(1.0, 0.0) - (0.5, 0.2)] = (1.05, 0.00) \\Rightarrow Y' = 1.05 X'$. "
                "Selection keeps $V_i$ only if it lowers $J(M, C)$."
                if is_en
                else "Ejemplo con $P_{r_1}=(0.8, 0.1)$, $P_{r_2}=(1.0, 0.0)$, $P_{r_3}=(0.5, 0.2)$, $F=0.5$:\n"
                "$V_i = (0.8, 0.1) + 0.5[(1.0, 0.0) - (0.5, 0.2)] = (1.05, 0.00) \\Rightarrow Y' = 1.05 X'$. "
                "La selección conserva $V_i$ solo si reduce $J(M, C)$."
            )
        with c_adam:
            st.markdown(
                "**Adam Refinement:** refines $\\theta = (M, C)$ using analytical gradients $g_t = \\nabla_\\theta J(\\theta_t)$:"
                if is_en
                else "**Refinamiento Adam:** afina $\\theta = (M, C)$ usando los gradientes analíticos $g_t = \\nabla_\\theta J(\\theta_t)$:"
            )
            st.latex(
                r"m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2"
            )
            st.latex(
                r"\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1-\beta_2^t}, \quad "
                r"\theta_{t+1} = \theta_t - \frac{\alpha\,\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}"
            )
            st.markdown(
                "**Internal CV:** compares combinations of $(\\hat{\\eta}_{\\mathrm{AI}}, c, \\gamma)$ across internal train/validation folds and selects the best validation score."
                if is_en
                else "**Validación cruzada interna:** compara combinaciones de $(\\hat{\\eta}_{\\mathrm{IA}}, c, \\gamma)$ en particiones internas de entrenamiento/validación y selecciona la de menor error."
            )

        # 4. Transformación a unidades originales
        st.markdown(
            "#### 4. Back-Transformation to Original Units"
            if is_en
            else "#### 4. Transformación a Unidades Originales"
        )
        st.markdown(
            "Assuming the illustrative standardized candidate $M_{\\mathrm{AI}} = 0.99376$ and $C_{\\mathrm{AI}} = 0.00843$:"
            if is_en
            else "Supóngase, como candidato ilustrativo estandarizado, $M_{\\mathrm{IA}} = 0.99376$ y $C_{\\mathrm{IA}} = 0.00843$:"
        )
        st.latex(
            rf"M_{{\text{{orig}}}} = M_{{{tag}}} \cdot \frac{{S_Y}}{{S_X}} = 0.99376 \times \frac{{5.9304}}{{2.9652}} \approx 1.98752"
        )
        st.latex(
            rf"C_{{\text{{orig}}}} = \mathrm{{Med}}_Y + S_Y\,C_{{{tag}}} - M_{{\text{{orig}}}}\,\mathrm{{Med}}_X"
            r" = 11.95 + 5.9304(0.00843) - 1.98752(4.5) \approx 3.05615"
        )
        st.success(
            "Illustrative equation in original units:  **Y = 1.98752·X + 3.05615**  (e.g., for X = 6 hours → Y ≈ 14.98127)"
            if is_en
            else "Ecuación ilustrativa en unidades originales:  **Y = 1.98752·X + 3.05615**  (p. ej., para X = 6 horas → Y ≈ 14.98127)"
        )

        # 5. Observaciones metodológicas y científicas
        st.markdown(
            "#### 5. Methodological & Scientific Notes"
            if is_en
            else "#### 5. Observaciones Metodológicas y Científicas"
        )
        st.markdown(
            (
                "- The 8-point dataset and values $\\hat{\\eta}_{\\mathrm{AI}} = 0.05$, $c = 1.5$, $\\gamma = 0.2$ are **didactic assumptions** used strictly to illustrate every arithmetic step.\n"
                "- **Notation equivalence:** the scale parameter $\\delta$ in the formulation equals $c$ in the Cauchy loss $\\rho_c(d)$.\n"
                "- **Independence of `AI-EIV`:** the linear structure $Y = MX + C$ is specified upfront, while the coefficients $(M, C)$ are learned solely by minimizing its own objective function (never using closed-form SLR, GOR1, or GOR2 formulas).\n"
                "- **Empirical proof of superiority:** reproducible comparisons with controlled $X$/$Y$ noise, outliers, 5-fold cross-validation, optimizer convergence curves, and Monte Carlo sign tests are provided directly in the interactive lab below."
            )
            if is_en
            else (
                "- El conjunto de 8 observaciones y los valores $\\hat{\\eta}_{\\mathrm{IA}} = 0.05$, $c = 1.5$, $\\gamma = 0.2$ son **supuestos didácticos** utilizados únicamente para ilustrar cada cálculo paso a paso.\n"
                "- **Equivalencia de notación:** el parámetro de escala $\\delta$ de la formulación corresponde exactamente a $c$ en la pérdida de Cauchy $\\rho_c(d)$.\n"
                "- **Independencia de `AI-EIV`:** la estructura lineal $Y = MX + C$ se especifica de antemano; los coeficientes $(M, C)$ son aprendidos minimizando su propia función objetivo sin usar fórmulas cerradas de SLR, GOR1 ni GOR2.\n"
                "- **Demostración empírica de superioridad:** las comparaciones reproducibles con ruido controlado en $X$ e $Y$, outliers, validación cruzada 5-fold, curvas de convergencia y pruebas Monte Carlo se ejecutan directamente en el laboratorio interactivo inferior."
            )
        )


def _render_ai_eiv_mode(lang: str) -> None:
    """Modo dedicado al 4.º método independiente basado en IA: AI-EIV (Y = M_IA·X + C_IA)."""
    is_en = lang == "en"
    tag = r"\mathrm{AI}" if is_en else r"\mathrm{IA}"
    with st.expander(_t("ai_math_exp"), expanded=True):
        st.markdown(_t("ai_math_intro"))
        st.markdown(_t("ai_math_steps"))
        st.latex(
            rf"d_i(M, C) = \frac{{Y_i - (M X_i + C)}}{{\sqrt{{\hat{{\eta}}_{{{tag}}} + M^2}}}}, \qquad "
            r"\rho_c(d) = \frac{c^2}{2}\ln\!\left(1 + \frac{d^2}{c^2}\right)"
        )
        st.latex(
            rf"(M_{{{tag}}}, C_{{{tag}}}) = \arg\min_{{M, C}}\; \frac{{1}}{{n}}\sum_{{i=1}}^{{n}}\rho_c\!\bigl(d_i(M, C)\bigr)"
            rf" + \gamma\,\frac{{1}}{{n}}\sum_{{i=1}}^{{n}}\rho_c\!\bigl(Y_i - MX_i - C\bigr) \;\Longrightarrow\; Y = M_{{{tag}}} X + C_{{{tag}}}"
        )
    _render_ai_eiv_walkthrough(lang)

    sc_keys = list(SCENARIO_SPECS.keys())
    sc_labels = {k: SCENARIO_SPECS[k]["name_en" if is_en else "name_es"] for k in sc_keys}
    sc_col, opt_col = st.columns([1.3, 1.2])
    sc_key = sc_col.selectbox(
        _t("ai_scenario_label"), sc_keys, index=2, format_func=sc_labels.__getitem__, key="ai_sc_key"
    )
    opt_labels = {"de_hybrid": _t("ai_opt_de"), "neural_adam": _t("ai_opt_adam")}
    opt_key = opt_col.selectbox(
        _t("ai_optimizer_label"), ["de_hybrid", "neural_adam"], format_func=opt_labels.__getitem__, key="ai_opt_key"
    )
    spec = SCENARIO_SPECS[sc_key]
    st.caption(spec["description_en" if is_en else "description_es"])

    p1, p2, p3, p4 = st.columns(4)
    n_obs = p1.slider(_t("reg_n"), 40, 300, int(spec["n"]), 10, key=f"ai_n_{sc_key}")
    out_pct = p2.slider(
        _t("ai_outlier_slider"), 0.0, 20.0, float(spec["outlier_frac"] * 100.0), 1.0, key=f"ai_out_{sc_key}"
    )
    eta_assumed = float(
        p3.number_input(_t("reg_eta_input"), 0.05, 50.0, float(spec["assumed_eta"]), 0.25, key=f"ai_eta_{sc_key}")
    )
    ai_seed = int(p4.number_input(_t("reg_seed"), 0, 10_000, 42, 1, key="ai_seed"))

    sample = generate_benchmark_sample(
        sc_key, seed=ai_seed, n_override=n_obs, outlier_frac_override=out_pct / 100.0
    )
    x_obs, y_obs = sample["x"], sample["y"]
    x_true = sample["x_true"]
    m_true, c_true = sample["true_slope"], sample["true_intercept"]

    tbl, lin_fits, ai_fit = compare_with_ai_eiv(
        x_obs,
        y_obs,
        eta=eta_assumed,
        cv_folds=5,
        seed=ai_seed,
        true_slope=m_true,
        true_intercept=c_true,
        x_true=x_true,
        ai_params={"optimizer": opt_key, "auto_tune": True},
    )

    k1, k2, k3, k4 = st.columns(4)
    for col, name in zip((k1, k2, k3, k4), ("SLR", "GOR2", "GOR1", "AI-EIV")):
        col.metric(
            _t("reg_slope_metric", name=name),
            f"{tbl.loc[name, 'slope']:.4f}",
            _t("reg_bias_delta", val=tbl.loc[name, "slope_bias"]),
            delta_color="off",
        )

    best_true = str(tbl["RMSE_true_line"].idxmin())
    with st.container(border=True):
        st.markdown(_t("ai_eq_box_title"))
        eq_lines = [
            f"- **Verdadera (objetivo):** `Y = {m_true:.4f}·X {c_true:+.4f}` (`η real = {sample['true_eta']:.2f}`, `η asumido por GOR1/GOR2 = {eta_assumed:.2f}`)"
            if not is_en
            else f"- **Ground truth:** `Y = {m_true:.4f}·X {c_true:+.4f}` (`true η = {sample['true_eta']:.2f}`, `assumed η = {eta_assumed:.2f}`)"
        ]
        for name in ("SLR", "GOR2", "GOR1", "AI-EIV"):
            marker = " 🏆" if name == best_true else ""
            eq_lines.append(
                f"- **{name}{marker}:** `Y = {tbl.loc[name, 'slope']:.4f}·X {tbl.loc[name, 'intercept']:+.4f}` "
                f"· `RMSE_true_line = {tbl.loc[name, 'RMSE_true_line']:.4f}` · `|ΔM| = {abs(tbl.loc[name, 'slope_bias']):.4f}` · `CV_RMSE = {tbl.loc[name, 'CV_RMSE']:.4f}`"
            )
        st.markdown("\n".join(eq_lines))
        st.caption(
            f"Hiperparámetros aprendidos internamente por AI-EIV (sin usar GOR1/GOR2/SLR): "
            f"`η_IA = {ai_fit.learned_eta:.3f}`, `c_Cauchy = {ai_fit.learned_delta:.3f}`, `γ = {ai_fit.learned_gamma:.2f}`."
            if not is_en
            else f"Internally learned AI-EIV hyperparameters (independent of GOR1/GOR2/SLR): "
            f"`η_AI = {ai_fit.learned_eta:.3f}`, `c_Cauchy = {ai_fit.learned_delta:.3f}`, `γ = {ai_fit.learned_gamma:.2f}`."
        )

    fig_ai = plot_regression_with_ai_eiv(
        x_obs,
        y_obs,
        lin_fits,
        ai_fit,
        true_slope=m_true,
        true_intercept=c_true,
        outlier_mask=sample["outlier_mask"],
        x_label=_t("reg_xlabel_default"),
        y_label=_t("reg_ylabel_default"),
        lang=lang,
    )
    st.pyplot(fig_ai)
    png_ai = _fig_to_png_bytes(fig_ai)
    plt.close(fig_ai)

    st.markdown(_t("reg_table_header", eta=eta_assumed))
    st.dataframe(tbl.drop(columns=["eta"]).T.style.format("{:.4f}"), width="stretch")

    d1, d2, d3 = st.columns(3)
    d1.download_button(
        _t("reg_dl_csv"), tbl.to_csv(float_format="%.4f").encode("utf-8"),
        file_name=f"ai_eiv_vs_gor_{sc_key}.csv", mime="text/csv", key="ai_dl_csv",
    )
    d2.download_button(
        _t("reg_dl_tex"),
        tbl.to_latex(float_format=lambda v: f"{v:.4f}", caption=f"SLR, GOR2, GOR1 vs AI-EIV ({sc_key})").encode("utf-8"),
        file_name=f"ai_eiv_vs_gor_{sc_key}.tex", mime="text/x-tex", key="ai_dl_tex",
    )
    d3.download_button(
        _t("reg_dl_png"), png_ai, file_name=f"ai_eiv_vs_gor_{sc_key}.png", mime="image/png", key="ai_dl_png"
    )

    # Análisis comparativo dinámico de los 4 modelos Y = MX + C
    analysis = generate_comparative_analysis(
        tbl, eta=eta_assumed, x_label="X", y_label="Y", has_truth=True, lang=lang
    )
    st.markdown(_t("reg_analysis_header"))
    st.info(analysis["synthesis"])
    st.dataframe(analysis["summary_df"], width="stretch", hide_index=True)

    # Benchmark Monte Carlo multi-escenario para prueba estadística de superioridad
    st.markdown("---")
    st.markdown(_t("ai_mc_header"))
    mc1, mc2 = st.columns([1.2, 1.5])
    n_reps = mc1.slider(_t("ai_mc_reps"), 10, 50, 20, 5, key="ai_mc_reps")
    run_mc = mc2.button(_t("ai_mc_btn"), type="primary", key="ai_mc_run_btn")

    if run_mc or "ai_mc_cache" in st.session_state:
        if run_mc:
            with st.spinner(_t("ai_mc_spin")):
                s_df, w_df = run_monte_carlo_benchmark(
                    n_replicates=n_reps, optimizer=opt_key, seed=ai_seed
                )
            st.session_state["ai_mc_cache"] = (s_df, w_df)
        s_df, w_df = st.session_state["ai_mc_cache"]

        global_avg = (
            s_df.groupby("method")[["RMSE_true_line_mean", "abs_slope_err_mean", "MAE_mean"]]
            .mean()
            .loc[["SLR", "GOR2", "GOR1", "AI-EIV"]]
        )
        g1, g2, g3, g4 = st.columns(4)
        for col, m_n in zip((g1, g2, g3, g4), ("SLR", "GOR2", "GOR1", "AI-EIV")):
            col.metric(
                f"RMSE_true global ({m_n})",
                f"{global_avg.loc[m_n, 'RMSE_true_line_mean']:.3f}",
                f"|ΔM|={global_avg.loc[m_n, 'abs_slope_err_mean']:.4f}",
                delta_color="off",
            )

        fig_mc = plot_monte_carlo_benchmark(s_df, w_df, scenario_labels=sc_labels, lang=lang)
        st.pyplot(fig_mc)
        png_mc = _fig_to_png_bytes(fig_mc)
        plt.close(fig_mc)

        st.markdown(_t("ai_mc_wins_title"))
        win_disp = w_df.copy()
        win_disp.index = [sc_labels.get(idx, idx) for idx in win_disp.index]
        st.dataframe(
            win_disp.style.format(
                {
                    "n_replicates": "{:.0f}",
                    "win_vs_SLR_pct": "{:.1f}%",
                    "p_vs_SLR": "{:.2e}",
                    "win_vs_GOR2_pct": "{:.1f}%",
                    "p_vs_GOR2": "{:.2e}",
                    "win_vs_GOR1_pct": "{:.1f}%",
                    "p_vs_GOR1": "{:.2e}",
                    "win_all_three_pct": "{:.1f}%",
                }
            ),
            width="stretch",
        )
        b1, b2 = st.columns(2)
        b1.download_button(
            "⬇️ Benchmark CSV", s_df.to_csv(index=False, float_format="%.4f").encode("utf-8"),
            file_name="monte_carlo_ai_eiv_benchmark.csv", mime="text/csv", key="ai_mc_dl_csv",
        )
        b2.download_button(
            "⬇️ Benchmark PNG (300 DPI)", png_mc,
            file_name="monte_carlo_ai_eiv_benchmark.png", mime="image/png", key="ai_mc_dl_png",
        )


def render_multivariate_cancer_lab() -> None:
    """Módulo B: Ecuación múltiple de predicción de cáncer sobre todas las variables del dataset UCI."""
    lang = _lang()
    is_en = lang == "en"
    st.subheader(_t("multi_title"))
    st.caption(_t("multi_caption"))

    if not DEFAULT_UCI_CSV.exists():
        st.error(_t("reg_uci_missing_err", path=DEFAULT_UCI_CSV))
        return

    c1, c2, c3, c4 = st.columns([1.2, 1.1, 1.1, 1.0])
    target_col = c1.selectbox(_t("multi_target"), list(CANCER_TARGETS), index=0, key="multi_target")
    l2_reg = c2.slider(_t("multi_l2"), 0.5, 100.0, 40.0, 0.5, key="multi_l2")
    threshold = c3.slider(_t("multi_thresh"), 0.05, 0.85, 0.50, 0.05, key="multi_thresh")
    seed = int(c4.number_input(_t("reg_seed"), 0, 10_000, 42, 1, key="multi_seed"))

    o1, o2, o3 = st.columns([1.4, 1.4, 1.0])
    drop_miss = o1.checkbox(_t("multi_drop_miss"), value=True, key="multi_drop_miss")
    balanced = o2.checkbox(_t("multi_balanced"), value=True, key="multi_balanced")
    cv_folds = o3.slider(_t("reg_p_cv"), 3, 10, 5, 1, key="multi_cv")

    df_uci = _cached_uci_dataset(3)
    all_predictors = available_cancer_predictors(df_uci, drop_high_missing=drop_miss)

    feat_mode_labels = {
        "all": _t("multi_mode_all"),
        "one": _t("multi_mode_one"),
        "two": _t("multi_mode_two"),
        "custom": _t("multi_mode_custom"),
    }
    feat_mode = st.radio(
        _t("multi_feat_mode_label"),
        ["all", "one", "two", "custom"],
        format_func=feat_mode_labels.__getitem__,
        horizontal=True,
        key="multi_feat_mode",
    )

    selected_features: Any = None
    if feat_mode == "one":
        idx_default = all_predictors.index("Hormonal Contraceptives (years)") if "Hormonal Contraceptives (years)" in all_predictors else 0
        x1 = st.selectbox(_t("multi_pick_x1"), all_predictors, index=idx_default, key="multi_x1_only")
        selected_features = [x1]
    elif feat_mode == "two":
        p_c1, p_c2 = st.columns(2)
        idx1 = all_predictors.index("Num of pregnancies") if "Num of pregnancies" in all_predictors else 0
        idx2 = all_predictors.index("Hormonal Contraceptives (years)") if "Hormonal Contraceptives (years)" in all_predictors else min(1, len(all_predictors) - 1)
        x1 = p_c1.selectbox(_t("multi_pick_x1"), all_predictors, index=idx1, key="multi_x1_pair")
        x2 = p_c2.selectbox(_t("multi_pick_x2"), all_predictors, index=idx2, key="multi_x2_pair")
        if x1 == x2:
            st.warning(_t("multi_diff_vars"))
            return
        selected_features = [x1, x2]
    elif feat_mode == "custom":
        default_custom = [c for c in ("Age", "Num of pregnancies", "Hormonal Contraceptives (years)") if c in all_predictors]
        chosen = st.multiselect(_t("multi_pick_multi"), all_predictors, default=default_custom, key="multi_custom_feats")
        if not chosen:
            st.warning(_t("multi_need_one"))
            return
        selected_features = chosen

    report = fit_multivariate_cancer_models(
        df_uci,
        target_col=target_col,
        selected_features=selected_features,
        drop_high_missing=drop_miss,
        l2_reg=l2_reg,
        class_balanced=balanced,
        cv_folds=cv_folds,
        threshold=threshold,
        seed=seed,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Pacientes (n)" if not is_en else "Patients (n)", f"{report.n_total}")
    k2.metric("Variables predictoras (p)" if not is_en else "Predictors (p)", f"{report.n_features}")
    k3.metric("Prevalencia positivos" if not is_en else "Positive rate", f"{report.positive_rate * 100:.2f}%")
    k4.metric(
        "CV ROC-AUC (Ecuación Múltiple)" if not is_en else "CV ROC-AUC (Multiple Eq.)",
        f"{report.metrics_table.loc['Ecuación Múltiple (L2)', 'CV_ROC_AUC']:.4f}",
    )

    st.markdown(_t("multi_eq_header"))
    if report.n_features == 1:
        st.latex(r"P(Y = 1 \mid X_1) = \frac{1}{1 + \exp\!\bigl(-(\beta_0 + \beta_1 X_1)\bigr)}")
    elif report.n_features == 2:
        st.latex(r"P(Y = 1 \mid X_1, X_2) = \frac{1}{1 + \exp\!\bigl(-(\beta_0 + \beta_1 X_1 + \beta_2 X_2)\bigr)}")
    else:
        st.latex(
            r"P(Y = 1 \mid \mathbf{X}) = \frac{1}{1 + \exp\!\bigl(-(\beta_0 + \beta_1 X_1 + \beta_2 X_2 + \dots + \beta_p X_p)\bigr)}"
        )

    if report.n_features > 4:
        eq_c1, eq_c2 = st.columns([1.4, 1.0])
        top_k = eq_c1.slider(_t("multi_eq_topk"), 4, min(15, report.n_features), min(8, report.n_features), 1, key="multi_topk")
        use_std = eq_c2.checkbox(_t("multi_eq_std_chk"), value=False, key="multi_std_chk")
        st.success(f"`{report.equation.format_equation(top_k=top_k, standardized=use_std)}`")
        with st.expander(_t("multi_eq_full_exp"), expanded=False):
            st.code(report.equation.format_equation(top_k=None, standardized=use_std), language="text")
    else:
        use_std = st.checkbox(_t("multi_eq_std_chk"), value=False, key="multi_std_chk")
        st.success(f"`{report.equation.format_equation(top_k=None, standardized=use_std)}`")

    st.markdown(_t("multi_comp_header"))
    st.dataframe(report.metrics_table.style.format("{:.4f}"), width="stretch")

    fig_roc = plot_multivariate_cancer_roc_pr(report, lang=lang)
    st.pyplot(fig_roc)
    png_roc = _fig_to_png_bytes(fig_roc)
    plt.close(fig_roc)

    st.markdown(_t("multi_coef_header"))
    cf1, cf2 = st.columns([1.25, 1.0])
    with cf1:
        fig_coef = plot_multivariate_coefficients(report.coefficients_df, top_n=12, lang=lang)
        st.pyplot(fig_coef)
        png_coef = _fig_to_png_bytes(fig_coef)
        plt.close(fig_coef)
    with cf2:
        st.dataframe(
            report.coefficients_df.style.format(
                {
                    "coef_orig": "{:+.4f}",
                    "coef_std": "{:+.4f}",
                    "odds_ratio_unit": "{:.3f}",
                    "odds_ratio_1sd": "{:.3f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )

    dm1, dm2, dm3 = st.columns(3)
    dm1.download_button(
        "⬇️ Coeficientes CSV",
        report.coefficients_df.to_csv(index=False, float_format="%.4f").encode("utf-8"),
        file_name=f"multiple_equation_{target_col}.csv",
        mime="text/csv",
        key="multi_dl_csv",
    )
    dm2.download_button(
        "⬇️ Tabla Comparativa LaTeX",
        report.metrics_table.to_latex(float_format=lambda v: f"{v:.4f}", caption=f"Predicción multivariable de {target_col}").encode("utf-8"),
        file_name=f"multivariate_comparison_{target_col}.tex",
        mime="text/x-tex",
        key="multi_dl_tex",
    )
    dm3.download_button(
        "⬇️ ROC / PR PNG (300 DPI)",
        png_roc,
        file_name=f"multivariate_roc_pr_{target_col}.png",
        mime="image/png",
        key="multi_dl_png",
    )

    # Comparación directa con SLR, GOR2, GOR1 y AI-EIV + demostración de cuál es mejor y por qué
    st.markdown("---")
    st.markdown(_t("multi_vs_gor_header"))
    vc1, vc2 = st.columns([1.4, 1.0])
    biv_candidates = list(report.coefficients_df["feature"])
    biv_x = vc1.selectbox(
        _t("multi_vs_gor_xcol"),
        biv_candidates,
        index=0,
        key=f"multi_vs_gor_x_{feat_mode}_{report.n_features}",
    )
    biv_eta = float(
        vc2.number_input(_t("multi_vs_gor_eta"), 0.05, 50.0, 1.0, 0.25, key="multi_vs_gor_eta")
    )
    cmp_gor = compare_cancer_with_gor_slr(
        df_uci,
        report=report,
        bivariate_x_col=biv_x,
        eta=biv_eta,
        cv_folds=cv_folds,
        seed=seed,
        lang=lang,
    )
    st.success(cmp_gor.verdict_title)
    st.dataframe(
        cmp_gor.comparison_table.style.format(
            {
                "CV_ROC_AUC": "{:.4f}",
                "CV_PR_AUC": "{:.4f}",
                "ROC_AUC": "{:.4f}",
                "PR_AUC": "{:.4f}",
                "Brier": "{:.4f}",
                "RMSE_raw": "{:.4f}",
                "Out_of_01_pct": "{:.1f}%",
            }
        ),
        width="stretch",
    )
    fig_vs = plot_cancer_vs_gor_slr(cmp_gor, lang=lang)
    st.pyplot(fig_vs)
    png_vs = _fig_to_png_bytes(fig_vs)
    plt.close(fig_vs)

    st.markdown(_t("multi_trends_header"))
    fig_tr = plot_cancer_model_trends(cmp_gor, lang=lang)
    st.pyplot(fig_tr)
    png_tr = _fig_to_png_bytes(fig_tr)
    plt.close(fig_tr)

    with st.container(border=True):
        st.markdown(cmp_gor.justification_markdown)

    vd1, vd2, vd3, vd4 = st.columns(4)
    vd1.download_button(
        _t("multi_vs_gor_dl_csv"),
        cmp_gor.comparison_table.to_csv(float_format="%.4f").encode("utf-8"),
        file_name=f"cancer_vs_gor_slr_{target_col}_{report.n_features}vars.csv",
        mime="text/csv",
        key="multi_vs_gor_dl_csv",
    )
    vd2.download_button(
        _t("multi_vs_gor_dl_md"),
        cmp_gor.markdown_report.encode("utf-8"),
        file_name=f"demostracion_mejor_modelo_{target_col}_{report.n_features}vars.md",
        mime="text/markdown",
        key="multi_vs_gor_dl_md",
    )
    vd3.download_button(
        _t("multi_vs_gor_dl_png"),
        png_vs,
        file_name=f"cancer_vs_gor_slr_{target_col}_{report.n_features}vars.png",
        mime="image/png",
        key="multi_vs_gor_dl_png",
    )
    vd4.download_button(
        _t("multi_trends_dl_png"),
        png_tr,
        file_name=f"tendencias_modelos_{target_col}_{report.n_features}vars.png",
        mime="image/png",
        key="multi_trends_dl_png",
    )

    # Calculadora clínica multivariable
    st.markdown(_t("multi_calc_header"))
    with st.container(border=True):
        top_feats = list(report.coefficients_df["feature"].head(6))
        patient_vals = dict(report.medians_map)
        n_cols_calc = max(1, min(3, len(top_feats)))
        in_cols = st.columns(n_cols_calc)
        for idx, feat in enumerate(top_feats):
            default_v = float(report.medians_map.get(feat, 0.0))
            col_vals = pd.to_numeric(df_uci[feat], errors="coerce").dropna()
            min_v = float(col_vals.min()) if len(col_vals) else 0.0
            max_v = float(col_vals.max()) if len(col_vals) else 100.0
            is_bin = len(col_vals.unique()) <= 2 and min_v >= 0.0 and max_v <= 1.0
            with in_cols[idx % n_cols_calc]:
                if is_bin:
                    patient_vals[feat] = float(
                        st.selectbox(feat, [0, 1], index=int(round(default_v)), key=f"mcalc_{target_col}_{feat}")
                    )
                else:
                    patient_vals[feat] = float(
                        st.number_input(
                            feat,
                            min_value=min_v,
                            max_value=max_v,
                            value=default_v,
                            step=1.0,
                            key=f"mcalc_{target_col}_{feat}",
                        )
                    )
        pred_res = report.equation.predict_single(patient_vals)
        r1, r2, r3 = st.columns(3)
        r1.metric(_t("multi_calc_prob"), f"{pred_res['probability'] * 100:.2f}%")
        r2.metric(_t("multi_calc_logit"), f"{pred_res['logit']:+.4f}")
        is_pos = pred_res["probability"] >= threshold
        r3.metric(_t("multi_calc_class"), _t("multi_calc_pos") if is_pos else _t("multi_calc_neg"))
        st.dataframe(
            pred_res["contributions"].head(8).style.format(
                {"value": "{:.2f}", "coef_orig": "{:+.4f}", "contribution_logit": "{:+.4f}"}
            ),
            hide_index=True,
            width="stretch",
        )

    # Demostración matemática y sustitución numérica paso a paso en vivo
    with st.expander(_t("multi_math_proof_exp"), expanded=False):
        st.markdown(_t("multi_math_step1"))
        st.latex(
            r"\text{Odds} = \frac{P}{1 - P}, \qquad "
            r"z = \ln\!\left(\frac{P}{1 - P}\right) = \beta_0 + \sum_{j=1}^{p} \beta_j X_j"
        )
        st.latex(
            r"\frac{P}{1 - P} = e^z \;\Longrightarrow\; P(1 + e^z) = e^z \;\Longrightarrow\; "
            r"P(Y = 1 \mid \mathbf{X}) = \frac{e^z}{1 + e^z} = \frac{1}{1 + e^{-z}}"
        )

        st.markdown(_t("multi_math_step2", lam=l2_reg))
        st.latex(
            r"z = \tilde{\beta}_0 + \sum_{j=1}^{p} \tilde{\beta}_j \left(\frac{X_j - \mu_j}{s_j}\right)"
            r" = \underbrace{\left(\tilde{\beta}_0 - \sum_{j=1}^{p}\frac{\tilde{\beta}_j \mu_j}{s_j}\right)}_{\beta_0}"
            r" + \sum_{j=1}^{p} \underbrace{\left(\frac{\tilde{\beta}_j}{s_j}\right)}_{\beta_j} X_j"
        )
        eq_obj = report.equation
        top_row = report.coefficients_df.iloc[0]
        top_feat = str(top_row["feature"])
        top_j = eq_obj.feature_names.index(top_feat)
        st.caption(
            f"Verificación numérica en `{top_feat}`: "
            f"`β_std / s = {eq_obj.coefs_std[top_j]:+.4f} / {eq_obj.stds[top_j]:.4f} = {eq_obj.coefs_orig[top_j]:+.4f}` "
            f"(media μ = `{eq_obj.means[top_j]:.4f}`, intercepto original β₀ = `{eq_obj.intercept_orig:+.4f}`)."
            if not is_en
            else f"Numerical check on `{top_feat}`: "
            f"`β_std / s = {eq_obj.coefs_std[top_j]:+.4f} / {eq_obj.stds[top_j]:.4f} = {eq_obj.coefs_orig[top_j]:+.4f}` "
            f"(mean μ = `{eq_obj.means[top_j]:.4f}`, original intercept β₀ = `{eq_obj.intercept_orig:+.4f}`)."
        )

        st.markdown(_t("multi_math_step3", n_vars=report.n_features))
        contrib_all = pred_res["contributions"]
        shown_c = contrib_all.head(5)
        terms_latex = [f"{eq_obj.intercept_orig:.4f}"]
        for _, cr in shown_c.iterrows():
            coef_v = float(cr["coef_orig"])
            x_v = float(cr["value"])
            sign = "+" if coef_v >= 0 else "-"
            terms_latex.append(f"{sign} {abs(coef_v):.4f}({x_v:.2f})")
        if len(contrib_all) > 5:
            rest_sum = float(contrib_all.iloc[5:]["contribution_logit"].sum())
            sign_r = "+" if rest_sum >= 0 else "-"
            terms_latex.append(f"{sign_r} {abs(rest_sum):.4f}_{{\\text{{resto ({len(contrib_all) - 5} vars)}}}}")

        z_val = float(pred_res["logit"])
        exp_neg_z = float(np.exp(-max(-35.0, min(35.0, z_val))))
        prob_val = float(pred_res["probability"])
        st.latex(r"z = " + " ".join(terms_latex) + f" = {z_val:+.4f}")
        st.latex(
            rf"P({target_col}=1 \mid \mathbf{{X}}) = \frac{{1}}{{1 + e^{{-({z_val:+.4f})}}}} "
            rf"= \frac{{1}}{{1 + {exp_neg_z:.4f}}} = {prob_val:.4f} \;\; ({prob_val * 100:.2f}\%)"
        )

        st.markdown(
            _t(
                "multi_math_step4",
                top_feat=top_feat,
                top_b=float(top_row["coef_orig"]),
                top_or=float(top_row["odds_ratio_unit"]),
                slr_auc=float(cmp_gor.comparison_table.loc["SLR", "CV_ROC_AUC"]),
                best_auc=float(cmp_gor.comparison_table.loc[cmp_gor.best_model, "CV_ROC_AUC"]),
                best_m=cmp_gor.best_model,
            )
        )
        st.latex(
            r"\frac{\text{Odds}(X_j + 1)}{\text{Odds}(X_j)} = e^{\beta_j}, \qquad "
            r"M_1 X_i + C_1 > M_1 X_k + C_1 \iff X_i > X_k \iff M_2 X_i + C_2 > M_2 X_k + C_2 \;\;(M_1, M_2 > 0)"
        )


def render_simulator_by_id(simulator_id: str) -> None:
    if simulator_id == "search_graph":
        render_search_simulator()
    elif simulator_id == "metaheuristics":
        render_metaheuristics_simulator()
    elif simulator_id == "bayes_clinical":
        render_bayes_simulator()
    elif simulator_id == "fuzzy_mamdani":
        render_fuzzy_simulator()
    elif simulator_id == "orthogonal_regression":
        render_regression_lab()


# ---------------------------------------------------------------------------
# Motor reutilizable de Tests de Evaluación
# ---------------------------------------------------------------------------

def _get_shuffled_questions(scope_id: str, questions: List[Question], shuffle: bool) -> List[Tuple[Question, List[Tuple[int, str]]]]:
    """Devuelve preguntas y opciones (con índice original) en orden determinista según semilla de sesión."""
    seed = st.session_state["quiz_seeds"].get(scope_id, 0)
    rng = random.Random(seed)
    q_list = list(questions)
    if shuffle and seed > 0:
        rng.shuffle(q_list)

    packed: List[Tuple[Question, List[Tuple[int, str]]]] = []
    for q in q_list:
        opts = list(enumerate(q.options))
        if shuffle and seed > 0 and len(opts) > 2:
            rng.shuffle(opts)
        packed.append((q, opts))
    return packed


def render_quiz_engine(scope_id: str, title: str, questions: List[Question], progress: Dict[str, Any]) -> None:
    """Renderiza un cuestionario interactivo completo con corrección, nota y retroalimentación."""
    st.subheader(title)

    prev = progress["quiz_results"].get(scope_id)
    top_c1, top_c2, top_c3 = st.columns([2, 1.2, 1.2])
    with top_c1:
        if prev:
            st.info(
                _t("quiz_best", pct=prev["best_pct"], grade=prev["best_grade"], attempts=prev["attempts"])
            )
        else:
            st.caption(_t("quiz_not_taken"))
    with top_c2:
        shuffle_mode = st.checkbox(_t("quiz_shuffle"), value=False, key=f"shuf_{scope_id}")
    with top_c3:
        if st.button(_t("quiz_retry"), key=f"retry_{scope_id}", use_container_width=True):
            st.session_state["quiz_seeds"][scope_id] = st.session_state["quiz_seeds"].get(scope_id, 0) + 1
            st.session_state.pop(f"submitted_{scope_id}", None)
            st.rerun()

    packed = _get_shuffled_questions(scope_id, questions, shuffle_mode)
    seed_tag = st.session_state["quiz_seeds"].get(scope_id, 0)

    with st.form(key=f"quiz_form_{scope_id}_{seed_tag}"):
        answers: Dict[str, int | None] = {}
        for idx, (q, opts) in enumerate(packed, start=1):
            st.markdown(_t("quiz_question_header", idx=idx, total=len(packed), qtype=q.question_type, sub=q.subtopic_id))
            st.markdown(q.prompt)
            option_labels = [text for _, text in opts]
            selected_label = st.radio(
                label=_t("quiz_select_opt", idx=idx),
                options=option_labels,
                index=None,
                label_visibility="collapsed",
                key=f"rad_{scope_id}_{seed_tag}_{q.id}",
            )
            if selected_label is None:
                answers[q.id] = None
            else:
                orig_idx = next(orig for orig, text in opts if text == selected_label)
                answers[q.id] = orig_idx
            st.divider()

        submitted = st.form_submit_button(_t("quiz_submit"), type="primary", use_container_width=True)

    if submitted:
        unanswered = [i + 1 for i, (q, _) in enumerate(packed) if answers.get(q.id) is None]
        if unanswered:
            st.warning(_t("quiz_unanswered", missing=unanswered))
        else:
            correct = sum(1 for q, _ in packed if answers[q.id] == q.correct_index)
            total = len(packed)
            record_quiz_attempt(scope_id, correct, total)
            st.session_state[f"submitted_{scope_id}"] = {
                "answers": answers,
                "correct": correct,
                "total": total,
                "packed_ids": [q.id for q, _ in packed],
            }
            st.rerun()

    saved_sub = st.session_state.get(f"submitted_{scope_id}")
    if saved_sub:
        correct = saved_sub["correct"]
        total = saved_sub["total"]
        pct = (correct / total) * 100.0 if total > 0 else 0.0
        grade = round(4.0 + 3.0 * ((pct - 60.0) / 40.0), 2) if pct >= 60.0 else round(1.0 + 3.0 * (pct / 60.0), 2)

        r1, r2, r3 = st.columns(3)
        r1.metric(_t("quiz_correct_metric"), f"{correct} / {total}")
        r2.metric(_t("quiz_pct_metric"), f"{pct:.1f}%")
        r3.metric(_t("quiz_grade_metric"), f"{grade:.2f}", _t("quiz_pass") if grade >= 4.0 else _t("quiz_fail"))

        if pct >= 80.0:
            st.success(_t("quiz_msg_high"))
        elif pct >= 60.0:
            st.info(_t("quiz_msg_mid"))
        else:
            st.error(_t("quiz_msg_low"))

        q_map = {q.id: q for q in questions}
        unit_breakdown: Dict[str, List[int]] = {}
        st.markdown(_t("quiz_review_header"))
        for idx, qid in enumerate(saved_sub["packed_ids"], start=1):
            q = q_map[qid]
            chosen = saved_sub["answers"][qid]
            is_ok = chosen == q.correct_index
            unit_key = f"U{q.subtopic_id.split('.')[0]}"
            unit_breakdown.setdefault(unit_key, [0, 0])
            unit_breakdown[unit_key][1] += 1
            if is_ok:
                unit_breakdown[unit_key][0] += 1

            icon = "✅" if is_ok else "❌"
            status_word = _t("quiz_correct_word") if is_ok else _t("quiz_incorrect_word")
            with st.expander(_t("quiz_expander", icon=icon, idx=idx, sub=q.subtopic_id, status=status_word), expanded=(not is_ok)):
                st.markdown(_t("statement", text=q.prompt))
                st.markdown(_t("quiz_your_answer", ans=q.options[chosen]))
                st.markdown(_t("quiz_right_answer", ans=q.options[q.correct_index]))
                st.markdown(_t("quiz_explanation", exp=q.explanation))

        if len(unit_breakdown) > 1:
            st.markdown(_t("quiz_unit_breakdown"))
            rows = []
            for uid, (ok_cnt, tot_cnt) in sorted(unit_breakdown.items()):
                u_obj = get_unit_by_id(uid)
                rows.append(
                    {
                        _t("col_unit"): f"{u_obj.number}. {_unit_title(u_obj)}" if u_obj else uid,
                        _t("col_correct"): f"{ok_cnt}/{tot_cnt}",
                        _t("col_score_pct"): round((ok_cnt / tot_cnt) * 100.0, 1),
                    }
                )
            st.dataframe(rows, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Vistas Principales
# ---------------------------------------------------------------------------

def render_home_dashboard(progress: Dict[str, Any]) -> None:
    stats = get_module_stats()
    completed_subs = set(progress["completed_subtopics"])
    completed_exs = set(progress["completed_exercises"])
    quiz_results = progress["quiz_results"]

    st.markdown(
        f"""
        <div class="hero-card">
            <span class="badge">{_t("hero_badge_1")}</span>
            <span class="badge">{_t("hero_badge_2")}</span>
            <h1>{_t("hero_title")}</h1>
            <p>{_t("hero_desc")}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Métricas globales
    sub_grades = [v["best_grade"] for k, v in quiz_results.items() if "." in k]
    avg_grade = round(sum(sub_grades) / len(sub_grades), 2) if sub_grades else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(_t("kpi_subtopics"), f"{len(completed_subs)} / {stats['subtopics']}")
    c2.metric(_t("kpi_exercises"), f"{len(completed_exs)} / {stats['proposed_exercises']}")
    c3.metric(_t("kpi_quizzes"), f"{len(sub_grades)} / {stats['subtopics']}")
    c4.metric(_t("kpi_avg_grade"), f"{avg_grade:.2f}" if avg_grade > 0 else "—", _t("grade_scale"))

    st.progress(len(completed_subs) / max(1, stats["subtopics"]), text=_t("global_progress"))

    st.markdown(_t("curriculum_map"))
    for unit in UNITS:
        done_in_unit = sum(1 for s in unit.subtopics if s.id in completed_subs)
        unit_pct = done_in_unit / max(1, len(unit.subtopics))
        with st.container(border=True):
            h_left, h_right = st.columns([3.5, 1.5])
            with h_left:
                st.markdown(f"### {unit.number}. {_unit_title(unit)}")
                st.caption(unit.description)
            with h_right:
                st.metric(_t("unit_progress"), _t("topics_unit", done=done_in_unit, total=len(unit.subtopics)))
                st.progress(unit_pct)

            cols = st.columns(min(3, len(unit.subtopics)))
            for idx, sub in enumerate(unit.subtopics):
                with cols[idx % len(cols)]:
                    is_done = sub.id in completed_subs
                    q_info = quiz_results.get(sub.id)
                    status_icon = "✅" if is_done else "📘"
                    score_txt = f" · Test: {q_info['best_pct']:.0f}%" if q_info else ""
                    if st.button(
                        f"{status_icon} {sub.code} {sub.title}{score_txt}",
                        key=f"home_btn_{sub.id}",
                        use_container_width=True,
                    ):
                        _go_to_subtopic(unit.id, sub.id)
                        st.rerun()

    # Gráfico de diagnóstico por unidad si existen resultados
    unit_scores = []
    for unit in UNITS:
        scores = [quiz_results[s.id]["best_pct"] for s in unit.subtopics if s.id in quiz_results]
        unit_scores.append((f"U{unit.number}: {_unit_title(unit)[:18]}", float(np.mean(scores)) if scores else 0.0, len(scores)))

    if any(cnt > 0 for _, _, cnt in unit_scores):
        st.markdown(_t("diag_header"))
        fig, ax = plt.subplots(figsize=(8.0, 3.2))
        labels = [u[0] for u in unit_scores]
        vals = [u[1] for u in unit_scores]
        colors = ["#10b981" if v >= 75 else ("#f59e0b" if v >= 60 else "#ef4444") for v in vals]
        ax.barh(labels, vals, color=colors)
        ax.axvline(60.0, color="#334155", linestyle="--", linewidth=1.2, label=_t("diag_pass_line"))
        ax.set_xlim(0, 105)
        ax.set_xlabel(_t("diag_xlabel"))
        ax.invert_yaxis()
        ax.legend(fontsize=8)
        ax.grid(axis="x", alpha=0.3, linestyle="--")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def render_subtopic_view(progress: Dict[str, Any]) -> None:
    unit = get_unit_by_id(st.session_state["selected_unit_id"]) or UNITS[0]
    found = get_subtopic_by_id(st.session_state["selected_subtopic_id"])
    if found is None or found[0].id != unit.id:
        subtopic = unit.subtopics[0]
        st.session_state["selected_subtopic_id"] = subtopic.id
    else:
        subtopic = found[1]

    completed_subs = set(progress["completed_subtopics"])
    completed_exs = set(progress["completed_exercises"])
    is_studied = subtopic.id in completed_subs

    # Encabezado del subtema
    head_l, head_r = st.columns([3.5, 1.3])
    with head_l:
        st.caption(_t("unit_prefix", num=unit.number, title=_unit_title(unit)))
        st.title(f"{subtopic.code} {subtopic.title}")
        st.markdown(f"*{subtopic.summary}*")
        if _t("content_lang_notice"):
            st.caption(_t("content_lang_notice"))
    with head_r:
        st.write("")
        toggle_label = _t("marked_studied") if is_studied else _t("mark_studied")
        if st.button(toggle_label, key=f"toggle_sub_{subtopic.id}", use_container_width=True, type=("secondary" if is_studied else "primary")):
            set_subtopic_completed(subtopic.id, not is_studied)
            st.rerun()

    # Navegación rápida anterior / siguiente subtema
    all_subs = get_all_subtopics()
    cur_idx = next(i for i, (_, s) in enumerate(all_subs) if s.id == subtopic.id)
    nav1, _, nav3 = st.columns([1.4, 3, 1.4])
    with nav1:
        if cur_idx > 0:
            prev_u, prev_s = all_subs[cur_idx - 1]
            if st.button(f"← {prev_s.code} {prev_s.title[:22]}", use_container_width=True):
                _go_to_subtopic(prev_u.id, prev_s.id)
                st.rerun()
    with nav3:
        if cur_idx < len(all_subs) - 1:
            next_u, next_s = all_subs[cur_idx + 1]
            if st.button(f"{next_s.code} {next_s.title[:22]} →", use_container_width=True):
                _go_to_subtopic(next_u.id, next_s.id)
                st.rerun()

    # Pestañas del subtema
    tab_names = [_t("tab_theory"), _t("tab_exercises"), _t("tab_quiz")]
    if subtopic.simulator_id:
        tab_names.insert(1, _t("tab_lab"))

    tabs = st.tabs(tab_names)
    tab_idx = 0

    # --- TAB 1: TEORÍA ---
    with tabs[tab_idx]:
        tab_idx += 1
        with st.container(border=True):
            st.markdown(_t("learning_objectives"))
            for obj in subtopic.learning_objectives:
                st.markdown(f"- {obj}")

        st.markdown(subtopic.theory_markdown)

        if subtopic.key_formulas:
            st.markdown(_t("key_formulas"))
            f_cols = st.columns(len(subtopic.key_formulas))
            for col, form in zip(f_cols, subtopic.key_formulas):
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{form['name']}**")
                        st.latex(form["latex"])
                        st.caption(form["description"])

        if subtopic.pseudocode:
            st.markdown(_t("pseudocode"))
            st.code(subtopic.pseudocode, language="text")

        if subtopic.case_study:
            st.markdown(_t("case_study"))
            st.markdown(
                f'<div class="case-box"><strong>{subtopic.case_study["title"]}</strong><br><br>{subtopic.case_study["body"]}</div>',
                unsafe_allow_html=True,
            )

        if subtopic.video is not None:
            st.markdown(_t("topic_video_header"))
            with st.container(border=True):
                v_left, v_right = st.columns([1.65, 1.0])
                with v_left:
                    st.video(subtopic.video.url)
                with v_right:
                    if subtopic.video.from_recommended_channel:
                        st.success(_t("topic_video_farall_badge"))
                    st.markdown(f"#### {subtopic.video.title}")
                    st.caption(
                        f"{_t('topic_video_channel', channel=subtopic.video.channel)} · "
                        f"{_t('topic_video_duration', duration=subtopic.video.duration)}"
                    )
                    if subtopic.video.summary:
                        st.markdown(subtopic.video.summary)
                    st.markdown(f"[{_t('topic_video_open_yt')}]({subtopic.video.url})")
                    st.caption(f"[{_t('topic_video_farall_link')}]({RECOMMENDED_CHANNEL_URL})")

    # --- TAB OPCIONAL: SIMULADOR ---
    if subtopic.simulator_id:
        with tabs[tab_idx]:
            tab_idx += 1
            render_simulator_by_id(subtopic.simulator_id)

    # --- TAB EJERCICIOS ---
    with tabs[tab_idx]:
        tab_idx += 1
        st.markdown(_t("solved_exercises"))
        for ex in subtopic.solved_exercises:
            with st.container(border=True):
                st.markdown(f'<span class="badge">{ex.category}</span>', unsafe_allow_html=True)
                st.markdown(f"#### {ex.title}")
                st.markdown(_t("statement", text=ex.statement))
                with st.expander(_t("view_steps"), expanded=True):
                    for step in ex.steps:
                        st.markdown(step)
                    st.success(_t("final_answer", text=ex.final_answer))
                    if ex.code:
                        st.markdown(_t("python_code"))
                        st.code(ex.code, language="python")

        st.markdown("---")
        st.markdown(_t("proposed_exercises"))
        for pex in subtopic.proposed_exercises:
            done_ex = pex.id in completed_exs
            with st.container(border=True):
                c_title, c_chk = st.columns([4, 1.3])
                with c_title:
                    st.markdown(_difficulty_badge(pex.difficulty), unsafe_allow_html=True)
                    st.markdown(f"#### {pex.title}")
                with c_chk:
                    checked = st.checkbox(_t("solved_chk"), value=done_ex, key=f"chk_ex_{pex.id}")
                    if checked != done_ex:
                        set_exercise_completed(pex.id, checked)
                        st.rerun()

                st.markdown(_t("statement", text=pex.statement))
                for h_i, hint in enumerate(pex.hints, start=1):
                    with st.expander(_t("hint_n", n=h_i)):
                        st.markdown(hint)
                with st.expander(_t("view_solution")):
                    st.markdown(pex.solution)
                    if pex.code_solution:
                        st.code(pex.code_solution, language="python")

    # --- TAB TEST ---
    with tabs[tab_idx]:
        render_quiz_engine(
            scope_id=subtopic.id,
            title=_t("quiz_subtopic_title", code=subtopic.code, title=subtopic.title),
            questions=subtopic.questions,
            progress=progress,
        )


def render_integrative_exams(progress: Dict[str, Any]) -> None:
    st.title(_t("exams_title"))
    st.caption(_t("exams_caption"))

    mode_labels = {"unit": _t("exams_mode_unit"), "global": _t("exams_mode_global")}
    mode = st.radio(
        _t("exams_mode_label"),
        ["unit", "global"],
        format_func=mode_labels.__getitem__,
        horizontal=True,
    )

    if mode == "unit":
        unit_options = {
            _t("exams_unit_opt", num=u.number, title=_unit_title(u), n=len(get_unit_questions(u.id))): u.id
            for u in UNITS
        }
        chosen_label = st.selectbox(_t("exams_unit_select"), list(unit_options.keys()))
        uid = unit_options[chosen_label]
        questions = get_unit_questions(uid)
        render_quiz_engine(
            scope_id=f"UNIT_{uid}",
            title=_t("exams_unit_title", label=chosen_label),
            questions=questions,
            progress=progress,
        )
    else:
        n_q = st.select_slider(_t("exams_n_questions"), options=[10, 15, 20, 25], value=15)
        all_q = get_all_questions()
        seed = st.session_state["quiz_seeds"].get("GLOBAL_EXAM", 1)
        rng = random.Random(seed)
        sampled = rng.sample(all_q, k=min(n_q, len(all_q)))
        render_quiz_engine(
            scope_id="GLOBAL_EXAM",
            title=_t("exams_global_title", n=len(sampled)),
            questions=sampled,
            progress=progress,
        )


def render_labs_hub() -> None:
    st.title(_t("labs_title"))
    st.caption(_t("labs_caption"))

    t1, t2, t3, t4, t5, t6 = st.tabs(
        [
            _t("lab_tab_search"),
            _t("lab_tab_meta"),
            _t("lab_tab_bayes"),
            _t("lab_tab_fuzzy"),
            _t("lab_tab_reg"),
            _t("lab_tab_multi"),
        ]
    )
    with t1:
        render_search_simulator()
    with t2:
        render_metaheuristics_simulator()
    with t3:
        render_bayes_simulator()
    with t4:
        render_fuzzy_simulator()
    with t5:
        render_regression_lab()
    with t6:
        render_multivariate_cancer_lab()


# ---------------------------------------------------------------------------
# Sidebar y Controlador Principal
# ---------------------------------------------------------------------------

def main() -> None:
    _init_session_state()
    progress = load_progress()
    stats = get_module_stats()

    with st.sidebar:
        st.markdown(_t("app_title"))
        st.caption(_t("app_subtitle"))

        if st.button(_t("lang_button"), key="toggle_lang_btn", use_container_width=True):
            st.session_state["lang"] = "en" if _lang() == "es" else "es"
            st.rerun()

        nav_options = list(NAV_KEY_MAP.keys())
        nav_labels = {k: _t(v) for k, v in NAV_KEY_MAP.items()}
        nav = st.radio(
            _t("nav_label"),
            nav_options,
            index=nav_options.index(st.session_state["nav_section"]),
            format_func=nav_labels.__getitem__,
        )
        st.session_state["nav_section"] = nav

        st.divider()

        # Selector directo de Unidad y Subtema en el sidebar
        st.markdown(_t("topic_selector"))
        unit_labels = [f"{u.number}. {_unit_title(u)}" for u in UNITS]
        cur_u_idx = next((i for i, u in enumerate(UNITS) if u.id == st.session_state["selected_unit_id"]), 0)
        picked_u_idx = st.selectbox(_t("unit_label"), range(len(UNITS)), index=cur_u_idx, format_func=lambda i: unit_labels[i])
        selected_unit: Unit = UNITS[picked_u_idx]
        if selected_unit.id != st.session_state["selected_unit_id"]:
            st.session_state["selected_unit_id"] = selected_unit.id
            st.session_state["selected_subtopic_id"] = selected_unit.subtopics[0].id
            st.session_state["nav_section"] = "Estudio por Tema"
            st.rerun()

        completed_subs = set(progress["completed_subtopics"])
        sub_labels = [f"{'✅' if s.id in completed_subs else '⬜'} {s.code} {s.title}" for s in selected_unit.subtopics]
        cur_s_idx = next(
            (i for i, s in enumerate(selected_unit.subtopics) if s.id == st.session_state["selected_subtopic_id"]),
            0,
        )
        picked_s_idx = st.selectbox(
            _t("subtopic_label"),
            range(len(selected_unit.subtopics)),
            index=cur_s_idx,
            format_func=lambda i: sub_labels[i],
        )
        if selected_unit.subtopics[picked_s_idx].id != st.session_state["selected_subtopic_id"]:
            st.session_state["selected_subtopic_id"] = selected_unit.subtopics[picked_s_idx].id
            st.session_state["nav_section"] = "Estudio por Tema"
            st.rerun()

        st.divider()

        # Buscador de conceptos
        st.markdown(_t("search_header"))
        query = st.text_input(
            "Ej: A*, AC-3, Bayes, Mamdani, MYCIN...",
            label_visibility="collapsed",
            placeholder=_t("search_placeholder"),
        )
        if query.strip():
            hits = search_subtopics(query)
            if not hits:
                st.caption(_t("search_none"))
            else:
                st.caption(_t("search_hits", n=len(hits)))
                for u_hit, s_hit, _ in hits[:6]:
                    if st.button(f"{s_hit.code} {s_hit.title}", key=f"search_hit_{s_hit.id}", use_container_width=True):
                        _go_to_subtopic(u_hit.id, s_hit.id)
                        st.rerun()

        st.divider()
        done_pct = int(round((len(completed_subs) / max(1, stats["subtopics"])) * 100))
        st.caption(_t("progress_caption", done=len(completed_subs), total=stats["subtopics"], pct=done_pct))
        st.progress(len(completed_subs) / max(1, stats["subtopics"]))

        with st.expander(_t("progress_options")):
            if st.button(_t("reset_progress_btn"), use_container_width=True):
                reset_progress()
                for key in list(st.session_state.keys()):
                    if key.startswith("submitted_"):
                        del st.session_state[key]
                st.rerun()

    # Renderizado de la vista seleccionada
    active = st.session_state["nav_section"]
    if active == "Inicio y Progreso":
        render_home_dashboard(progress)
    elif active == "Estudio por Tema":
        render_subtopic_view(progress)
    elif active == "Evaluaciones Integradoras":
        render_integrative_exams(progress)
    elif active == "Laboratorios Interactivos":
        render_labs_hub()


if __name__ == "__main__":
    main()
