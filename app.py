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
    bootstrap_parameters,
    compare_methods,
    eta_sensitivity,
    fit_all,
    generate_synthetic_cervical_data,
    load_paired_csv,
)
from cervical_stats.plotting import plot_eta_sensitivity, plot_regression_comparison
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

def _init_session_state() -> None:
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
    return f'<span class="badge {cls}">{difficulty}</span>'


# ---------------------------------------------------------------------------
# Renderizado de Simuladores Interactivos
# ---------------------------------------------------------------------------

def render_search_simulator() -> None:
    st.subheader("🗺️ Laboratorio de Búsqueda en Grafos (Mapa de Rumania — Russell & Norvig)")
    st.caption(
        "Compara estrategias no informadas (BFS, DFS, UCS) e informadas (Greedy, A* con heurística de distancia en línea recta $h_{SLD}$)."
    )

    cities = sorted(ROMANIA_GRAPH.keys())
    col1, col2, col3 = st.columns([2, 2, 3])
    with col1:
        start = st.selectbox("Ciudad de origen", cities, index=cities.index("Arad"), key="sim_search_start")
    with col2:
        goal = st.selectbox("Ciudad destino", cities, index=cities.index("Bucharest"), key="sim_search_goal")
    with col3:
        selected_algos = st.multiselect(
            "Algoritmos a comparar",
            ["BFS", "DFS", "UCS", "Greedy", "A*"],
            default=["BFS", "UCS", "Greedy", "A*"],
            key="sim_search_algos",
        )

    if goal != "Bucharest":
        st.info("Nota: la heurística $h_{SLD}$ clásica está tabulada hacia **Bucharest**. Para otros destinos, Greedy y A* operan con $h=0$.")

    if not selected_algos:
        st.warning("Selecciona al menos un algoritmo para ejecutar la simulación.")
        return

    rows = []
    results = []
    for algo in selected_algos:
        res = run_graph_search(algo, start=start, goal=goal)
        results.append(res)
        rows.append(
            {
                "Algoritmo": res["algorithm"],
                "Costo total (km)": res["cost"],
                "Saltos": res["steps"],
                "Nodos expandidos": res["nodes_expanded"],
                "Frontera máx.": res["max_frontier"],
                "Ruta encontrada": " → ".join(res["path"]),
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
        ax.bar(x - width / 2, expanded, width, label="Nodos expandidos", color="#2563eb")
        ax2 = ax.twinx()
        ax2.bar(x + width / 2, costs, width, label="Costo (km)", color="#10b981", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel("Nodos expandidos", color="#1d4ed8")
        ax2.set_ylabel("Costo de ruta (km)", color="#047857")
        ax.set_title(f"Comparación: {start} → {goal}")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c_trace:
        st.markdown("**Orden exacto de expansión por algoritmo:**")
        for r in results:
            with st.expander(f"{r['algorithm']} — {r['nodes_expanded']} nodos | {r['cost']} km", expanded=(r["algorithm"] == "A*")):
                st.code(" → ".join(r["expanded_order"]), language="text")


def render_metaheuristics_simulator() -> None:
    st.subheader("⛰️ Laboratorio de Búsqueda Estocástica y Poblacional (HC vs. Tabu Search vs. GA)")
    st.caption(
        "Maximización de una función multimodal no convexa $f(x) = \\sin(3x) + 0.55\\cos(7x) - 0.08(x-1.15)^2 + 1.5$ en $[-4, 4]$."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        x0 = st.slider("Punto inicial x₀ (HC y TS)", -3.8, 3.8, -2.8, 0.1, key="sim_meta_x0")
    with c2:
        tabu_tenure = st.slider("Tenencia Tabú", 2, 20, 8, 1, key="sim_meta_tenure")
    with c3:
        pop_size = st.slider("Población GA", 10, 60, 24, 2, key="sim_meta_pop")
    with c4:
        mut_rate = st.slider("Tasa de mutación GA", 0.0, 0.6, 0.2, 0.05, key="sim_meta_mut")

    hc = run_hill_climbing(x0=x0)
    ts = run_tabu_search(x0=x0, tabu_tenure=tabu_tenure)
    ga = run_genetic_algorithm(pop_size=pop_size, mutation_rate=mut_rate)

    xs_grid = np.linspace(-4.0, 4.0, 1000)
    ys_grid = multimodal_objective(xs_grid)
    global_idx = int(np.argmax(ys_grid))
    true_x, true_fx = float(xs_grid[global_idx]), float(ys_grid[global_idx])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Óptimo global ref.", f"f({true_x:.2f}) = {true_fx:.3f}")
    m2.metric("Hill Climbing", f"{hc['best_fx']:.3f}", f"x = {hc['best_x']:.2f}")
    m3.metric("Tabu Search", f"{ts['best_fx']:.3f}", f"x = {ts['best_x']:.2f}")
    m4.metric("Algoritmo Genético", f"{ga['best_fx']:.3f}", f"x = {ga['best_x']:.2f}")

    col_left, col_right = st.columns(2)
    with col_left:
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        ax.plot(xs_grid, ys_grid, color="#334155", linewidth=1.8, label="f(x)")
        ax.scatter([x0], [multimodal_objective(x0)], color="#64748b", s=70, marker="s", zorder=5, label="Inicio x₀")
        ax.scatter([hc["best_x"]], [hc["best_fx"]], color="#ef4444", s=95, marker="o", zorder=6, label="HC final")
        ax.scatter([ts["best_x"]], [ts["best_fx"]], color="#f59e0b", s=110, marker="^", zorder=7, label="Tabu mejor")
        ax.scatter([ga["best_x"]], [ga["best_fx"]], color="#10b981", s=120, marker="*", zorder=8, label="GA mejor")
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.set_title("Paisaje Multimodal y Óptimos Encontrados")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=0.3, linestyle="--")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        fig2, ax2 = plt.subplots(figsize=(6.2, 3.8))
        ax2.plot(ga["best_fx_history"], color="#10b981", linewidth=2.0, label="GA Mejor fitness")
        ax2.plot(ga["mean_fx_history"], color="#3b82f6", linestyle="--", linewidth=1.6, label="GA Fitness promedio")
        ax2.axhline(true_fx, color="#0f172a", linestyle=":", linewidth=1.2, label="Óptimo global")
        ax2.set_xlabel("Generación")
        ax2.set_ylabel("Aptitud f(x)")
        ax2.set_title("Curva de Convergencia del Algoritmo Genético")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.3, linestyle="--")
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)


def render_bayes_simulator() -> None:
    st.subheader("🧬 Laboratorio de Razonamiento Bayesiano (Integrado con `bayes_reasoning.py`)")
    st.caption(
        "Ejecuta en tiempo real el motor `calcular_vpp_bayes` del proyecto para explorar la falacia de la tasa base, "
        "frecuencias naturales y comparación entre dos escenarios clínicos."
    )

    preset_name = st.selectbox(
        "Cargar caso preconfigurado en Escenario 1",
        list(BAYES_PRESETS.keys()),
        key="sim_bayes_preset",
    )
    preset = BAYES_PRESETS[preset_name]
    st.caption(f"📌 {preset['descripcion']}")

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        st.markdown("#### Escenario 1 (Principal)")
        prev1 = st.slider("Prevalencia P(C) [%]", 0.05, 50.0, float(preset["prevalencia"] * 100), 0.05, key="b_p1") / 100.0
        sens1 = st.slider("Sensibilidad P(+|C) [%]", 50.0, 99.9, float(preset["sensibilidad"] * 100), 0.1, key="b_s1") / 100.0
        esp1 = st.slider("Especificidad P(-|¬C) [%]", 50.0, 99.9, float(preset["especificidad"] * 100), 0.1, key="b_e1") / 100.0
        pob1 = st.number_input("Cohorte (personas)", min_value=1000, max_value=1_000_000, value=int(preset["poblacion"]), step=10_000, key="b_n1")
        res1 = run_bayes_simulation(prev1, sens1, esp1, int(pob1))

    with col_e2:
        st.markdown("#### Escenario 2 (Comparación)")
        prev2 = st.slider("Prevalencia P(C) [%] (Esc. 2)", 0.05, 50.0, 15.0, 0.05, key="b_p2") / 100.0
        sens2 = st.slider("Sensibilidad P(+|C) [%] (Esc. 2)", 50.0, 99.9, 95.0, 0.1, key="b_s2") / 100.0
        esp2 = st.slider("Especificidad P(-|¬C) [%] (Esc. 2)", 50.0, 99.9, 90.0, 0.1, key="b_e2") / 100.0
        res2 = run_bayes_simulation(prev2, sens2, esp2, int(pob1))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("VPP Escenario 1 P(C|+)", f"{res1['vpp'] * 100:.2f}%", f"FPR: {res1['tasa_falsos_positivos'] * 100:.1f}%")
    k2.metric("VPN Escenario 1 P(¬C|-)", f"{res1['vpn'] * 100:.2f}%", f"P(+): {res1['evidencia_positiva'] * 100:.2f}%")
    k3.metric("VPP Escenario 2 P(C|+)", f"{res2['vpp'] * 100:.2f}%", f"Δ {(res2['vpp'] - res1['vpp']) * 100:+.2f} pp")
    fn1 = res1["frecuencias_naturales"]
    k4.metric("Verdaderos vs. Falsos (+)", f"{fn1['verdaderos_positivos']:,} VP", f"{fn1['falsos_positivos']:,} FP")

    g1, g2 = st.columns(2)
    with g1:
        prevals, vpps = bayes_sensitivity_curve(sens1, esp1)
        fig, ax = plt.subplots(figsize=(6.0, 3.6))
        ax.plot(prevals * 100, vpps * 100, color="#2563eb", linewidth=2.2, label="Curva VPP(P(C))")
        ax.scatter([prev1 * 100], [res1["vpp"] * 100], color="#dc2626", s=85, zorder=6, label="Escenario 1")
        ax.scatter([prev2 * 100], [res2["vpp"] * 100], color="#10b981", s=85, zorder=6, label="Escenario 2")
        ax.set_xlabel("Prevalencia a priori P(C) [%]")
        ax.set_ylabel("Valor Predictivo Positivo P(C|+) [%]")
        ax.set_title("Sensibilidad del VPP frente a la Tasa Base")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, linestyle="--")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with g2:
        fig2, ax2 = plt.subplots(figsize=(6.0, 3.6))
        fn2 = res2["frecuencias_naturales"]
        labels = ["Escenario 1", "Escenario 2"]
        vps = [fn1["verdaderos_positivos"], fn2["verdaderos_positivos"]]
        fps = [fn1["falsos_positivos"], fn2["falsos_positivos"]]
        x = np.arange(len(labels))
        ax2.bar(x, vps, width=0.45, label="Verdaderos Positivos (Enfermos)", color="#10b981")
        ax2.bar(x, fps, width=0.45, bottom=vps, label="Falsos Positivos (Sanos)", color="#ef4444", alpha=0.85)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        ax2.set_ylabel("Personas con alerta positiva")
        ax2.set_title(f"Composición de Alertas Positivas (N = {int(pob1):,})")
        ax2.legend(fontsize=8)
        ax2.grid(axis="y", alpha=0.3, linestyle="--")
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)


def render_fuzzy_simulator() -> None:
    st.subheader("🌫️ Laboratorio de Lógica Difusa Mamdani (Control Térmico Inteligente)")
    st.caption(
        "Observa las 4 etapas de inferencia difusa: Fuzzificación → Evaluación de Reglas (MIN/MAX) → Agregación → Defuzzificación por Centroide."
    )

    c1, c2 = st.columns(2)
    with c1:
        temp = st.slider("Temperatura ambiente [°C]", 0.0, 45.0, 26.0, 0.5, key="sim_fuzzy_temp")
    with c2:
        hum = st.slider("Humedad relativa [%]", 0.0, 100.0, 55.0, 1.0, key="sim_fuzzy_hum")

    out = run_mamdani_thermal_controller(temp, hum)

    m1, m2, m3 = st.columns(3)
    m1.metric("Temperatura de entrada", f"{out['temperature_c']:.1f} °C")
    m2.metric("Humedad de entrada", f"{out['humidity_pct']:.0f} %")
    m3.metric("Potencia del Ventilador (Centroide)", f"{out['crisp_power_pct']:.2f} %")

    col_info, col_plot = st.columns([1.0, 1.4])
    with col_info:
        st.markdown("**1. Grados de Pertenencia (Fuzzificación):**")
        st.dataframe(
            [{"Conjunto difuso": k, "Grado μ(x)": v} for k, v in out["fuzzification"].items()],
            width="stretch",
            hide_index=True,
        )
        st.markdown("**2. Fuerza de Disparo de Reglas:**")
        st.dataframe(
            [{"Regla": k, "Activación α": v} for k, v in out["rules"].items()],
            width="stretch",
            hide_index=True,
        )

    with col_plot:
        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        u = out["u_power"]
        ax.plot(u, out["mf_low"], linestyle="--", color="#3b82f6", alpha=0.65, label="Potencia Baja")
        ax.plot(u, out["mf_med"], linestyle="--", color="#f59e0b", alpha=0.65, label="Potencia Media")
        ax.plot(u, out["mf_high"], linestyle="--", color="#ef4444", alpha=0.65, label="Potencia Alta")
        ax.fill_between(u, 0, out["aggregated"], color="#6366f1", alpha=0.35, label="Conjunto Agregado")
        ax.plot(u, out["aggregated"], color="#312e81", linewidth=2.0)
        ax.axvline(out["crisp_power_pct"], color="#dc2626", linewidth=2.2, linestyle="-", label=f"Centroide = {out['crisp_power_pct']:.2f}%")
        ax.set_xlabel("Potencia del Ventilador [%]")
        ax.set_ylabel("Grado de pertenencia μ")
        ax.set_ylim(-0.02, 1.08)
        ax.set_title("Agregación Mamdani y Defuzzificación por Centroide")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3, linestyle="--")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def _fig_to_png_bytes(fig: Any, dpi: int = 300) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    return buf.getvalue()


def render_regression_lab() -> None:
    """Laboratorio SLR vs GOR2 vs GOR1 (paquete `cervical_stats`)."""
    st.subheader("📈 Laboratorio de Regresión con Error de Medición (SLR / GOR2 / GOR1)")
    st.caption(
        "Compara mínimos cuadrados (SLR), regresión ortogonal general convencional (GOR2 / Deming) y la GOR "
        "modificada de Das et al. (2018, BSSA) cuando X e Y se miden con error. Escenario: área nuclear "
        "cervical manual vs. segmentada automáticamente (µm²)."
    )

    with st.expander("📐 Fundamento matemático", expanded=False):
        st.markdown("**SLR:** mínimos cuadrados ordinarios de $Y$ sobre $X$ (supone $X$ sin error).")
        st.markdown("**GOR2** con $\\eta = \\sigma_y^2/\\sigma_x^2$:")
        st.latex(
            r"\beta_1 = \frac{S_y^2 - \eta S_x^2 + \sqrt{(S_y^2 - \eta S_x^2)^2 + 4\eta S_{xy}^2}}{2 S_{xy}},"
            r"\qquad \beta_0 = \bar{Y} - \beta_1 \bar{X}"
        )
        st.markdown("**GOR1 (Das et al., 2018):** proyección ponderada de $X$ sobre la recta GOR2, luego SLR $x_i = aX_i + b$:")
        st.latex(
            r"x_i = X_i + \frac{\beta_1 (Y_i - \beta_1 X_i - \beta_0)}{\eta + \beta_1^2},\qquad"
            r"\beta_{1,\mathrm{GOR1}} = \beta_1 a,\quad \beta_{0,\mathrm{GOR1}} = \beta_1 b + \beta_0"
        )
        st.info(
            "Las tres rectas pasan por $(\\bar X, \\bar Y)$ y la pendiente GOR1 queda siempre entre SLR y GOR2. "
            "SLR minimiza el RMSE dentro de la muestra por construcción; GOR2 recupera mejor la pendiente "
            "estructural si $\\eta$ es correcto; GOR1 es un compromiso con menor RMSE que GOR2 y menor sesgo que SLR."
        )

    source = st.radio(
        "Origen de los datos",
        ["Datos sintéticos", "Subir CSV"],
        horizontal=True,
        key="reg_source",
    )

    truth: Dict[str, Any] = {}
    x_label, y_label = "Área nuclear manual X (µm²)", "Área nuclear segmentada Y (µm²)"
    if source == "Datos sintéticos":
        c1, c2, c3 = st.columns(3)
        with c1:
            n = st.slider("Tamaño muestral n", 20, 500, 100, 10, key="reg_n")
            seed = int(st.number_input("Semilla", min_value=0, max_value=10_000, value=42, step=1, key="reg_seed"))
        with c2:
            true_slope = st.slider("Pendiente verdadera", 0.50, 1.50, 1.05, 0.01, key="reg_slope")
            true_intercept = st.slider("Intercepto verdadero (µm²)", -20.0, 30.0, 5.0, 0.5, key="reg_intercept")
        with c3:
            sigma_x = st.slider("σ_x error manual (µm²)", 0.0, 30.0, 8.0, 0.5, key="reg_sx")
            sigma_y = st.slider("σ_y error automático (µm²)", 0.0, 30.0, 8.0, 0.5, key="reg_sy")
        df = generate_synthetic_cervical_data(
            n=n, true_slope=true_slope, true_intercept=true_intercept, sigma_x=sigma_x, sigma_y=sigma_y, seed=seed
        )
        x, y = df[X_COL].to_numpy(), df[Y_COL].to_numpy()
        truth = {"true_slope": true_slope, "true_intercept": true_intercept, "x_true": df[X_TRUE_COL].to_numpy()}
        if sigma_x > 0 and sigma_y > 0:
            st.caption(f"η verdadero de la simulación = σ²_y / σ²_x = **{sigma_y**2 / sigma_x**2:.3f}**")
        with st.expander("🔎 Ver datos generados"):
            st.dataframe(df, hide_index=True, width="stretch")
            st.download_button(
                "⬇️ Descargar CSV sintético",
                df.to_csv(index=False, float_format="%.4f").encode("utf-8"),
                file_name="cervical_nuclear_area_synthetic.csv",
                mime="text/csv",
                key="reg_dl_synth",
            )
    else:
        uploaded = st.file_uploader("CSV con las dos variables continuas", type=["csv"], key="reg_upload")
        if uploaded is None:
            st.info("Sube un CSV con al menos dos columnas numéricas (p. ej. área manual y área automática).")
            return
        raw = uploaded.getvalue()
        try:
            preview = pd.read_csv(io.BytesIO(raw))
        except Exception as exc:  # noqa: BLE001 - mostrar cualquier error de lectura al usuario
            st.error(f"No se pudo leer el CSV: {exc}")
            return
        numeric_cols = [c for c in preview.columns if pd.to_numeric(preview[c], errors="coerce").notna().any()]
        if len(numeric_cols) < 2:
            st.error("El CSV debe contener al menos dos columnas numéricas.")
            return
        cx, cy = st.columns(2)
        x_col = cx.selectbox("Columna X (eje horizontal)", numeric_cols, index=0, key="reg_xcol")
        y_col = cy.selectbox("Columna Y (eje vertical)", numeric_cols, index=1, key="reg_ycol")
        if x_col == y_col:
            st.warning("Selecciona columnas distintas para X e Y.")
            return
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            data = load_paired_csv(io.BytesIO(raw), x_col, y_col)
        for w in caught:
            st.warning(str(w.message))
        x, y = data.x, data.y
        x_label, y_label = f"{x_col} (X)", f"{y_col} (Y)"
        st.caption(f"Pares válidos: **{x.size}** · filas descartadas: **{data.n_dropped}**")

    ce1, ce2 = st.columns(2)
    with ce1:
        eta = float(
            st.number_input(
                "η supuesto = σ²_y / σ²_x", min_value=0.01, max_value=100.0, value=1.0, step=0.25, key="reg_eta"
            )
        )
    with ce2:
        sens_etas = st.multiselect(
            "Valores de η para el análisis de sensibilidad",
            [0.25, 0.5, 1.0, 2.0, 4.0],
            default=[0.5, 1.0, 2.0],
            key="reg_sens_etas",
        )

    try:
        fits = fit_all(x, y, eta)
        table = compare_methods(x, y, eta=eta, results=fits, **truth)
    except ValueError as exc:
        st.error(f"No se pudo ajustar: {exc}")
        return

    m1, m2, m3 = st.columns(3)
    for col, name in zip((m1, m2, m3), ("SLR", "GOR2", "GOR1")):
        delta = f"sesgo {table.loc[name, 'slope_bias']:+.4f}" if truth else None
        col.metric(f"Pendiente {name}", f"{fits[name].slope:.4f}", delta, delta_color="off")

    g1, g2 = st.columns([1.25, 1.0])
    with g1:
        fig = plot_regression_comparison(
            x, y, fits, x_label=x_label, y_label=y_label,
            true_slope=truth.get("true_slope"), true_intercept=truth.get("true_intercept"),
        )
        st.pyplot(fig)
        png_main = _fig_to_png_bytes(fig)
        plt.close(fig)
    with g2:
        st.markdown(f"**Tabla comparativa (η = {eta:g})**")
        st.dataframe(table.drop(columns=["eta"]).T.style.format("{:.4f}"), width="stretch")
        best_rmse = table["RMSE"].idxmin()
        msg = f"Menor RMSE sobre X observado: **{best_rmse}**."
        if truth:
            msg += f" Mejor recuperación de la recta verdadera: **{table['RMSE_true_line'].idxmin()}**."
        st.caption(msg)

    latex = table.to_latex(
        float_format=lambda v: f"{v:.4f}",
        caption=f"Comparación de SLR, GOR2 y GOR1 ($\\eta={eta:g}$).",
        label="tab:gor_comparison",
    )
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇️ Tabla CSV", table.to_csv(float_format="%.4f").encode("utf-8"),
                       file_name="comparison_table.csv", mime="text/csv", key="reg_dl_csv")
    d2.download_button("⬇️ Tabla LaTeX", latex.encode("utf-8"), file_name="comparison_table.tex",
                       mime="text/x-tex", key="reg_dl_tex")
    d3.download_button("⬇️ Figura PNG (300 DPI)", png_main, file_name=f"comparison_eta_{eta:g}.png",
                       mime="image/png", key="reg_dl_png")

    st.markdown("#### Análisis de sensibilidad a η")
    if not sens_etas:
        st.caption("Selecciona al menos un valor de η.")
    else:
        sens = eta_sensitivity(x, y, etas=sorted(sens_etas), **truth)
        s1, s2 = st.columns([1.3, 1.0])
        with s1:
            fig_s = plot_eta_sensitivity(sens, true_slope=truth.get("true_slope"))
            st.pyplot(fig_s)
            png_sens = _fig_to_png_bytes(fig_s)
            plt.close(fig_s)
        with s2:
            cols = ["slope", "intercept", "RMSE", "MAE"] + (["slope_bias", "RMSE_true_line"] if truth else [])
            st.dataframe(sens[cols].style.format("{:.4f}"), width="stretch")
            st.download_button("⬇️ Sensibilidad CSV", sens.to_csv(float_format="%.4f").encode("utf-8"),
                               file_name="eta_sensitivity.csv", mime="text/csv", key="reg_dl_sens")
            st.download_button("⬇️ Figura sensibilidad PNG", png_sens, file_name="eta_sensitivity.png",
                               mime="image/png", key="reg_dl_sens_png")

    st.markdown("#### Intervalos de confianza bootstrap (95 %)")
    if st.checkbox("Calcular IC bootstrap de pendiente e intercepto", value=False, key="reg_boot"):
        n_boot = st.slider("Réplicas bootstrap", 200, 3000, 1000, 100, key="reg_nboot")
        with st.spinner("Remuestreando pares (X, Y)..."):
            boot = bootstrap_parameters(x, y, eta=eta, n_boot=n_boot, seed=0)
        st.dataframe(boot.style.format("{:.4f}"), width="stretch")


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
                f"📊 Mejor resultado registrado: **{prev['best_pct']:.1f}%** (Nota **{prev['best_grade']:.2f}**) "
                f"| Intentos: **{prev['attempts']}**"
            )
        else:
            st.caption("Aún no has rendido este test. Responde todas las preguntas para obtener tu evaluación y retroalimentación.")
    with top_c2:
        shuffle_mode = st.checkbox("Aleatorizar orden", value=False, key=f"shuf_{scope_id}")
    with top_c3:
        if st.button("🔄 Nuevo intento / Mezclar", key=f"retry_{scope_id}", use_container_width=True):
            st.session_state["quiz_seeds"][scope_id] = st.session_state["quiz_seeds"].get(scope_id, 0) + 1
            st.session_state.pop(f"submitted_{scope_id}", None)
            st.rerun()

    packed = _get_shuffled_questions(scope_id, questions, shuffle_mode)
    seed_tag = st.session_state["quiz_seeds"].get(scope_id, 0)

    with st.form(key=f"quiz_form_{scope_id}_{seed_tag}"):
        answers: Dict[str, int | None] = {}
        for idx, (q, opts) in enumerate(packed, start=1):
            st.markdown(f"**Pregunta {idx} de {len(packed)}** · `{q.question_type}` · *(Subtema {q.subtopic_id})*")
            st.markdown(q.prompt)
            option_labels = [text for _, text in opts]
            selected_label = st.radio(
                label=f"Selecciona una opción para la pregunta {idx}",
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

        submitted = st.form_submit_button("✅ Evaluar Test y Ver Retroalimentación", type="primary", use_container_width=True)

    if submitted:
        unanswered = [i + 1 for i, (q, _) in enumerate(packed) if answers.get(q.id) is None]
        if unanswered:
            st.warning(f"Faltan preguntas por responder: {unanswered}. Complétalas antes de evaluar.")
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
        r1.metric("Aciertos", f"{correct} / {total}")
        r2.metric("Porcentaje de logro", f"{pct:.1f}%")
        r3.metric("Nota estimada (escala 1.0–7.0)", f"{grade:.2f}", "Aprobado" if grade >= 4.0 else "Reforzar")

        if pct >= 80.0:
            st.success("Excelente dominio conceptual y técnico en esta evaluación.")
        elif pct >= 60.0:
            st.info("Nivel aprobatorio alcanzado. Revisa los detalles de las preguntas falladas para consolidar el dominio.")
        else:
            st.error("Se recomienda repasar la teoría y los ejercicios resueltos antes de reintentar el test.")

        q_map = {q.id: q for q in questions}
        unit_breakdown: Dict[str, List[int]] = {}
        st.markdown("### Revisión detallada de respuestas")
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
            with st.expander(f"{icon} Pregunta {idx} ({q.subtopic_id}) — {'Correcta' if is_ok else 'Incorrecta'}", expanded=(not is_ok)):
                st.markdown(f"**Enunciado:** {q.prompt}")
                st.markdown(f"- **Tu respuesta:** {q.options[chosen]}")
                st.markdown(f"- **Respuesta correcta:** {q.options[q.correct_index]}")
                st.markdown(f"**Explicación técnica:** {q.explanation}")

        if len(unit_breakdown) > 1:
            st.markdown("### Desempeño por Unidad Temática")
            rows = []
            for uid, (ok_cnt, tot_cnt) in sorted(unit_breakdown.items()):
                u_obj = get_unit_by_id(uid)
                rows.append(
                    {
                        "Unidad": f"{u_obj.number}. {u_obj.title}" if u_obj else uid,
                        "Correctas": f"{ok_cnt}/{tot_cnt}",
                        "Logro (%)": round((ok_cnt / tot_cnt) * 100.0, 1),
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
        """
        <div class="hero-card">
            <span class="badge">Doctorado en Inteligencia Artificial</span>
            <span class="badge">Página 2 · 5 Unidades · 20 Subtemas</span>
            <h1>🧠 Sistemas Inteligentes — Plataforma Interactiva</h1>
            <p>Módulo integral de teoría formal, ejercicios guiados y propuestos, laboratorios computacionales
            (incluyendo integración directa con <code>bayes_reasoning.py</code>) y tests autocorregibles.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Métricas globales
    sub_grades = [v["best_grade"] for k, v in quiz_results.items() if "." in k]
    avg_grade = round(sum(sub_grades) / len(sub_grades), 2) if sub_grades else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Subtemas estudiados", f"{len(completed_subs)} / {stats['subtopics']}")
    c2.metric("Ejercicios propuestos", f"{len(completed_exs)} / {stats['proposed_exercises']}")
    c3.metric("Tests completados", f"{len(sub_grades)} / {stats['subtopics']}")
    c4.metric("Nota promedio (tests)", f"{avg_grade:.2f}" if avg_grade > 0 else "—", "Escala 1.0–7.0")

    st.progress(len(completed_subs) / max(1, stats["subtopics"]), text="Avance global de estudio teórico")

    st.markdown("## 📚 Mapa Curricular — Áreas Temáticas (Página 2)")
    for unit in UNITS:
        done_in_unit = sum(1 for s in unit.subtopics if s.id in completed_subs)
        unit_pct = done_in_unit / max(1, len(unit.subtopics))
        with st.container(border=True):
            h_left, h_right = st.columns([3.5, 1.5])
            with h_left:
                st.markdown(f"### {unit.number}. {unit.title}")
                st.caption(unit.description)
            with h_right:
                st.metric("Avance unidad", f"{done_in_unit}/{len(unit.subtopics)} temas")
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
        unit_scores.append((f"U{unit.number}: {unit.title[:18]}", float(np.mean(scores)) if scores else 0.0, len(scores)))

    if any(cnt > 0 for _, _, cnt in unit_scores):
        st.markdown("## 📈 Diagnóstico de Desempeño en Evaluaciones por Unidad")
        fig, ax = plt.subplots(figsize=(8.0, 3.2))
        labels = [u[0] for u in unit_scores]
        vals = [u[1] for u in unit_scores]
        colors = ["#10b981" if v >= 75 else ("#f59e0b" if v >= 60 else "#ef4444") for v in vals]
        ax.barh(labels, vals, color=colors)
        ax.axvline(60.0, color="#334155", linestyle="--", linewidth=1.2, label="Exigencia 60% (Nota 4.0)")
        ax.set_xlim(0, 105)
        ax.set_xlabel("Mejor porcentaje promedio en tests (%)")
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
        st.caption(f"Unidad {unit.number} · {unit.title}")
        st.title(f"{subtopic.code} {subtopic.title}")
        st.markdown(f"*{subtopic.summary}*")
    with head_r:
        st.write("")
        toggle_label = "✅ Marcado como estudiado" if is_studied else "⬜ Marcar como estudiado"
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
    tab_names = ["📘 Teoría y Casos", "✏️ Ejercicios", "📝 Test de Evaluación"]
    if subtopic.simulator_id:
        tab_names.insert(1, "🔬 Laboratorio Interactivo")

    tabs = st.tabs(tab_names)
    tab_idx = 0

    # --- TAB 1: TEORÍA ---
    with tabs[tab_idx]:
        tab_idx += 1
        with st.container(border=True):
            st.markdown("#### 🎯 Resultados de Aprendizaje del Subtema")
            for obj in subtopic.learning_objectives:
                st.markdown(f"- {obj}")

        st.markdown(subtopic.theory_markdown)

        if subtopic.key_formulas:
            st.markdown("### 📐 Fórmulas y Expresiones Clave")
            f_cols = st.columns(len(subtopic.key_formulas))
            for col, form in zip(f_cols, subtopic.key_formulas):
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{form['name']}**")
                        st.latex(form["latex"])
                        st.caption(form["description"])

        if subtopic.pseudocode:
            st.markdown("### 💻 Pseudocódigo / Estructura Formal")
            st.code(subtopic.pseudocode, language="text")

        if subtopic.case_study:
            st.markdown("### 🏭 Caso de Estudio Aplicado")
            st.markdown(
                f'<div class="case-box"><strong>{subtopic.case_study["title"]}</strong><br><br>{subtopic.case_study["body"]}</div>',
                unsafe_allow_html=True,
            )

    # --- TAB OPCIONAL: SIMULADOR ---
    if subtopic.simulator_id:
        with tabs[tab_idx]:
            tab_idx += 1
            render_simulator_by_id(subtopic.simulator_id)

    # --- TAB EJERCICIOS ---
    with tabs[tab_idx]:
        tab_idx += 1
        st.markdown("### 🟢 Ejercicios Resueltos Paso a Paso")
        for ex in subtopic.solved_exercises:
            with st.container(border=True):
                st.markdown(f'<span class="badge">{ex.category}</span>', unsafe_allow_html=True)
                st.markdown(f"#### {ex.title}")
                st.markdown(f"**Enunciado:** {ex.statement}")
                with st.expander("Ver desarrollo paso a paso y respuesta", expanded=True):
                    for step in ex.steps:
                        st.markdown(step)
                    st.success(f"**Respuesta final:** {ex.final_answer}")
                    if ex.code:
                        st.markdown("**Código de verificación en Python:**")
                        st.code(ex.code, language="python")

        st.markdown("---")
        st.markdown("### 🟠 Ejercicios Propuestos (Aprendizaje Activo)")
        for pex in subtopic.proposed_exercises:
            done_ex = pex.id in completed_exs
            with st.container(border=True):
                c_title, c_chk = st.columns([4, 1.3])
                with c_title:
                    st.markdown(_difficulty_badge(pex.difficulty), unsafe_allow_html=True)
                    st.markdown(f"#### {pex.title}")
                with c_chk:
                    checked = st.checkbox("Resuelto", value=done_ex, key=f"chk_ex_{pex.id}")
                    if checked != done_ex:
                        set_exercise_completed(pex.id, checked)
                        st.rerun()

                st.markdown(f"**Enunciado:** {pex.statement}")
                for h_i, hint in enumerate(pex.hints, start=1):
                    with st.expander(f"💡 Pista {h_i}"):
                        st.markdown(hint)
                with st.expander("🔓 Ver solución propuesta"):
                    st.markdown(pex.solution)
                    if pex.code_solution:
                        st.code(pex.code_solution, language="python")

    # --- TAB TEST ---
    with tabs[tab_idx]:
        render_quiz_engine(
            scope_id=subtopic.id,
            title=f"📝 Test de Evaluación — {subtopic.code} {subtopic.title}",
            questions=subtopic.questions,
            progress=progress,
        )


def render_integrative_exams(progress: Dict[str, Any]) -> None:
    st.title("🎯 Evaluaciones Integradoras y Simulacro de Cátedra")
    st.caption(
        "Evalúa tu comprensión global por unidad temática o rinde un simulacro integrador de las 5 unidades "
        "(escala de calificación de posgrado 1.0–7.0 con exigencia 60%)."
    )

    mode = st.radio(
        "Selecciona el tipo de evaluación",
        ["Evaluación por Unidad Temática", "Simulacro Global de Cátedra (Todas las Unidades)"],
        horizontal=True,
    )

    if mode == "Evaluación por Unidad Temática":
        unit_options = {f"Unidad {u.number}: {u.title} ({len(get_unit_questions(u.id))} preguntas)": u.id for u in UNITS}
        chosen_label = st.selectbox("Unidad a evaluar", list(unit_options.keys()))
        uid = unit_options[chosen_label]
        questions = get_unit_questions(uid)
        render_quiz_engine(
            scope_id=f"UNIT_{uid}",
            title=f"Evaluación de Cátedra — {chosen_label}",
            questions=questions,
            progress=progress,
        )
    else:
        n_q = st.select_slider("Cantidad de preguntas del simulacro", options=[10, 15, 20, 25], value=15)
        all_q = get_all_questions()
        seed = st.session_state["quiz_seeds"].get("GLOBAL_EXAM", 1)
        rng = random.Random(seed)
        sampled = rng.sample(all_q, k=min(n_q, len(all_q)))
        render_quiz_engine(
            scope_id="GLOBAL_EXAM",
            title=f"Simulacro Global de Sistemas Inteligentes ({len(sampled)} preguntas)",
            questions=sampled,
            progress=progress,
        )


def render_labs_hub() -> None:
    st.title("🔬 Laboratorios Interactivos de Sistemas Inteligentes")
    st.caption(
        "Experimenta en vivo con los algoritmos fundamentales del curso, el motor `bayes_reasoning.py` "
        "y el módulo estadístico `cervical_stats` (SLR / GOR2 / GOR1)."
    )

    t1, t2, t3, t4, t5 = st.tabs(
        [
            "🗺️ Búsqueda en Grafos (U2)",
            "⛰️ Metaheurísticas HC/TS/GA (U2)",
            "🧬 Inferencia Bayesiana (U4)",
            "🌫️ Lógica Difusa Mamdani (U4)",
            "📈 Regresión con Error de Medición",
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


# ---------------------------------------------------------------------------
# Sidebar y Controlador Principal
# ---------------------------------------------------------------------------

def main() -> None:
    _init_session_state()
    progress = load_progress()
    stats = get_module_stats()

    with st.sidebar:
        st.markdown("## 🧠 Sistemas Inteligentes")
        st.caption("Doctorado en Inteligencia Artificial · Módulo Python")

        nav = st.radio(
            "Navegación principal",
            [
                "Inicio y Progreso",
                "Estudio por Tema",
                "Evaluaciones Integradoras",
                "Laboratorios Interactivos",
            ],
            index=[
                "Inicio y Progreso",
                "Estudio por Tema",
                "Evaluaciones Integradoras",
                "Laboratorios Interactivos",
            ].index(st.session_state["nav_section"]),
        )
        st.session_state["nav_section"] = nav

        st.divider()

        # Selector directo de Unidad y Subtema en el sidebar
        st.markdown("### 📂 Selector de Temas")
        unit_labels = [f"{u.number}. {u.title}" for u in UNITS]
        cur_u_idx = next((i for i, u in enumerate(UNITS) if u.id == st.session_state["selected_unit_id"]), 0)
        picked_u_idx = st.selectbox("Unidad", range(len(UNITS)), index=cur_u_idx, format_func=lambda i: unit_labels[i])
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
            "Subtema",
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
        st.markdown("### 🔍 Buscar Concepto")
        query = st.text_input("Ej: A*, AC-3, Bayes, Mamdani, MYCIN...", label_visibility="collapsed", placeholder="Buscar concepto...")
        if query.strip():
            hits = search_subtopics(query)
            if not hits:
                st.caption("Sin coincidencias.")
            else:
                st.caption(f"{len(hits)} coincidencia(s):")
                for u_hit, s_hit, _ in hits[:6]:
                    if st.button(f"{s_hit.code} {s_hit.title}", key=f"search_hit_{s_hit.id}", use_container_width=True):
                        _go_to_subtopic(u_hit.id, s_hit.id)
                        st.rerun()

        st.divider()
        done_pct = int(round((len(completed_subs) / max(1, stats["subtopics"])) * 100))
        st.caption(f"Progreso de estudio: **{len(completed_subs)}/{stats['subtopics']}** ({done_pct}%)")
        st.progress(len(completed_subs) / max(1, stats["subtopics"]))

        with st.expander("⚙️ Opciones de progreso"):
            if st.button("🗑️ Reiniciar progreso guardado", use_container_width=True):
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
