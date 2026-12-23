"""Diccionario de internacionalización (Español / Inglés) para la app Streamlit."""

from __future__ import annotations

from typing import Any, Dict

UNIT_TITLES_EN: Dict[str, str] = {
    "U1": "Artificial Intelligence",
    "U2": "Problem Solving by Search",
    "U3": "Knowledge Engineering",
    "U4": "Artificial Reasoning",
    "U5": "Expert Systems",
}

TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "es": {
        # Sidebar & Navegación
        "app_title": "## 🧠 Sistemas Inteligentes",
        "app_subtitle": "Doctorado en Inteligencia Artificial · Módulo Python",
        "lang_button": "🌐 Switch to English",
        "nav_label": "Navegación principal",
        "nav_home": "Inicio y Progreso",
        "nav_study": "Estudio por Tema",
        "nav_exams": "Evaluaciones Integradoras",
        "nav_labs": "Laboratorios Interactivos",
        "topic_selector": "### 📂 Selector de Temas",
        "unit_label": "Unidad",
        "subtopic_label": "Subtema",
        "search_header": "### 🔍 Buscar Concepto",
        "search_placeholder": "Buscar concepto...",
        "search_none": "Sin coincidencias.",
        "search_hits": "{n} coincidencia(s):",
        "progress_caption": "Progreso de estudio: **{done}/{total}** ({pct}%)",
        "progress_options": "⚙️ Opciones de progreso",
        "reset_progress_btn": "🗑️ Reiniciar progreso guardado",
        # Dificultad
        "diff_Básico": "Básico",
        "diff_Intermedio": "Intermedio",
        "diff_Avanzado": "Avanzado",
        # Inicio y Progreso
        "hero_badge_1": "Doctorado en Inteligencia Artificial",
        "hero_badge_2": "Página 2 · 5 Unidades · 20 Subtemas",
        "hero_title": "🧠 Sistemas Inteligentes — Plataforma Interactiva",
        "hero_desc": (
            "Módulo integral de teoría formal, ejercicios guiados y propuestos, laboratorios computacionales "
            "(incluyendo integración directa con <code>bayes_reasoning.py</code> y <code>cervical_stats</code>) "
            "y tests autocorregibles."
        ),
        "kpi_subtopics": "Subtemas estudiados",
        "kpi_exercises": "Ejercicios propuestos",
        "kpi_quizzes": "Tests completados",
        "kpi_avg_grade": "Nota promedio (tests)",
        "grade_scale": "Escala 1.0–7.0",
        "global_progress": "Avance global de estudio teórico",
        "curriculum_map": "## 📚 Mapa Curricular — Áreas Temáticas (Página 2)",
        "unit_progress": "Avance unidad",
        "topics_unit": "{done}/{total} temas",
        "diag_header": "## 📈 Diagnóstico de Desempeño en Evaluaciones por Unidad",
        "diag_pass_line": "Exigencia 60% (Nota 4.0)",
        "diag_xlabel": "Mejor porcentaje promedio en tests (%)",
        # Estudio por tema
        "unit_prefix": "Unidad {num} · {title}",
        "marked_studied": "✅ Marcado como estudiado",
        "mark_studied": "⬜ Marcar como estudiado",
        "tab_theory": "📘 Teoría y Casos",
        "tab_lab": "🔬 Laboratorio Interactivo",
        "tab_exercises": "✏️ Ejercicios",
        "tab_quiz": "📝 Test de Evaluación",
        "learning_objectives": "#### 🎯 Resultados de Aprendizaje del Subtema",
        "key_formulas": "### 📐 Fórmulas y Expresiones Clave",
        "pseudocode": "### 💻 Pseudocódigo / Estructura Formal",
        "case_study": "### 🏭 Caso de Estudio Aplicado",
        "topic_video_header": "### 🎬 Video explicativo del tema",
        "topic_video_channel": "Canal: **{channel}**",
        "topic_video_duration": "Duración: **{duration}**",
        "topic_video_farall_badge": "⭐ Canal recomendado (Dr. Andrés Farall · UBA)",
        "topic_video_open_yt": "🔗 Ver video directamente en YouTube",
        "topic_video_farall_link": "📺 Explorar canal del Dr. Andrés Farall",
        "reg_videos_exp": "🎬 Videos de apoyo del canal Dr. Andrés Farall (SLR, Random Forest y XGBoost)",
        "solved_exercises": "### 🟢 Ejercicios Resueltos Paso a Paso",
        "statement": "**Enunciado:** {text}",
        "view_steps": "Ver desarrollo paso a paso y respuesta",
        "final_answer": "**Respuesta final:** {text}",
        "python_code": "**Código de verificación en Python:**",
        "proposed_exercises": "### 🟠 Ejercicios Propuestos (Aprendizaje Activo)",
        "solved_chk": "Resuelto",
        "hint_n": "💡 Pista {n}",
        "view_solution": "🔓 Ver solución propuesta",
        "quiz_subtopic_title": "📝 Test de Evaluación — {code} {title}",
        "content_lang_notice": "",
        # Motor de Quizzes y Evaluaciones Integradoras
        "quiz_best": "📊 Mejor resultado registrado: **{pct:.1f}%** (Nota **{grade:.2f}**) | Intentos: **{attempts}**",
        "quiz_not_taken": "Aún no has rendido este test. Responde todas las preguntas para obtener tu evaluación y retroalimentación.",
        "quiz_shuffle": "Aleatorizar orden",
        "quiz_retry": "🔄 Nuevo intento / Mezclar",
        "quiz_question_header": "**Pregunta {idx} de {total}** · `{qtype}` · *(Subtema {sub})*",
        "quiz_select_opt": "Selecciona una opción para la pregunta {idx}",
        "quiz_submit": "✅ Evaluar Test y Ver Retroalimentación",
        "quiz_unanswered": "Faltan preguntas por responder: {missing}. Complétalas antes de evaluar.",
        "quiz_correct_metric": "Aciertos",
        "quiz_pct_metric": "Porcentaje de logro",
        "quiz_grade_metric": "Nota estimada (escala 1.0–7.0)",
        "quiz_pass": "Aprobado",
        "quiz_fail": "Reforzar",
        "quiz_msg_high": "Excelente dominio conceptual y técnico en esta evaluación.",
        "quiz_msg_mid": "Nivel aprobatorio alcanzado. Revisa los detalles de las preguntas falladas para consolidar el dominio.",
        "quiz_msg_low": "Se recomienda repasar la teoría y los ejercicios resueltos antes de reintentar el test.",
        "quiz_review_header": "### Revisión detallada de respuestas",
        "quiz_correct_word": "Correcta",
        "quiz_incorrect_word": "Incorrecta",
        "quiz_expander": "{icon} Pregunta {idx} ({sub}) — {status}",
        "quiz_your_answer": "- **Tu respuesta:** {ans}",
        "quiz_right_answer": "- **Respuesta correcta:** {ans}",
        "quiz_explanation": "**Explicación técnica:** {exp}",
        "quiz_unit_breakdown": "### Desempeño por Unidad Temática",
        "col_unit": "Unidad",
        "col_correct": "Correctas",
        "col_score_pct": "Logro (%)",
        "exams_title": "🎯 Evaluaciones Integradoras y Simulacro de Cátedra",
        "exams_caption": (
            "Evalúa tu comprensión global por unidad temática o rinde un simulacro integrador de las 5 unidades "
            "(escala de calificación de posgrado 1.0–7.0 con exigencia 60%)."
        ),
        "exams_mode_label": "Selecciona el tipo de evaluación",
        "exams_mode_unit": "Evaluación por Unidad Temática",
        "exams_mode_global": "Simulacro Global de Cátedra (Todas las Unidades)",
        "exams_unit_opt": "Unidad {num}: {title} ({n} preguntas)",
        "exams_unit_select": "Unidad a evaluar",
        "exams_unit_title": "Evaluación de Cátedra — {label}",
        "exams_n_questions": "Cantidad de preguntas del simulacro",
        "exams_global_title": "Simulacro Global de Sistemas Inteligentes ({n} preguntas)",
        # Hub de Laboratorios
        "labs_title": "🔬 Laboratorios Interactivos de Sistemas Inteligentes",
        "labs_caption": (
            "Experimenta en vivo con los algoritmos fundamentales del curso, el motor `bayes_reasoning.py` "
            "y el módulo estadístico `cervical_stats` (SLR / GOR2 / GOR1)."
        ),
        "lab_tab_search": "🗺️ Búsqueda en Grafos (U2)",
        "lab_tab_meta": "⛰️ Metaheurísticas HC/TS/GA (U2)",
        "lab_tab_bayes": "🧬 Inferencia Bayesiana (U4)",
        "lab_tab_fuzzy": "🌫️ Lógica Difusa Mamdani (U4)",
        "lab_tab_reg": "📈 Regresión Bivariada: AI-EIV (Y=MX+C) vs SLR/GOR2/GOR1",
        "lab_tab_multi": "🩺 Ecuación Múltiple de Cáncer (UCI Completo)",
        # Lab 1: Búsqueda
        "search_lab_title": "🗺️ Laboratorio de Búsqueda en Grafos (Mapa de Rumania — Russell & Norvig)",
        "search_lab_caption": (
            "Compara estrategias no informadas (BFS, DFS, UCS) e informadas (Greedy, A* con heurística de distancia en línea recta $h_{SLD}$)."
        ),
        "search_start": "Ciudad de origen",
        "search_goal": "Ciudad destino",
        "search_algos": "Algoritmos a comparar",
        "search_bucharest_note": "Nota: la heurística $h_{SLD}$ clásica está tabulada hacia **Bucharest**. Para otros destinos, Greedy y A* operan con $h=0$.",
        "search_select_one": "Selecciona al menos un algoritmo para ejecutar la simulación.",
        "col_algo": "Algoritmo",
        "col_cost": "Costo total (km)",
        "col_steps": "Saltos",
        "col_expanded": "Nodos expandidos",
        "col_frontier": "Frontera máx.",
        "col_path": "Ruta encontrada",
        "search_plot_cost": "Costo (km)",
        "search_plot_cost_y": "Costo de ruta (km)",
        "search_plot_title": "Comparación: {start} → {goal}",
        "search_trace_header": "**Orden exacto de expansión por algoritmo:**",
        "search_trace_exp": "{algo} — {nodes} nodos | {cost} km",
        # Lab 2: Metaheurísticas
        "meta_lab_title": "⛰️ Laboratorio de Búsqueda Estocástica y Poblacional (HC vs. Tabu Search vs. GA)",
        "meta_lab_caption": (
            "Maximización de una función multimodal no convexa $f(x) = \\sin(3x) + 0.55\\cos(7x) - 0.08(x-1.15)^2 + 1.5$ en $[-4, 4]$."
        ),
        "meta_x0": "Punto inicial x₀ (HC y TS)",
        "meta_tenure": "Tenencia Tabú",
        "meta_pop": "Población GA",
        "meta_mut": "Tasa de mutación GA",
        "meta_global_ref": "Óptimo global ref.",
        "meta_ga_name": "Algoritmo Genético",
        "meta_start_lbl": "Inicio x₀",
        "meta_hc_lbl": "HC final",
        "meta_ts_lbl": "Tabu mejor",
        "meta_ga_lbl": "GA mejor",
        "meta_landscape_title": "Paisaje Multimodal y Óptimos Encontrados",
        "meta_ga_best": "GA Mejor fitness",
        "meta_ga_mean": "GA Fitness promedio",
        "meta_global_opt": "Óptimo global",
        "meta_gen": "Generación",
        "meta_fit_y": "Aptitud f(x)",
        "meta_conv_title": "Curva de Convergencia del Algoritmo Genético",
        # Lab 3: Bayes
        "bayes_lab_title": "🧬 Laboratorio de Razonamiento Bayesiano (Integrado con `bayes_reasoning.py`)",
        "bayes_lab_caption": (
            "Ejecuta en tiempo real el motor `calcular_vpp_bayes` del proyecto para explorar la falacia de la tasa base, "
            "frecuencias naturales y comparación entre dos escenarios clínicos."
        ),
        "bayes_preset": "Cargar caso preconfigurado en Escenario 1",
        "bayes_s1": "#### Escenario 1 (Principal)",
        "bayes_s2": "#### Escenario 2 (Comparación)",
        "bayes_prev1": "Prevalencia P(C) [%]",
        "bayes_sens1": "Sensibilidad P(+|C) [%]",
        "bayes_esp1": "Especificidad P(-|¬C) [%]",
        "bayes_cohort": "Cohorte (personas)",
        "bayes_prev2": "Prevalencia P(C) [%] (Esc. 2)",
        "bayes_sens2": "Sensibilidad P(+|C) [%] (Esc. 2)",
        "bayes_esp2": "Especificidad P(-|¬C) [%] (Esc. 2)",
        "bayes_vpp1": "VPP Escenario 1 P(C|+)",
        "bayes_vpn1": "VPN Escenario 1 P(¬C|-)",
        "bayes_vpp2": "VPP Escenario 2 P(C|+)",
        "bayes_tp_fp": "Verdaderos vs. Falsos (+)",
        "bayes_curve_lbl": "Curva VPP(P(C))",
        "bayes_s1_lbl": "Escenario 1",
        "bayes_s2_lbl": "Escenario 2",
        "bayes_xlabel": "Prevalencia a priori P(C) [%]",
        "bayes_ylabel": "Valor Predictivo Positivo P(C|+) [%]",
        "bayes_title1": "Sensibilidad del VPP frente a la Tasa Base",
        "bayes_tp_bar": "Verdaderos Positivos (Enfermos)",
        "bayes_fp_bar": "Falsos Positivos (Sanos)",
        "bayes_bar_y": "Personas con alerta positiva",
        "bayes_title2": "Composición de Alertas Positivas (N = {n:,})",
        # Lab 4: Lógica Difusa
        "fuzzy_lab_title": "🌫️ Laboratorio de Lógica Difusa Mamdani (Control Térmico Inteligente)",
        "fuzzy_lab_caption": (
            "Observa las 4 etapas de inferencia difusa: Fuzzificación → Evaluación de Reglas (MIN/MAX) → Agregación → Defuzzificación por Centroide."
        ),
        "fuzzy_temp": "Temperatura ambiente [°C]",
        "fuzzy_hum": "Humedad relativa [%]",
        "fuzzy_m_temp": "Temperatura de entrada",
        "fuzzy_m_hum": "Humedad de entrada",
        "fuzzy_m_pow": "Potencia del Ventilador (Centroide)",
        "fuzzy_step1": "**1. Grados de Pertenencia (Fuzzificación):**",
        "fuzzy_col_set": "Conjunto difuso",
        "fuzzy_col_deg": "Grado μ(x)",
        "fuzzy_step2": "**2. Fuerza de Disparo de Reglas:**",
        "fuzzy_col_rule": "Regla",
        "fuzzy_col_alpha": "Activación α",
        "fuzzy_low": "Potencia Baja",
        "fuzzy_med": "Potencia Media",
        "fuzzy_high": "Potencia Alta",
        "fuzzy_agg": "Conjunto Agregado",
        "fuzzy_centroid": "Centroide = {val:.2f}%",
        "fuzzy_xlabel": "Potencia del Ventilador [%]",
        "fuzzy_ylabel": "Grado de pertenencia μ",
        "fuzzy_plot_title": "Agregación Mamdani y Defuzzificación por Centroide",
        # Lab 5: Regresión con Error de Medición
        "reg_title": "📈 Laboratorio de Regresión con Error de Medición (SLR / GOR2 / GOR1)",
        "reg_caption": (
            "Compara mínimos cuadrados (SLR), regresión ortogonal general convencional (GOR2 / Deming) y la GOR "
            "modificada de Das et al. (2018, BSSA) cuando X e Y se miden con error. Escenario: área nuclear "
            "cervical manual vs. segmentada automáticamente (µm²)."
        ),
        "reg_math_exp": "📐 Fundamento matemático",
        "reg_math_slr": "**SLR:** mínimos cuadrados ordinarios de $Y$ sobre $X$ (supone $X$ sin error).",
        "reg_math_gor2": "**GOR2** con $\\eta = \\sigma_y^2/\\sigma_x^2$:",
        "reg_math_gor1": "**GOR1 (Das et al., 2018):** proyección ponderada de $X$ sobre la recta GOR2, luego SLR $x_i = aX_i + b$:",
        "reg_math_info": (
            "Las tres rectas pasan por $(\\bar X, \\bar Y)$ y la pendiente GOR1 queda siempre entre SLR y GOR2. "
            "SLR minimiza el RMSE dentro de la muestra por construcción; GOR2 recupera mejor la pendiente "
            "estructural si $\\eta$ es correcto; GOR1 es un compromiso con menor RMSE que GOR2 y menor sesgo que SLR."
        ),
        "reg_source_label": "Origen de los datos",
        "reg_src_synth": "Datos sintéticos (SLR/GOR2/GOR1)",
        "reg_src_ai_eiv": "🤖 Nuevo Método IA: AI-EIV (Y = MX + C)",
        "reg_src_uci_shap": "Archivo UCI bivariado (SHAP)",
        "reg_src_uci_rf": "Archivo UCI bivariado (Random Forest)",
        "reg_src_uci_rf_gor1": "Archivo UCI (Híbrido RF ≈ GOR1)",
        "reg_src_csv": "Subir CSV bivariado (1 X, 1 Y)",
        "ai_math_exp": "🤖 Fundamento del Nuevo Método IA Independiente: AI-EIV (Y = M_IA·X + C_IA)",
        "ai_math_intro": (
            "**Cumplimiento directo del encargo:** `AI-EIV` es un **4.º método 100 % independiente** (no utiliza las fórmulas cerradas de SLR, GOR2 ni GOR1) "
            "que aprende directamente los parámetros $(M_{\\text{IA}}, C_{\\text{IA}})$ de una ecuación explícita **$Y = M_{\\text{IA}} X + C_{\\text{IA}}$**."
        ),
        "ai_math_steps": (
            "1. **Estandarización robusta (Mediana / MAD):** garantiza invarianza de escala y protección ante valores atípicos (*outliers*).\n"
            "2. **Pérdida ortogonal redescendiente (Cauchy-EIV):** a diferencia del error cuadrático $L_2$ usado por SLR/GOR2/GOR1 (punto de ruptura 0 %), "
            "la función no convexa de Cauchy atenúa automáticamente *outliers* de alto apalancamiento en $X$ e $Y$:\n"
            "3. **Optimización por IA + CV interna:** **Evolución Diferencial (metaheurística poblacional) + refinamiento Adam** (o **Red Neuronal Lineal con Adam**) "
            "explora globalmente la superficie no convexa y selecciona $(\\hat{\\eta}_{\\text{IA}}, c \\equiv \\delta, \\gamma)$ por validación cruzada interna sin adivinar $\\eta$."
        ),
        "ai_scenario_label": "Escenario de prueba (1 X continua, 1 Y continua)",
        "ai_optimizer_label": "Motor de optimización IA",
        "ai_opt_de": "Evolución Diferencial + Refinamiento Adam (recomendado)",
        "ai_opt_adam": "Red Neuronal Lineal (1 neurona Y = WX + b) + Adam",
        "ai_outlier_slider": "Fracción de outliers en X e Y (%)",
        "ai_eq_box_title": "##### 📐 Comparación de las 4 ecuaciones $Y = MX + C$",
        "ai_mc_header": "#### 📊 Benchmark Monte Carlo (Demostración estadística de superioridad sobre SLR, GOR2 y GOR1)",
        "ai_mc_reps": "Réplicas Monte Carlo por escenario",
        "ai_mc_btn": "🚀 Ejecutar Benchmark Monte Carlo (4 escenarios)",
        "ai_mc_spin": "Ejecutando réplicas Monte Carlo en los 4 escenarios...",
        "ai_mc_wins_title": "**Tasas de victoria (%) de AI-EIV en `RMSE_true_line` y valor-p (prueba exacta de signos)**",
        "ai_csv_toggle": "🤖 Incluir ecuación IA independiente (AI-EIV: Y = MX + C) en el CSV",
        "multi_title": "🩺 Ecuación Múltiple de Predicción de Cáncer Cervicouterino (Todas las variables X₁…Xₚ → Y)",
        "multi_caption": (
            "Responde al problema multivariable de `risk_factors_cervical_cancer.csv` (muchas X y una Y binaria de cáncer): "
            "elabora una ecuación múltiple explícita usando todas las variables clínicas sin fuga de información y la compara contra Random Forest y GBDT."
        ),
        "multi_target": "Variable objetivo de cáncer (Y)",
        "multi_feat_mode_label": "Cantidad de variables predictoras (X)",
        "multi_mode_all": "Todas las variables (p completo)",
        "multi_mode_one": "Solo 1 variable (X₁)",
        "multi_mode_two": "Solo 2 variables (X₁, X₂)",
        "multi_mode_custom": "Selección personalizada (k variables)",
        "multi_pick_x1": "Variable predictora X₁",
        "multi_pick_x2": "Variable predictora X₂",
        "multi_pick_multi": "Selecciona las variables predictoras (1 o más)",
        "multi_need_one": "Selecciona al menos 1 variable predictora para ajustar los modelos.",
        "multi_diff_vars": "Selecciona dos variables distintas para X₁ y X₂.",
        "multi_drop_miss": "Excluir columnas con >90 % de faltantes (STDs: Time since...)",
        "multi_l2": "Regularización L2 (λ)",
        "multi_balanced": "Balancear pesos de clase (recomendado por desbalance ~6.4 %)",
        "multi_thresh": "Umbral de clasificación clínico",
        "multi_eq_header": "#### 📐 Ecuación Múltiple Explícita de Predicción de Cáncer",
        "multi_eq_topk": "Mostrar Top-k variables en la ecuación resumida",
        "multi_eq_std_chk": "Mostrar ecuación en variables estandarizadas (z-score)",
        "multi_eq_full_exp": "📄 Ver ecuación múltiple completa (todas las variables)",
        "multi_comp_header": "#### 📊 Comparación Multivariable: Ecuación Múltiple (L2) vs Random Forest vs GBDT",
        "multi_coef_header": "#### 🔍 Coeficientes βⱼ y Odds Ratios (e^βⱼ) por factor de riesgo",
        "multi_calc_header": "#### 🧮 Calculadora Clínica Multivariable (Evaluar una paciente)",
        "multi_calc_prob": "Probabilidad estimada P(Y=1 | X)",
        "multi_calc_logit": "Predictor lineal (logit)",
        "multi_calc_class": "Clasificación (umbral activo)",
        "multi_calc_pos": "⚠️ Riesgo Elevado (Positivo)",
        "multi_calc_neg": "✅ Bajo Riesgo (Negativo)",
        "multi_vs_gor_header": "#### ⚖️ Comparación directa con SLR, GOR2, GOR1 y AI-EIV (¿Cuál es mejor y por qué?)",
        "multi_vs_gor_xcol": "Variable X única para SLR / GOR2 / GOR1 / AI-EIV",
        "multi_vs_gor_eta": "η supuesto para GOR1 / GOR2",
        "multi_vs_gor_dl_csv": "⬇️ Tabla Comparativa Completa CSV",
        "multi_vs_gor_dl_md": "⬇️ Informe Demostrativo (.md)",
        "multi_vs_gor_dl_png": "⬇️ Gráfica Comparativa PNG (300 DPI)",
        "multi_trends_header": "##### 📈 Curvas y tendencia de cada modelo (SLR, GOR2, GOR1, AI-EIV, Ecuación Múltiple, RF y GBDT)",
        "multi_trends_dl_png": "⬇️ Gráfica de Tendencias PNG (300 DPI)",
        "multi_math_proof_exp": "📐 Demostración matemática y sustitución paso a paso (ejemplo numérico en vivo)",
        "multi_math_step1": (
            "**1. Derivación desde los *odds* y el *logit* hasta la probabilidad $P(Y=1 \\mid \\mathbf{X}) \\in (0, 1)$:**  \n"
            "A diferencia de una recta $Y = MX + C$ (que toma valores en $(-\\infty, +\\infty)$), la ecuación logística iguala el logaritmo de los *odds* al predictor lineal $z$ y despeja $P$:"
        ),
        "multi_math_step2": (
            "**2. Estimación regularizada (L2) y des-estandarización exacta a escala original:**  \n"
            "El modelo se ajusta primero sobre variables estandarizadas $Z_j = (X_j - \\mu_j)/s_j$ minimizando la log-verosimilitud negativa penalizada por $\\lambda = {lam:g}$, y luego se sustituye $Z_j$ para recuperar los coeficientes en unidades clínicas originales:"
        ),
        "multi_math_step3": (
            "**3. Sustitución numérica paso a paso (en vivo con la paciente de la calculadora):**  \n"
            "Al sustituir los valores actuales de la paciente en la ecuación ajustada ({n_vars} variable(s)):"
        ),
        "multi_math_step4": (
            "**4. Interpretación del Odds Ratio ($e^{{\\beta_j}}$) y prueba de invariancia monótona frente a SLR / GOR1 / GOR2:**  \n"
            "Incrementar una variable $X_j$ en $+1$ unidad multiplica los *odds* por $e^{{\\beta_j}}$ "
            "(para **{top_feat}**: $\\beta = {top_b:+.4f} \\implies \\text{{OR}} = e^{{{top_b:.4f}}} = \\mathbf{{{top_or:.3f}}}$).  \n"
            "Por otro lado, para cualquier par de rectas bivariadas con pendiente del mismo signo (`SLR`, `GOR1`, `GOR2`), el ordenamiento de las pacientes es idéntico ($M_1 X_i + C_1 > M_1 X_k + C_1 \\iff X_i > X_k$), "
            "por lo que empatan en `CV_ROC_AUC = {slr_auc:.4f}`, mientras los modelos de IA alcanzan **`{best_auc:.4f}`** (`{best_m}`)."
        ),
        "reg_shap_chk": "Incluir modelo SHAP (GBRT + TreeSHAP exacto)",
        "reg_rf_chk": "Incluir modelo Random Forest (RF)",
        "reg_uci_pair_preset": "Par de preguntas sugerido (Top-5 atribución global SHAP)",
        "reg_uci_rf_pair_preset": "Par de preguntas sugerido (Top-5 importancia global Random Forest / Gini)",
        "reg_uci_custom_pair": "Seleccionar manualmente cualquier par del CSV UCI",
        "reg_uci_global_exp": "📊 Atribución global TreeSHAP en UCI (referencia Figura 8A — Biopsy)",
        "reg_uci_global_caption": (
            "Modelo GBDT en log-odds (split estratificado 75/25 antes de imputar con mediana de entrenamiento). "
            "ROC-AUC prueba: **{auc:.4f}** · Error axioma eficiencia TreeSHAP: **{err:.2e}**"
        ),
        "reg_uci_rf_global_exp": "🌲 Importancia global Random Forest (Gini) en UCI (referencia Figura 8B — Biopsy)",
        "reg_uci_rf_global_caption": (
            "Bosque aleatorio clasificador (split estratificado 75/25 antes de imputar con mediana de entrenamiento). "
            "ROC-AUC Random Forest en prueba: **{rf_auc:.4f}**"
        ),
        "reg_shap_slope_metric": "Pendiente ef. SHAP",
        "reg_rf_slope_metric": "Pendiente ef. RF",
        "reg_shap_delta": "mean|φ| = {val:.4f}",
        "reg_best_cv": " Menor RMSE en CV 5-fold: **{best}**.",
        "reg_latex_caption_shap": "Comparación de SLR, GOR2, GOR1 y SHAP ($\\eta={eta:g}$).",
        "reg_latex_caption_rf": "Comparación de SLR, GOR2, GOR1 y Random Forest ($\\eta={eta:g}$).",
        "reg_params_shap_exp": "⚙️ Parámetros del modelo SHAP (GBRT — Regresión y CV)",
        "reg_params_rf_exp": "⚙️ Parámetros del modelo Random Forest (RF — Regresión y CV)",
        "reg_params_global_shap": "**Parámetros del clasificador global SHAP (GBDT log-odds → Biopsy)**",
        "reg_params_global_rf": "**Parámetros del clasificador global Random Forest (Gini → Biopsy)**",
        "reg_p_nest": "Número de árboles (n_estimators)",
        "reg_p_lr": "Tasa de aprendizaje (learning_rate)",
        "reg_p_depth": "Profundidad máxima (max_depth)",
        "reg_p_leaf": "Mín. muestras por hoja (min_samples_leaf)",
        "reg_p_l2": "Regularización L2 (l2_reg λ)",
        "reg_p_cv": "Pliegues validación cruzada (cv_folds)",
        "reg_p_seed": "Semilla aleatoria (seed)",
        "reg_p_test_size": "Proporción de prueba (test_size)",
        "reg_p_max_feat": "Submuestreo de variables (max_features)",
        "reg_p_active_summary": "📋 **Configuración activa:** {summary}",
        "reg_rf_gor1_math_exp": "📐 Formulación matemática y descomposición paso a paso de RF-GOR1 (Y = mx + c)",
        "reg_rf_gor1_math_intro": (
            "**Objetivo:** aproximar Random Forest a la regresión ortogonal modificada **GOR1 (Das et al., 2018)** "
            "para corregir el sesgo de atenuación cuando $X$ se mide con error, reducir el sobreajuste fuera de muestra de RF "
            "y expresar el modelo explícitamente en la forma **$Y = mx + c$ más una corrección no lineal ortogonal**."
        ),
        "reg_rf_gor1_step1": (
            "**Paso 1 — Proyección ortogonal ponderada y recta GOR1 (Das et al., 2018):**  \n"
            "A partir de la recta ortogonal convencional **GOR2** ($\\beta_0, \\beta_1$) y la razón de varianzas de error $\\eta = \\sigma_y^2 / \\sigma_x^2$, "
            "se proyecta cada observación $X_i$ para obtener la coordenada des-atenuada $x_i$, y luego se ajusta por mínimos cuadrados el puente lineal $x_i = a X_i + b$:"
        ),
        "reg_rf_gor1_step2": (
            "**Paso 2 — Random Forest des-atenuado y acoplamiento convexo con GOR1:**  \n"
            "Se entrena el bosque aleatorio $\\hat{f}_{\\text{RF}}^{\\star}(x) = \\frac{1}{B}\\sum_{k=1}^{B} T_k(x)$ sobre los pares proyectados $(x_i, Y_i)$ "
            "(en lugar de $X_i$ con ruido) y se combina con la recta GOR1 mediante el peso estructural $\\alpha \\in [0, 1]$:"
        ),
        "reg_rf_gor1_step3": (
            "**Paso 3 — Descomposición ortogonal del bosque $\\hat{f}_{\\text{RF}}^{\\star}(aX + b)$ en recta + residuo no lineal:**  \n"
            "Sea $y_{\\text{RF}}(X) = \\hat{f}_{\\text{RF}}^{\\star}(aX + b)$. Se extrae su tendencia lineal exacta sobre $X$ "
            "($m_{\\text{RF},X}, c_{\\text{RF},X}$) y se reescribe sobre la coordenada puente $x = aX + b$ "
            "($m_{\\text{RF}}^{\\star} = m_{\\text{RF},X}/a$, $c_{\\text{RF}}^{\\star} = c_{\\text{RF},X} - m_{\\text{RF}}^{\\star}b$), "
            "separando exactamente la tendencia lineal de la desviación no lineal pura $\\delta_{\\text{RF}}^{\\star}$:"
        ),
        "reg_rf_gor1_step3_ortho": (
            "Por construcción de mínimos cuadrados ($L_2$), el residuo no lineal $\\delta_{\\text{RF}}^{\\star}$ cumple exactamente "
            "**media cero** y **ortogonalidad (covarianza cero) con $X$**:"
        ),
        "reg_rf_gor1_step4": (
            "**Paso 4 — Sustitución algebraica y agrupación exacta en la forma $Y = mx + c$:**  \n"
            "Sustituyendo el Paso 3 en el Paso 2 y agrupando por separado los términos que multiplican a **$X$** (pendiente $m$), "
            "los términos **constantes** (intercepto $c$) y la **corrección no lineal**:"
        ),
        "reg_rf_gor1_step4_final": (
            "De donde resulta la **descomposición exacta en forma $Y = mx + c$** con sus coeficientes cerrados:"
        ),
        "reg_rf_gor1_glossary": (
            "**Significado de cada símbolo:**\n\n"
            "| Símbolo | Significado |\n"
            "|---|---|\n"
            "| $X,\\; Y$ | Variables observadas con error de medición ($\\eta = \\sigma_y^2/\\sigma_x^2$). |\n"
            "| $x_i = aX_i + b$ | Coordenada des-atenuada de GOR1 y su puente lineal sobre $X$ observado. |\n"
            "| $m_{\\text{GOR1}},\\; c_{\\text{GOR1}}$ | Pendiente e intercepto de la recta GOR1 ($\\beta_1 a$ y $\\beta_1 b + \\beta_0$). |\n"
            "| $\\hat{f}_{\\text{RF}}^{\\star}(x)$ | Bosque aleatorio entrenado sobre $(x_i, Y_i)$ (eje des-atenuado). |\n"
            "| $m_{\\text{RF}}^{\\star},\\; c_{\\text{RF}}^{\\star}$ | Pendiente e intercepto de la tendencia lineal del bosque sobre $x = aX + b$. |\n"
            "| $\\delta_{\\text{RF}}^{\\star}(aX+b)$ | Desviación no lineal pura del bosque (media $0$, covarianza $0$ con $X$). |\n"
            "| $\\alpha \\in [0, 1]$ | Peso estructural: $\\alpha=0$ (RF proyectado puro), $0<\\alpha<1$ (híbrido), $\\alpha=1$ (GOR1 exacto). |"
        ),
        "reg_rf_gor1_math_note": (
            "**Casos límite:** si $\\alpha = 0$, se obtiene **RF puro sobre el eje proyectado de GOR1**; "
            "si $0 < \\alpha < 1$, la predicción es la **recta $Y = m_{\\text{RF-GOR1}}X + c_{\\text{RF-GOR1}}$ más la corrección no lineal atenuada $(1-\\alpha)\\delta_{\\text{RF}}^{\\star}$**; "
            "si $\\alpha = 1$, entonces $(1-\\alpha)\\delta = 0$, $m = m_{\\text{GOR1}}$, $c = c_{\\text{GOR1}}$ y **converge idénticamente a GOR1** ($\\text{RMSE}_{\\text{vs GOR1}} = 0$)."
        ),
        "reg_rf_gor1_params_exp": "⚙️ Parámetros del modelo RF aproximado a GOR1 (RF-GOR1)",
        "reg_p_alpha": "Peso de aproximación a GOR1 (α)",
        "reg_rf_gor1_metric": "Pendiente ef. RF-GOR1",
        "reg_rf_gor1_delta": "ΔGOR1 = {val:+.4f}",
        "reg_rf_gor1_eq_box": (
            "**Ecuación compuesta sobre $X$ observado:** "
            "$\\hat{{Y}}_{{\\text{{RF-GOR1}}}}(X) = {w_rf:.2f}\\,\\hat{{f}}_{{\\text{{RF}}}}^{{\\star}}({a:.4f}X {b:+.4f}) + "
            "{alpha:.2f}\\,({b1:.4f}X {b0:+.4f})$  \n"
            "**Fórmula adaptada $Y = mx + c$:** $\\hat{{Y}} = {eb1:.4f}X {eb0:+.4f}$ "
            "· **Fidelidad lineal $R^2$:** `{fid:.4f}` (RMSE vs modelo completo: `{lin_rmse:.4f}`) "
            "· **Distancia $L_2$ a GOR1 (`RMSE_vs_GOR1`):** `{dist:.4f}` (frente a `{dist_rf:.4f}` de RF estándar)"
        ),
        "reg_rf_gor1_mxc_title": "##### 📐 Fórmula $Y = mx + c$ adaptada a RF-GOR1 y evaluador interactivo",
        "reg_rf_gor1_mxc_deriv": (
            "- **Pendiente $m$:** $m = {w_rf:.2f}\\cdot({m_rf:.4f}\\cdot{a:.4f}) + {alpha:.2f}\\cdot({m_g1:.4f}) = \\mathbf{{{m:.4f}}}$  \n"
            "- **Intercepto $c$:** $c = {w_rf:.2f}\\cdot({m_rf:.4f}\\cdot({b:.4f}) {c_rf:+.4f}) + {alpha:.2f}\\cdot({c_g1:.4f}) = \\mathbf{{{c:.4f}}}$  \n"
            "- **Ecuación cerrada:** `{formula}`"
        ),
        "reg_rf_gor1_calc_x": "Probar valor de X en Y = mx + c",
        "reg_rf_gor1_calc_lin": "Y lineal (mX + c)",
        "reg_rf_gor1_calc_nl": "Corrección no lineal (1−α)·δ",
        "reg_rf_gor1_calc_full": "Y completo RF-GOR1",
        "reg_rf_gor1_calc_gor1": "Referencia GOR1",
        "reg_rf_gor1_interp_exp": "💡 Interpretación práctica de la descomposición (con tus datos actuales)",
        "reg_rf_gor1_interp_body": (
            "**En una frase:** la predicción de `RF-GOR1` se divide en **dos partes independientes que no se estorban entre sí**: "
            "(1) una **recta global corregida** $Y = {m:.4f}X {c:+.4f}$ y "
            "(2) un **ajuste fino no lineal** ${w_rf:.2f}\\,\\delta_{{\\text{{RF}}}}^{{\\star}}({a:.4f}X {b:+.4f})$ "
            "que aporta correcciones locales sin alterar ni el promedio ni la pendiente global.\n\n"
            "1. **Qué hace el puente $x_i = {a:.4f}X {b:+.4f}$:** filtra primero el error de medición proyectando $X$ sobre el eje des-atenuado de GOR1 antes de entrenar los árboles, evitando que Random Forest aplaste la pendiente o memorice ruido.\n"
            "2. **Lectura de la pendiente ($m = {m:.4f}$):** por cada aumento de 1 unidad en **{x_col}**, el valor esperado de **{y_col}** cambia en **{m:+.4f}** unidades "
            "(frente a GOR1 = `{m_g1:.4f}`, SLR = `{m_slr:.4f}` y RF estándar = `{m_rf:.4f}`), con el dial de rigidez en **$\\alpha = {alpha:.2f}$** ({alpha_regime}).\n"
            "3. **Lectura del intercepto ($c = {c:.4f}$):** cuando **{x_col} = 0**, la línea base estimada de **{y_col}** es **`{c:.4f}`**.\n"
            "4. **Por qué $\\delta_{{\\text{{RF}}}}^{{\\star}}$ es ortogonal ($\\overline{{\\delta}}=0$, $\\operatorname{{Cov}}(X,\\delta)=0$):** "
            "en promedio, las subidas y bajadas locales de los árboles se compensan (no sesgan $c$) y no inclinan la tendencia global (no sesgan $m$); "
            "así, toda la relación lineal global queda contenida en $Y = mx + c$.\n"
            "5. **Peso real lineal vs. no lineal:** la recta $Y = {m:.4f}X {c:+.4f}$ reproduce el **{fid_pct:.2f} %** de la variación del modelo completo "
            "(`Fidelidad R² = {fid:.4f}`, diferencia `RMSE = {lin_rmse:.4f}`). {linearity_note} "
            "En validación cruzada, `RF-GOR1` obtiene `CV_RMSE = {cv_rfg1:.4f}` frente a `{cv_rf:.4f}` de RF estándar."
        ),
        "reg_rf_gor1_regime_0": "RF proyectado puro: máxima flexibilidad no lineal",
        "reg_rf_gor1_regime_1": "convergencia exacta a GOR1: término no lineal nulo",
        "reg_rf_gor1_regime_mid": "equilibrio híbrido entre flexibilidad del bosque y estabilidad de GOR1",
        "reg_rf_gor1_lin_high": "Esto indica que la relación real entre estas dos variables es **casi completamente lineal**, por lo que regularizar RF hacia GOR1 evita escalones innecesarios.",
        "reg_rf_gor1_lin_mod": "Esto indica una **contribución no lineal apreciable** de los árboles que complementa la tendencia lineal global de GOR1.",
        "reg_latex_caption_rf_gor1": "Aproximación matemática RF-GOR1 vs SLR, GOR2, GOR1 y RF ($\\eta={eta:g}$).",
        "reg_uci_missing_err": "No se encontró el archivo UCI en `{path}`.",
        "reg_xlabel_default": "Área nuclear manual X (µm²)",
        "reg_ylabel_default": "Área nuclear segmentada Y (µm²)",
        "reg_n": "Tamaño muestral n",
        "reg_seed": "Semilla",
        "reg_true_slope": "Pendiente verdadera",
        "reg_true_intercept": "Intercepto verdadero (µm²)",
        "reg_sx": "σ_x error manual (µm²)",
        "reg_sy": "σ_y error automático (µm²)",
        "reg_true_eta": "η verdadero de la simulación = σ²_y / σ²_x = **{val:.3f}**",
        "reg_view_data": "🔎 Ver datos generados",
        "reg_dl_synth": "⬇️ Descargar CSV sintético",
        "reg_upload": "CSV con las dos variables continuas",
        "reg_upload_info": "Sube un CSV con al menos dos columnas numéricas (p. ej. área manual y área automática).",
        "reg_read_err": "No se pudo leer el CSV: {err}",
        "reg_two_cols_err": "El CSV debe contener al menos dos columnas numéricas.",
        "reg_xcol": "Columna X (eje horizontal)",
        "reg_ycol": "Columna Y (eje vertical)",
        "reg_diff_cols": "Selecciona columnas distintas para X e Y.",
        "reg_valid_pairs": "Pares válidos: **{valid}** · filas descartadas: **{dropped}**",
        "reg_eta_input": "η supuesto = σ²_y / σ²_x",
        "reg_sens_etas": "Valores de η para el análisis de sensibilidad",
        "reg_fit_err": "No se pudo ajustar: {err}",
        "reg_slope_metric": "Pendiente {name}",
        "reg_bias_delta": "sesgo {val:+.4f}",
        "reg_table_header": "**Tabla comparativa (η = {eta:g})**",
        "reg_best_rmse": "Menor RMSE sobre X observado: **{best}**.",
        "reg_best_true": " Mejor recuperación de la recta verdadera: **{best}**.",
        "reg_latex_caption": "Comparación de SLR, GOR2 y GOR1 ($\\eta={eta:g}$).",
        "reg_dl_csv": "⬇️ Tabla CSV",
        "reg_dl_tex": "⬇️ Tabla LaTeX",
        "reg_dl_png": "⬇️ Figura PNG (300 DPI)",
        "reg_dl_analysis_md": "⬇️ Análisis comparativo (.md)",
        "reg_analysis_header": "#### 📊 Análisis comparativo de cada modelo",
        "reg_analysis_matrix_title": "**Matriz resumen comparativa por criterios**",
        "reg_analysis_strengths": "**Fortalezas:**",
        "reg_analysis_limitations": "**Limitaciones:**",
        "reg_analysis_when": "**Cuándo usarlo:**",
        "reg_sens_header": "#### Análisis de sensibilidad a η",
        "reg_sens_select": "Selecciona al menos un valor de η.",
        "reg_dl_sens": "⬇️ Sensibilidad CSV",
        "reg_dl_sens_png": "⬇️ Figura sensibilidad PNG",
        "reg_boot_header": "#### Intervalos de confianza bootstrap (95 %)",
        "reg_boot_chk": "Calcular IC bootstrap de pendiente e intercepto",
        "reg_boot_n": "Réplicas bootstrap",
        "reg_boot_spin": "Remuestreando pares (X, Y)...",
    },
    "en": {
        # Sidebar & Navigation
        "app_title": "## 🧠 Intelligent Systems",
        "app_subtitle": "PhD in Artificial Intelligence · Python Module",
        "lang_button": "🌐 Cambiar a Español",
        "nav_label": "Main navigation",
        "nav_home": "Home & Progress",
        "nav_study": "Study by Topic",
        "nav_exams": "Integrative Exams",
        "nav_labs": "Interactive Labs",
        "topic_selector": "### 📂 Topic Selector",
        "unit_label": "Unit",
        "subtopic_label": "Subtopic",
        "search_header": "### 🔍 Search Concept",
        "search_placeholder": "Search concept...",
        "search_none": "No matches found.",
        "search_hits": "{n} match(es):",
        "progress_caption": "Study progress: **{done}/{total}** ({pct}%)",
        "progress_options": "⚙️ Progress options",
        "reset_progress_btn": "🗑️ Reset saved progress",
        # Difficulty
        "diff_Básico": "Basic",
        "diff_Intermedio": "Intermediate",
        "diff_Avanzado": "Advanced",
        # Home & Progress
        "hero_badge_1": "PhD in Artificial Intelligence",
        "hero_badge_2": "Page 2 · 5 Units · 20 Subtopics",
        "hero_title": "🧠 Intelligent Systems — Interactive Platform",
        "hero_desc": (
            "Comprehensive module with formal theory, guided and proposed exercises, computational labs "
            "(including direct integration with <code>bayes_reasoning.py</code> and <code>cervical_stats</code>), "
            "and self-graded quizzes."
        ),
        "kpi_subtopics": "Subtopics studied",
        "kpi_exercises": "Proposed exercises",
        "kpi_quizzes": "Quizzes completed",
        "kpi_avg_grade": "Average grade (quizzes)",
        "grade_scale": "Scale 1.0–7.0",
        "global_progress": "Overall theoretical study progress",
        "curriculum_map": "## 📚 Curriculum Map — Thematic Areas (Page 2)",
        "unit_progress": "Unit progress",
        "topics_unit": "{done}/{total} topics",
        "diag_header": "## 📈 Assessment Performance Diagnostics by Unit",
        "diag_pass_line": "Pass threshold 60% (Grade 4.0)",
        "diag_xlabel": "Best average quiz score (%)",
        # Study by Topic
        "unit_prefix": "Unit {num} · {title}",
        "marked_studied": "✅ Marked as studied",
        "mark_studied": "⬜ Mark as studied",
        "tab_theory": "📘 Theory & Cases",
        "tab_lab": "🔬 Interactive Lab",
        "tab_exercises": "✏️ Exercises",
        "tab_quiz": "📝 Assessment Quiz",
        "learning_objectives": "#### 🎯 Subtopic Learning Outcomes",
        "key_formulas": "### 📐 Key Formulas & Expressions",
        "pseudocode": "### 💻 Pseudocode / Formal Structure",
        "case_study": "### 🏭 Applied Case Study",
        "topic_video_header": "### 🎬 Topic Explanatory Video",
        "topic_video_channel": "Channel: **{channel}**",
        "topic_video_duration": "Duration: **{duration}**",
        "topic_video_farall_badge": "⭐ Recommended channel (Dr. Andrés Farall · UBA)",
        "topic_video_open_yt": "🔗 Open video directly on YouTube",
        "topic_video_farall_link": "📺 Browse Dr. Andrés Farall's channel",
        "reg_videos_exp": "🎬 Supporting Videos from Dr. Andrés Farall's Channel (SLR, Random Forest & XGBoost)",
        "solved_exercises": "### 🟢 Step-by-Step Solved Exercises",
        "statement": "**Statement:** {text}",
        "view_steps": "View step-by-step derivation and answer",
        "final_answer": "**Final answer:** {text}",
        "python_code": "**Python verification code:**",
        "proposed_exercises": "### 🟠 Proposed Exercises (Active Learning)",
        "solved_chk": "Solved",
        "hint_n": "💡 Hint {n}",
        "view_solution": "🔓 View proposed solution",
        "quiz_subtopic_title": "📝 Assessment Quiz — {code} {title}",
        "content_lang_notice": "ℹ️ Course theory, exercises, and quiz bank text remain in their original Spanish syllabus language.",
        # Quiz Engine & Integrative Exams
        "quiz_best": "📊 Best recorded score: **{pct:.1f}%** (Grade **{grade:.2f}**) | Attempts: **{attempts}**",
        "quiz_not_taken": "You have not taken this quiz yet. Answer all questions to receive your grade and feedback.",
        "quiz_shuffle": "Shuffle order",
        "quiz_retry": "🔄 New attempt / Shuffle",
        "quiz_question_header": "**Question {idx} of {total}** · `{qtype}` · *(Subtopic {sub})*",
        "quiz_select_opt": "Select an option for question {idx}",
        "quiz_submit": "✅ Submit Quiz & View Feedback",
        "quiz_unanswered": "Unanswered questions: {missing}. Please complete all before submitting.",
        "quiz_correct_metric": "Correct answers",
        "quiz_pct_metric": "Achievement percentage",
        "quiz_grade_metric": "Estimated grade (1.0–7.0 scale)",
        "quiz_pass": "Passed",
        "quiz_fail": "Needs review",
        "quiz_msg_high": "Excellent conceptual and technical mastery on this assessment.",
        "quiz_msg_mid": "Passing level reached. Review missed questions to consolidate mastery.",
        "quiz_msg_low": "Review the theory and solved exercises before retaking the quiz.",
        "quiz_review_header": "### Detailed Answer Review",
        "quiz_correct_word": "Correct",
        "quiz_incorrect_word": "Incorrect",
        "quiz_expander": "{icon} Question {idx} ({sub}) — {status}",
        "quiz_your_answer": "- **Your answer:** {ans}",
        "quiz_right_answer": "- **Correct answer:** {ans}",
        "quiz_explanation": "**Technical explanation:** {exp}",
        "quiz_unit_breakdown": "### Performance by Thematic Unit",
        "col_unit": "Unit",
        "col_correct": "Correct",
        "col_score_pct": "Score (%)",
        "exams_title": "🎯 Integrative Exams & Comprehensive Mock Test",
        "exams_caption": (
            "Evaluate your overall understanding by thematic unit or take a comprehensive mock exam across all 5 units "
            "(graduate grading scale 1.0–7.0 with 60% pass threshold)."
        ),
        "exams_mode_label": "Select assessment type",
        "exams_mode_unit": "Assessment by Thematic Unit",
        "exams_mode_global": "Global Mock Exam (All Units)",
        "exams_unit_opt": "Unit {num}: {title} ({n} questions)",
        "exams_unit_select": "Unit to evaluate",
        "exams_unit_title": "Course Assessment — {label}",
        "exams_n_questions": "Number of questions in mock exam",
        "exams_global_title": "Intelligent Systems Global Mock Exam ({n} questions)",
        # Labs Hub
        "labs_title": "🔬 Intelligent Systems Interactive Labs",
        "labs_caption": (
            "Experiment live with core course algorithms, the `bayes_reasoning.py` engine, "
            "and the `cervical_stats` statistical module (SLR / GOR2 / GOR1)."
        ),
        "lab_tab_search": "🗺️ Graph Search (U2)",
        "lab_tab_meta": "⛰️ Metaheuristics HC/TS/GA (U2)",
        "lab_tab_bayes": "🧬 Bayesian Inference (U4)",
        "lab_tab_fuzzy": "🌫️ Mamdani Fuzzy Logic (U4)",
        "lab_tab_reg": "📈 Bivariate Regression: AI-EIV (Y=MX+C) vs SLR/GOR2/GOR1",
        "lab_tab_multi": "🩺 Multiple Cancer Equation (Full UCI)",
        # Lab 1: Search
        "search_lab_title": "🗺️ Graph Search Lab (Romania Map — Russell & Norvig)",
        "search_lab_caption": (
            "Compare uninformed (BFS, DFS, UCS) and informed strategies (Greedy, A* with straight-line distance heuristic $h_{SLD}$)."
        ),
        "search_start": "Origin city",
        "search_goal": "Goal city",
        "search_algos": "Algorithms to compare",
        "search_bucharest_note": "Note: the classic $h_{SLD}$ heuristic is tabulated toward **Bucharest**. For other goals, Greedy and A* run with $h=0$.",
        "search_select_one": "Select at least one algorithm to run the simulation.",
        "col_algo": "Algorithm",
        "col_cost": "Total cost (km)",
        "col_steps": "Steps",
        "col_expanded": "Expanded nodes",
        "col_frontier": "Max frontier",
        "col_path": "Path found",
        "search_plot_cost": "Cost (km)",
        "search_plot_cost_y": "Path cost (km)",
        "search_plot_title": "Comparison: {start} → {goal}",
        "search_trace_header": "**Exact expansion order by algorithm:**",
        "search_trace_exp": "{algo} — {nodes} nodes | {cost} km",
        # Lab 2: Metaheuristics
        "meta_lab_title": "⛰️ Stochastic & Population-Based Search Lab (HC vs. Tabu Search vs. GA)",
        "meta_lab_caption": (
            "Maximization of a non-convex multimodal function $f(x) = \\sin(3x) + 0.55\\cos(7x) - 0.08(x-1.15)^2 + 1.5$ on $[-4, 4]$."
        ),
        "meta_x0": "Initial point x₀ (HC & TS)",
        "meta_tenure": "Tabu tenure",
        "meta_pop": "GA population",
        "meta_mut": "GA mutation rate",
        "meta_global_ref": "Ref. global optimum",
        "meta_ga_name": "Genetic Algorithm",
        "meta_start_lbl": "Start x₀",
        "meta_hc_lbl": "HC final",
        "meta_ts_lbl": "Tabu best",
        "meta_ga_lbl": "GA best",
        "meta_landscape_title": "Multimodal Landscape & Optima Found",
        "meta_ga_best": "GA Best fitness",
        "meta_ga_mean": "GA Mean fitness",
        "meta_global_opt": "Global optimum",
        "meta_gen": "Generation",
        "meta_fit_y": "Fitness f(x)",
        "meta_conv_title": "Genetic Algorithm Convergence Curve",
        # Lab 3: Bayes
        "bayes_lab_title": "🧬 Bayesian Reasoning Lab (Integrated with `bayes_reasoning.py`)",
        "bayes_lab_caption": (
            "Runs the project's `calcular_vpp_bayes` engine in real time to explore the base-rate fallacy, "
            "natural frequencies, and comparison between two clinical scenarios."
        ),
        "bayes_preset": "Load preset case in Scenario 1",
        "bayes_s1": "#### Scenario 1 (Primary)",
        "bayes_s2": "#### Scenario 2 (Comparison)",
        "bayes_prev1": "Prevalence P(C) [%]",
        "bayes_sens1": "Sensitivity P(+|C) [%]",
        "bayes_esp1": "Specificity P(-|¬C) [%]",
        "bayes_cohort": "Cohort (people)",
        "bayes_prev2": "Prevalence P(C) [%] (Scen. 2)",
        "bayes_sens2": "Sensitivity P(+|C) [%] (Scen. 2)",
        "bayes_esp2": "Specificity P(-|¬C) [%] (Scen. 2)",
        "bayes_vpp1": "PPV Scenario 1 P(C|+)",
        "bayes_vpn1": "NPV Scenario 1 P(¬C|-)",
        "bayes_vpp2": "PPV Scenario 2 P(C|+)",
        "bayes_tp_fp": "True vs. False (+)",
        "bayes_curve_lbl": "PPV(P(C)) Curve",
        "bayes_s1_lbl": "Scenario 1",
        "bayes_s2_lbl": "Scenario 2",
        "bayes_xlabel": "Prior prevalence P(C) [%]",
        "bayes_ylabel": "Positive Predictive Value P(C|+) [%]",
        "bayes_title1": "PPV Sensitivity to Base Rate",
        "bayes_tp_bar": "True Positives (Diseased)",
        "bayes_fp_bar": "False Positives (Healthy)",
        "bayes_bar_y": "People with positive alert",
        "bayes_title2": "Composition of Positive Alerts (N = {n:,})",
        # Lab 4: Fuzzy Logic
        "fuzzy_lab_title": "🌫️ Mamdani Fuzzy Logic Lab (Smart Thermal Control)",
        "fuzzy_lab_caption": (
            "Observe the 4 stages of fuzzy inference: Fuzzification → Rule Evaluation (MIN/MAX) → Aggregation → Centroid Defuzzification."
        ),
        "fuzzy_temp": "Ambient temperature [°C]",
        "fuzzy_hum": "Relative humidity [%]",
        "fuzzy_m_temp": "Input temperature",
        "fuzzy_m_hum": "Input humidity",
        "fuzzy_m_pow": "Fan Power (Centroid)",
        "fuzzy_step1": "**1. Membership Degrees (Fuzzification):**",
        "fuzzy_col_set": "Fuzzy set",
        "fuzzy_col_deg": "Degree μ(x)",
        "fuzzy_step2": "**2. Rule Firing Strength:**",
        "fuzzy_col_rule": "Rule",
        "fuzzy_col_alpha": "Activation α",
        "fuzzy_low": "Low Power",
        "fuzzy_med": "Medium Power",
        "fuzzy_high": "High Power",
        "fuzzy_agg": "Aggregated Set",
        "fuzzy_centroid": "Centroid = {val:.2f}%",
        "fuzzy_xlabel": "Fan Power [%]",
        "fuzzy_ylabel": "Membership degree μ",
        "fuzzy_plot_title": "Mamdani Aggregation & Centroid Defuzzification",
        # Lab 5: Measurement-Error Regression
        "reg_title": "📈 Measurement-Error Regression Lab (SLR / GOR2 / GOR1)",
        "reg_caption": (
            "Compares Ordinary Least Squares (SLR), Conventional General Orthogonal Regression (GOR2 / Deming), and "
            "modified GOR by Das et al. (2018, BSSA) when both X and Y have measurement error. Scenario: manual vs. "
            "automatically segmented cervical nuclear area (µm²)."
        ),
        "reg_math_exp": "📐 Mathematical background",
        "reg_math_slr": "**SLR:** ordinary least-squares regression of $Y$ on $X$ (assumes error-free $X$).",
        "reg_math_gor2": "**GOR2** with $\\eta = \\sigma_y^2/\\sigma_x^2$:",
        "reg_math_gor1": "**GOR1 (Das et al., 2018):** weighted orthogonal projection of $X$ onto the GOR2 line, then SLR $x_i = aX_i + b$:",
        "reg_math_info": (
            "All three lines pass through $(\\bar X, \\bar Y)$ and the GOR1 slope always lies between SLR and GOR2. "
            "SLR minimizes in-sample RMSE by construction; GOR2 best recovers the structural slope when $\\eta$ is "
            "correctly specified; GOR1 is a compromise with lower RMSE than GOR2 and less slope bias than SLR."
        ),
        "reg_source_label": "Data source",
        "reg_src_synth": "Synthetic data (SLR/GOR2/GOR1)",
        "reg_src_ai_eiv": "🤖 New AI Method: AI-EIV (Y = MX + C)",
        "reg_src_uci_shap": "Archive UCI bivariate (SHAP)",
        "reg_src_uci_rf": "Archive UCI bivariate (Random Forest)",
        "reg_src_uci_rf_gor1": "Archive UCI (Hybrid RF ≈ GOR1)",
        "reg_src_csv": "Upload bivariate CSV (1 X, 1 Y)",
        "ai_math_exp": "🤖 Independent AI Method Formulation: AI-EIV (Y = M_AI·X + C_AI)",
        "ai_math_intro": (
            "**Direct fulfillment of the assignment:** `AI-EIV` is a **100% independent 4th method** (it does not use the closed-form equations of SLR, GOR2, or GOR1) "
            "that learns $(M_{\\text{AI}}, C_{\\text{AI}})$ directly to produce an explicit equation **$Y = M_{\\text{AI}} X + C_{\\text{AI}}$**."
        ),
        "ai_math_steps": (
            "1. **Robust standardization (Median / MAD):** guarantees scale invariance and outlier resilience.\n"
            "2. **Redescending orthogonal loss (Cauchy-EIV):** unlike $L_2$ squared error in SLR/GOR2/GOR1 (0% breakdown point), "
            "the non-convex Cauchy loss automatically rejects high-leverage outliers in both $X$ and $Y$:\n"
            "3. **AI Optimization + internal CV:** **Differential Evolution (population metaheuristic) + Adam refinement** (or **Linear Neural Network + Adam**) "
            "globally searches the non-convex surface and selects $(\\hat{\\eta}_{\\text{AI}}, c \\equiv \\delta, \\gamma)$ via internal CV without guessing $\\eta$."
        ),
        "ai_scenario_label": "Test scenario (1 continuous X, 1 continuous Y)",
        "ai_optimizer_label": "AI optimization engine",
        "ai_opt_de": "Differential Evolution + Adam Refinement (recommended)",
        "ai_opt_adam": "Linear Neural Network (1 neuron Y = WX + b) + Adam",
        "ai_outlier_slider": "Outlier fraction in X and Y (%)",
        "ai_eq_box_title": "##### 📐 Comparison of All 4 Equations $Y = MX + C$",
        "ai_mc_header": "#### 📊 Monte Carlo Benchmark (Statistical Proof of Superiority over SLR, GOR2 & GOR1)",
        "ai_mc_reps": "Monte Carlo replicates per scenario",
        "ai_mc_btn": "🚀 Run Monte Carlo Benchmark (4 scenarios)",
        "ai_mc_spin": "Running Monte Carlo replicates across all 4 scenarios...",
        "ai_mc_wins_title": "**AI-EIV win rates (%) on `RMSE_true_line` and p-values (exact sign test)**",
        "ai_csv_toggle": "🤖 Include independent AI equation (AI-EIV: Y = MX + C) on CSV",
        "multi_title": "🩺 Multiple Cervical Cancer Prediction Equation (All Variables X₁…Xₚ → Y)",
        "multi_caption": (
            "Directly addresses the multivariate problem in `risk_factors_cervical_cancer.csv` (many X variables and one binary cancer target Y): "
            "builds an explicit multiple equation using all clinical predictors without leakage and compares it against Random Forest and GBDT."
        ),
        "multi_target": "Cancer target variable (Y)",
        "multi_feat_mode_label": "Number of predictor variables (X)",
        "multi_mode_all": "All variables (full p)",
        "multi_mode_one": "Only 1 variable (X₁)",
        "multi_mode_two": "Only 2 variables (X₁, X₂)",
        "multi_mode_custom": "Custom selection (k variables)",
        "multi_pick_x1": "Predictor variable X₁",
        "multi_pick_x2": "Predictor variable X₂",
        "multi_pick_multi": "Select predictor variables (1 or more)",
        "multi_need_one": "Select at least 1 predictor variable to fit the models.",
        "multi_diff_vars": "Please select two different variables for X₁ and X₂.",
        "multi_drop_miss": "Drop columns with >90% missing values (STDs: Time since...)",
        "multi_l2": "L2 Regularization (λ)",
        "multi_balanced": "Balance class weights (recommended for ~6.4% imbalance)",
        "multi_thresh": "Clinical decision threshold",
        "multi_eq_header": "#### 📐 Explicit Multiple Cancer Prediction Equation",
        "multi_eq_topk": "Show Top-k variables in summary equation",
        "multi_eq_std_chk": "Show equation in standardized variables (z-score)",
        "multi_eq_full_exp": "📄 View full multiple equation (all variables)",
        "multi_comp_header": "#### 📊 Multivariate Comparison: Multiple Equation (L2) vs Random Forest vs GBDT",
        "multi_coef_header": "#### 🔍 Coefficients βⱼ and Odds Ratios (e^βⱼ) by Risk Factor",
        "multi_calc_header": "#### 🧮 Multivariate Clinical Risk Calculator (Single Patient)",
        "multi_calc_prob": "Estimated Probability P(Y=1 | X)",
        "multi_calc_logit": "Linear Predictor (logit)",
        "multi_calc_class": "Classification (active threshold)",
        "multi_calc_pos": "⚠️ Elevated Risk (Positive)",
        "multi_calc_neg": "✅ Low Risk (Negative)",
        "multi_vs_gor_header": "#### ⚖️ Head-to-Head Comparison with SLR, GOR2, GOR1 & AI-EIV (Which Is Best & Why?)",
        "multi_vs_gor_xcol": "Single X variable for SLR / GOR2 / GOR1 / AI-EIV",
        "multi_vs_gor_eta": "Assumed η for GOR1 / GOR2",
        "multi_vs_gor_dl_csv": "⬇️ Full Comparison Table CSV",
        "multi_vs_gor_dl_md": "⬇️ Justification Report (.md)",
        "multi_vs_gor_dl_png": "⬇️ Comparison Chart PNG (300 DPI)",
        "multi_trends_header": "##### 📈 Trend Curves of Each Model (SLR, GOR2, GOR1, AI-EIV, Multiple Eq., RF & GBDT)",
        "multi_trends_dl_png": "⬇️ Trend Curves PNG (300 DPI)",
        "multi_math_proof_exp": "📐 Mathematical Proof & Step-by-Step Substitution (Live Numerical Example)",
        "multi_math_step1": (
            "**1. Derivation from odds and logit to valid probability $P(Y=1 \\mid \\mathbf{X}) \\in (0, 1)$:**  \n"
            "Unlike an unbounded line $Y = MX + C \\in (-\\infty, +\\infty)$, the logistic equation equates the log-odds to the linear predictor $z$ and solves for $P$:"
        ),
        "multi_math_step2": (
            "**2. L2-regularized estimation and exact un-standardization back to original units:**  \n"
            "Coefficients are fitted on standardized predictors $Z_j = (X_j - \\mu_j)/s_j$ with penalty $\\lambda = {lam:g}$, then substituted back to original clinical units:"
        ),
        "multi_math_step3": (
            "**3. Live step-by-step numerical substitution (using the current calculator patient):**  \n"
            "Plugging the current patient's values into the fitted equation ({n_vars} variable(s)):"
        ),
        "multi_math_step4": (
            "**4. Odds Ratio ($e^{{\\beta_j}}$) interpretation & monotone invariance proof vs. SLR / GOR1 / GOR2:**  \n"
            "Increasing $X_j$ by $+1$ unit multiplies the odds by $e^{{\\beta_j}}$ "
            "(for **{top_feat}**: $\\beta = {top_b:+.4f} \\implies \\text{{OR}} = e^{{{top_b:.4f}}} = \\mathbf{{{top_or:.3f}}}$).  \n"
            "Meanwhile, any two single-variable lines with the same slope sign (`SLR`, `GOR1`, `GOR2`) produce the exact same patient ranking ($M_1 X_i + C_1 > M_1 X_k + C_1 \\iff X_i > X_k$), "
            "tying at `CV_ROC_AUC = {slr_auc:.4f}`, whereas AI models reach **`{best_auc:.4f}`** (`{best_m}`)."
        ),
        "reg_shap_chk": "Include SHAP model (GBRT + exact TreeSHAP)",
        "reg_rf_chk": "Include Random Forest (RF) model",
        "reg_uci_pair_preset": "Suggested question pair (Top-5 global SHAP attribution)",
        "reg_uci_rf_pair_preset": "Suggested question pair (Top-5 global Random Forest / Gini importance)",
        "reg_uci_custom_pair": "Manually pick any pair from the UCI CSV",
        "reg_uci_global_exp": "📊 Global TreeSHAP Attribution on UCI (Figure 8A reference — Biopsy)",
        "reg_uci_global_caption": (
            "Log-odds GBDT model (stratified 75/25 split before train-only median imputation). "
            "Test ROC-AUC: **{auc:.4f}** · TreeSHAP efficiency error: **{err:.2e}**"
        ),
        "reg_uci_rf_global_exp": "🌲 Global Random Forest Importance (Gini) on UCI (Figure 8B reference — Biopsy)",
        "reg_uci_rf_global_caption": (
            "Random Forest classifier (stratified 75/25 split before train-only median imputation). "
            "Test Random Forest ROC-AUC: **{rf_auc:.4f}**"
        ),
        "reg_shap_slope_metric": "SHAP Eff. Slope",
        "reg_rf_slope_metric": "RF Eff. Slope",
        "reg_shap_delta": "mean|φ| = {val:.4f}",
        "reg_best_cv": " Lowest 5-fold CV RMSE: **{best}**.",
        "reg_latex_caption_shap": "Comparison of SLR, GOR2, GOR1, and SHAP ($\\eta={eta:g}$).",
        "reg_latex_caption_rf": "Comparison of SLR, GOR2, GOR1, and Random Forest ($\\eta={eta:g}$).",
        "reg_params_shap_exp": "⚙️ SHAP Model Parameters (GBRT — Regression & CV)",
        "reg_params_rf_exp": "⚙️ Random Forest Model Parameters (RF — Regression & CV)",
        "reg_params_global_shap": "**Global SHAP Classifier Parameters (Log-odds GBDT → Biopsy)**",
        "reg_params_global_rf": "**Global Random Forest Classifier Parameters (Gini → Biopsy)**",
        "reg_p_nest": "Number of trees (n_estimators)",
        "reg_p_lr": "Learning rate (learning_rate)",
        "reg_p_depth": "Max tree depth (max_depth)",
        "reg_p_leaf": "Min samples per leaf (min_samples_leaf)",
        "reg_p_l2": "L2 regularization (l2_reg λ)",
        "reg_p_cv": "Cross-validation folds (cv_folds)",
        "reg_p_seed": "Random seed (seed)",
        "reg_p_test_size": "Test split ratio (test_size)",
        "reg_p_max_feat": "Feature subsampling (max_features)",
        "reg_p_active_summary": "📋 **Active configuration:** {summary}",
        "reg_rf_gor1_math_exp": "📐 Mathematical Formulation & Step-by-Step Decomposition of RF-GOR1 (Y = mx + c)",
        "reg_rf_gor1_math_intro": (
            "**Goal:** approximate Random Forest to the modified General Orthogonal Regression **GOR1 (Das et al., 2018)** "
            "to mitigate attenuation bias under measurement error in $X$, reduce RF out-of-sample overfitting, "
            "and express the predictor explicitly in **$Y = mx + c$ form plus an orthogonal non-linear correction**."
        ),
        "reg_rf_gor1_step1": (
            "**Step 1 — Weighted orthogonal projection & GOR1 line (Das et al., 2018):**  \n"
            "Starting from the conventional orthogonal line **GOR2** ($\\beta_0, \\beta_1$) and error-variance ratio $\\eta = \\sigma_y^2 / \\sigma_x^2$, "
            "each observation $X_i$ is projected onto GOR2 to obtain the de-attenuated coordinate $x_i$, then bridged linearly via $x_i = a X_i + b$:"
        ),
        "reg_rf_gor1_step2": (
            "**Step 2 — De-attenuated Random Forest & convex coupling with GOR1:**  \n"
            "Fit the Random Forest $\\hat{f}_{\\text{RF}}^{\\star}(x) = \\frac{1}{B}\\sum_{k=1}^{B} T_k(x)$ on the projected pairs $(x_i, Y_i)$ "
            "(instead of noisy $X_i$) and combine it convexly with GOR1 using structural weight $\\alpha \\in [0, 1]$:"
        ),
        "reg_rf_gor1_step3": (
            "**Step 3 — Orthogonal decomposition of $\\hat{f}_{\\text{RF}}^{\\star}(aX + b)$ into line + non-linear residual:**  \n"
            "Let $y_{\\text{RF}}(X) = \\hat{f}_{\\text{RF}}^{\\star}(aX + b)$. Extract its exact OLS linear trend on $X$ "
            "($m_{\\text{RF},X}, c_{\\text{RF},X}$) and express it on the bridge coordinate $x = aX + b$ "
            "($m_{\\text{RF}}^{\\star} = m_{\\text{RF},X}/a$, $c_{\\text{RF}}^{\\star} = c_{\\text{RF},X} - m_{\\text{RF}}^{\\star}b$), "
            "splitting linear trend and pure non-linear deviation $\\delta_{\\text{RF}}^{\\star}$:"
        ),
        "reg_rf_gor1_step3_ortho": (
            "By $L_2$ least-squares optimality, the non-linear residual $\\delta_{\\text{RF}}^{\\star}$ satisfies exact "
            "**zero mean** and **orthogonality (zero covariance) with $X$**:"
        ),
        "reg_rf_gor1_step4": (
            "**Step 4 — Algebraic substitution & grouping into $Y = mx + c$:**  \n"
            "Substituting Step 3 into Step 2 and grouping the **$X$-terms** (slope $m$), the **constant terms** (intercept $c$), "
            "and the **non-linear correction**:"
        ),
        "reg_rf_gor1_step4_final": (
            "Yielding the **exact $Y = mx + c$ decomposition** with closed-form coefficients:"
        ),
        "reg_rf_gor1_glossary": (
            "**Symbol glossary:**\n\n"
            "| Symbol | Meaning |\n"
            "|---|---|\n"
            "| $X,\\; Y$ | Observed variables with measurement error ($\\eta = \\sigma_y^2/\\sigma_x^2$). |\n"
            "| $x_i = aX_i + b$ | GOR1 de-attenuated coordinate and its linear bridge from observed $X$. |\n"
            "| $m_{\\text{GOR1}},\\; c_{\\text{GOR1}}$ | GOR1 slope and intercept ($\\beta_1 a$ and $\\beta_1 b + \\beta_0$). |\n"
            "| $\\hat{f}_{\\text{RF}}^{\\star}(x)$ | Random Forest fitted on $(x_i, Y_i)$ (de-attenuated axis). |\n"
            "| $m_{\\text{RF}}^{\\star},\\; c_{\\text{RF}}^{\\star}$ | Linear trend slope and intercept of the forest on $x = aX + b$. |\n"
            "| $\\delta_{\\text{RF}}^{\\star}(aX+b)$ | Pure non-linear deviation of the forest (mean $0$, covariance $0$ with $X$). |\n"
            "| $\\alpha \\in [0, 1]$ | Structural weight: $\\alpha=0$ (pure projected RF), $0<\\alpha<1$ (hybrid), $\\alpha=1$ (exact GOR1). |"
        ),
        "reg_rf_gor1_math_note": (
            "**Boundary regimes:** when $\\alpha = 0$, this yields **pure RF on the GOR1-projected axis**; "
            "when $0 < \\alpha < 1$, it gives the **adapted line $Y = m_{\\text{RF-GOR1}}X + c_{\\text{RF-GOR1}}$ plus the attenuated non-linear term $(1-\\alpha)\\delta_{\\text{RF}}^{\\star}$**; "
            "when $\\alpha = 1$, $(1-\\alpha)\\delta = 0$, $m = m_{\\text{GOR1}}$, $c = c_{\\text{GOR1}}$, and it **converges identically to GOR1** ($\\text{RMSE}_{\\text{vs GOR1}} = 0$)."
        ),
        "reg_rf_gor1_params_exp": "⚙️ RF Approximated to GOR1 Parameters (RF-GOR1)",
        "reg_p_alpha": "GOR1 approximation weight (α)",
        "reg_rf_gor1_metric": "RF-GOR1 Eff. Slope",
        "reg_rf_gor1_delta": "ΔGOR1 = {val:+.4f}",
        "reg_rf_gor1_eq_box": (
            "**Composite formula on observed $X$:** "
            "$\\hat{{Y}}_{{\\text{{RF-GOR1}}}}(X) = {w_rf:.2f}\\,\\hat{{f}}_{{\\text{{RF}}}}^{{\\star}}({a:.4f}X {b:+.4f}) + "
            "{alpha:.2f}\\,({b1:.4f}X {b0:+.4f})$  \n"
            "**Adapted $Y = mx + c$ formula:** $\\hat{{Y}} = {eb1:.4f}X {eb0:+.4f}$ "
            "· **Linear fidelity $R^2$:** `{fid:.4f}` (RMSE vs full model: `{lin_rmse:.4f}`) "
            "· **$L_2$ distance to GOR1 (`RMSE_vs_GOR1`):** `{dist:.4f}` (vs. `{dist_rf:.4f}` for standard RF)"
        ),
        "reg_rf_gor1_mxc_title": "##### 📐 Adapted $Y = mx + c$ Formula for RF-GOR1 & Interactive Evaluator",
        "reg_rf_gor1_mxc_deriv": (
            "- **Slope $m$:** $m = {w_rf:.2f}\\cdot({m_rf:.4f}\\cdot{a:.4f}) + {alpha:.2f}\\cdot({m_g1:.4f}) = \\mathbf{{{m:.4f}}}$  \n"
            "- **Intercept $c$:** $c = {w_rf:.2f}\\cdot({m_rf:.4f}\\cdot({b:.4f}) {c_rf:+.4f}) + {alpha:.2f}\\cdot({c_g1:.4f}) = \\mathbf{{{c:.4f}}}$  \n"
            "- **Closed-form line:** `{formula}`"
        ),
        "reg_rf_gor1_calc_x": "Test X value in Y = mx + c",
        "reg_rf_gor1_calc_lin": "Linear Y (mX + c)",
        "reg_rf_gor1_calc_nl": "Non-linear term (1−α)·δ",
        "reg_rf_gor1_calc_full": "Full RF-GOR1 Y",
        "reg_rf_gor1_calc_gor1": "GOR1 Reference",
        "reg_rf_gor1_interp_exp": "💡 Practical Interpretation of the Decomposition (with Your Current Data)",
        "reg_rf_gor1_interp_body": (
            "**In one sentence:** the `RF-GOR1` prediction splits into **two orthogonal parts that never interfere with each other**: "
            "(1) a **de-attenuated global line** $Y = {m:.4f}X {c:+.4f}$ and "
            "(2) a **local non-linear adjustment** ${w_rf:.2f}\\,\\delta_{{\\text{{RF}}}}^{{\\star}}({a:.4f}X {b:+.4f})$ "
            "that adds localized curvature without shifting the mean or tilting the global slope.\n\n"
            "1. **What the bridge $x_i = {a:.4f}X {b:+.4f}$ does:** it filters measurement error first by projecting $X$ onto GOR1's de-attenuated axis before training the trees, preventing Random Forest from flattening the slope or memorizing noise.\n"
            "2. **Reading the slope ($m = {m:.4f}$):** each +1 unit increase in **{x_col}** shifts expected **{y_col}** by **{m:+.4f}** units "
            "(vs. GOR1 = `{m_g1:.4f}`, SLR = `{m_slr:.4f}`, and standard RF = `{m_rf:.4f}`), with stiffness dial **$\\alpha = {alpha:.2f}$** ({alpha_regime}).\n"
            "3. **Reading the intercept ($c = {c:.4f}$):** when **{x_col} = 0**, the baseline estimate of **{y_col}** is **`{c:.4f}`**.\n"
            "4. **Why $\\delta_{{\\text{{RF}}}}^{{\\star}}$ is orthogonal ($\\overline{{\\delta}}=0$, $\\operatorname{{Cov}}(X,\\delta)=0$):** "
            "local upward and downward tree steps cancel out on average (no bias on $c$) and do not tilt the global trend (no bias on $m$), "
            "so 100% of the global linear relationship stays inside $Y = mx + c$.\n"
            "5. **Linear vs. non-linear share:** the closed-form line $Y = {m:.4f}X {c:+.4f}$ explains **{fid_pct:.2f}%** of the full model's variance "
            "(`Linear Fidelity R² = {fid:.4f}`, `RMSE = {lin_rmse:.4f}`). {linearity_note} "
            "In cross-validation, `RF-GOR1` achieves `CV_RMSE = {cv_rfg1:.4f}` vs. `{cv_rf:.4f}` for standard RF."
        ),
        "reg_rf_gor1_regime_0": "pure projected RF: maximum non-linear flexibility",
        "reg_rf_gor1_regime_1": "exact convergence to GOR1: zero non-linear residual",
        "reg_rf_gor1_regime_mid": "hybrid balance between forest flexibility and GOR1 stability",
        "reg_rf_gor1_lin_high": "This shows the relationship between these two variables is **nearly linear**, so regularizing RF toward GOR1 prevents unnecessary tree steps.",
        "reg_rf_gor1_lin_mod": "This indicates a **meaningful non-linear contribution** from the trees complementing GOR1's global linear trend.",
        "reg_latex_caption_rf_gor1": "Mathematical approximation RF-GOR1 vs SLR, GOR2, GOR1, and RF ($\\eta={eta:g}$).",
        "reg_uci_missing_err": "UCI dataset file not found at `{path}`.",
        "reg_xlabel_default": "Manual nuclear area X (µm²)",
        "reg_ylabel_default": "Auto-segmented nuclear area Y (µm²)",
        "reg_n": "Sample size n",
        "reg_seed": "Random seed",
        "reg_true_slope": "True slope",
        "reg_true_intercept": "True intercept (µm²)",
        "reg_sx": "σ_x manual error (µm²)",
        "reg_sy": "σ_y automatic error (µm²)",
        "reg_true_eta": "True simulation η = σ²_y / σ²_x = **{val:.3f}**",
        "reg_view_data": "🔎 View generated data",
        "reg_dl_synth": "⬇️ Download synthetic CSV",
        "reg_upload": "CSV with two continuous variables",
        "reg_upload_info": "Upload a CSV with at least two numeric columns (e.g., manual area and automated area).",
        "reg_read_err": "Could not read CSV: {err}",
        "reg_two_cols_err": "The CSV must contain at least two numeric columns.",
        "reg_xcol": "Column X (horizontal axis)",
        "reg_ycol": "Column Y (vertical axis)",
        "reg_diff_cols": "Please select different columns for X and Y.",
        "reg_valid_pairs": "Valid pairs: **{valid}** · dropped rows: **{dropped}**",
        "reg_eta_input": "Assumed η = σ²_y / σ²_x",
        "reg_sens_etas": "η values for sensitivity analysis",
        "reg_fit_err": "Could not fit models: {err}",
        "reg_slope_metric": "{name} Slope",
        "reg_bias_delta": "bias {val:+.4f}",
        "reg_table_header": "**Comparison table (η = {eta:g})**",
        "reg_best_rmse": "Lowest RMSE on observed X: **{best}**.",
        "reg_best_true": " Best true-line recovery: **{best}**.",
        "reg_latex_caption": "Comparison of SLR, GOR2, and GOR1 ($\\eta={eta:g}$).",
        "reg_dl_csv": "⬇️ CSV Table",
        "reg_dl_tex": "⬇️ LaTeX Table",
        "reg_dl_png": "⬇️ PNG Figure (300 DPI)",
        "reg_dl_analysis_md": "⬇️ Comparative Analysis (.md)",
        "reg_analysis_header": "#### 📊 Comparative Analysis by Model",
        "reg_analysis_matrix_title": "**Criteria Summary Matrix**",
        "reg_analysis_strengths": "**Strengths:**",
        "reg_analysis_limitations": "**Limitations:**",
        "reg_analysis_when": "**When to use:**",
        "reg_sens_header": "#### Sensitivity analysis to η",
        "reg_sens_select": "Select at least one η value.",
        "reg_dl_sens": "⬇️ Sensitivity CSV",
        "reg_dl_sens_png": "⬇️ Sensitivity PNG Figure",
        "reg_boot_header": "#### Bootstrap 95% confidence intervals",
        "reg_boot_chk": "Compute bootstrap CI for slope and intercept",
        "reg_boot_n": "Bootstrap replicates",
        "reg_boot_spin": "Resampling (X, Y) pairs...",
    },
}


def t(key: str, lang: str = "es", **kwargs: Any) -> str:
    """Devuelve el texto traducido para ``key`` en ``lang`` (por defecto español)."""
    table = TRANSLATIONS.get(lang, TRANSLATIONS["es"])
    text = table.get(key, TRANSLATIONS["es"].get(key, key))
    return text.format(**kwargs) if kwargs else text


def unit_title(unit_id: str, fallback: str, lang: str = "es") -> str:
    """Devuelve el título de una unidad en el idioma activo."""
    if lang == "en":
        return UNIT_TITLES_EN.get(unit_id, fallback)
    return fallback
