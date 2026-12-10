"""Unidad 1: Inteligencia Artificial (Subtemas 1.a y 1.b)."""

from __future__ import annotations

from ..models import ProposedExercise, Question, SolvedExercise, Subtopic, Unit

UNIT_1 = Unit(
    id="U1",
    number=1,
    title="Inteligencia Artificial",
    description=(
        "Fundamentos formales de los agentes inteligentes, su racionalidad y arquitectura "
        "en distintos entornos, junto con el análisis crítico de las implicancias éticas, "
        "legales y sociales de los sistemas inteligentes contemporáneos."
    ),
    subtopics=[
        # ------------------------------------------------------------------
        # 1.a Conceptos de agentes inteligentes
        # ------------------------------------------------------------------
        Subtopic(
            id="1.a",
            code="1.a",
            title="Conceptos de agentes inteligentes",
            summary=(
                "Formalización del concepto de agente, racionalidad esperada, especificación "
                "PEAS, taxonomía de entornos y arquitecturas fundamentales de agentes."
            ),
            learning_objectives=[
                "Formalizar la función de agente como mapeo de historiales perceptivos a acciones.",
                "Distinguir racionalidad ideal de omnisciencia y modelar la medida de desempeño.",
                "Caracterizar problemas reales mediante el marco PEAS y las propiedades del entorno.",
                "Seleccionar la arquitectura de agente adecuada (reactivo, con modelo, metas, utilidad o aprendizaje).",
            ],
            theory_markdown="""
### 1. Definición Formal de Agente
En el paradigma moderno de Inteligencia Artificial (Russell & Norvig, 2022), un **agente** es cualquier entidad que percibe su entorno mediante **sensores** y actúa sobre él mediante **actuadores**. Matemáticamente, el comportamiento externo del agente se describe mediante la **función de agente**, que mapea cualquier secuencia perceptiva histórica $P^*$ en una acción $a \in \mathcal{A}$:

$$f : P^* \\to \\mathcal{A}$$

Internamente, dicha función se implementa mediante un **programa de agente** que se ejecuta sobre una **arquitectura física o computacional**: $\\text{Agente} = \\text{Arquitectura} + \\text{Programa}$.

### 2. Racionalidad y Medida de Desempeño
Un **agente racional** selecciona, para cada secuencia perceptiva posible, la acción que maximiza el valor esperado de su **medida de desempeño** $U$, dada la evidencia provista por la secuencia de percepciones y su conocimiento previo del entorno:

$$a^* = \\arg\\max_{a \\in \\mathcal{A}} \\mathbb{E}[U \\mid P^*, a, K]$$

Es crucial diferenciar **racionalidad** de **omnisciencia** y **perfección**:
- Un agente omnisciente conoce el resultado real futuro de sus acciones (inalcanzable en entornos reales).
- La racionalidad maximiza el desempeño *esperado*, lo que justifica la **recopilación de información** (exploración) y el **aprendizaje** autónomo para compensar la incertidumbre inicial.

### 3. Especificación de Entornos de Tarea (PEAS)
Antes de diseñar un agente, el ingeniero debe especificar el entorno de tarea mediante **PEAS**:
- **P (Performance / Desempeño):** criterios objetivos de éxito del sistema.
- **E (Environment / Entorno):** contexto físico, digital o social donde opera.
- **A (Actuators / Actuadores):** mecanismos de intervención sobre el entorno.
- **S (Sensors / Sensores):** canales de entrada de percepciones.

### 4. Propiedades del Entorno de Tarea
| Dimensión | Extremo Simple | Extremo Complejo | Impacto en el Diseño |
| :--- | :--- | :--- | :--- |
| **Observabilidad** | Totalmente observable | Parcialmente observable | Requiere estado interno (creencias) |
| **Agentes** | Monoagente | Multiagente (cooperativo/competitivo) | Teoría de juegos, comunicación, adversarios |
| **Determinismo** | Determinista | Estocástico | Modelos probabilísticos y toma de decisiones bajo riesgo |
| **Dinámica temporal** | Episódico | Secuencial | Decisiones actuales afectan estados futuros |
| **Estabilidad** | Estático | Dinámico | Restricciones de tiempo real (deliberación acotada) |
| **Espacio de estados** | Discreto | Continuo | Aproximación de funciones, control continuo |
| **Conocimiento** | Conocido | Desconocido | Requiere aprendizaje por refuerzo / exploración |

### 5. Taxonomía de Arquitecturas de Agentes
1. **Reactivo simple:** selecciona acciones solo con la percepción actual (`regla condición-acción`). Falla en entornos parcialmente observables.
2. **Basado en modelos:** mantiene un estado interno actualizado mediante un modelo de transición $P(s_{t+1} \mid s_t, a_t)$ y un modelo sensorial $P(o_t \mid s_t)$.
3. **Basado en metas:** incorpora información explícita de objetivos y emplea búsqueda o planificación para encontrar secuencias de acciones hacia la meta.
4. **Basado en utilidad:** evalúa una función de utilidad real $U(s) \in \mathbb{R}$ para resolver compromisos entre metas en conflicto o incertidumbre (maximización de utilidad esperada).
5. **Agente que aprende:** integra elemento de aprendizaje, elemento de actuación, crítica y generador de problemas para mejorar su desempeño con la experiencia.
""",
            key_formulas=[
                {
                    "name": "Función de Agente",
                    "latex": r"f : P^* \longrightarrow \mathcal{A}",
                    "description": "Mapea el historial completo de percepciones en una acción ejecutable.",
                },
                {
                    "name": "Principio de Máxima Utilidad Esperada (MEU)",
                    "latex": r"a^* = \arg\max_{a \in \mathcal{A}} \sum_{s'} P(s' \mid s, a)\, U(s')",
                    "description": "Criterio normativo para agentes racionales basados en utilidad en entornos estocásticos.",
                },
            ],
            pseudocode="""FUNCIÓN Agente-Basado-En-Modelo(percepción):
    persistente: estado, modelo_transición, modelo_sensorial, reglas, última_acción
    estado ← Actualizar-Estado(estado, última_acción, percepción, modelo_transición, modelo_sensorial)
    regla ← Coincidir-Regla(estado, reglas)
    acción ← regla.ACCIÓN
    última_acción ← acción
    RETORNAR acción""",
            case_study={
                "title": "Vehículo Autónomo Urbano de Nivel 4",
                "body": (
                    "En conducción autónoma urbana, la especificación PEAS define: **P** (seguridad vial, cumplimiento legal, "
                    "tiempo de viaje, confort), **E** (calzadas, peatones, ciclistas, clima, señalética), **A** (dirección, acelerador, "
                    "freno, luces direccionales) y **S** (LiDAR, radar milimétrico, cámaras RGB, GPS/IMU). El entorno es "
                    "**parcialmente observable, multiagente, estocástico, secuencial, dinámico y continuo**, por lo que exige "
                    "una arquitectura híbrida basada en modelos probabilísticos, planificación con utilidad y aprendizaje."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="1.a-sol-1",
                    title="Análisis PEAS y propiedades del entorno para un sistema de trading algorítmico",
                    category="Teórico / Analítico",
                    statement=(
                        "Formule la especificación PEAS y clasifique las 7 propiedades del entorno para un agente "
                        "de trading algorítmico de alta frecuencia (HFT) en una bolsa de valores electrónica."
                    ),
                    steps=[
                        "1. Definir PEAS: P = retorno ajustado por riesgo (ratio de Sharpe), drawdown máximo y latencia; E = libro de órdenes, otros participantes, noticias macroeconómicas; A = envío/cancelación de órdenes límite y de mercado; S = feed de precios en tiempo real, volumen, noticias NLP.",
                        "2. Observabilidad: Parcialmente observable (no se conocen las órdenes ocultas ni las intenciones privadas de otros traders).",
                        "3. Agentes: Multiagente predominantemente competitivo (en el corto plazo, la liquidez disputada es de suma cercana a cero).",
                        "4. Determinismo y secuencialidad: Estocástico y secuencial (ejecutar una gran orden impacta el precio futuro y el inventario).",
                        "5. Dinámica y continuidad: Altamente dinámico (el mercado evoluciona mientras el agente computa) y continuo en tiempo/variables macro (discreto en ticks de precio).",
                    ],
                    final_answer=(
                        "Entorno parcialmente observable, multiagente competitivo, estocástico, secuencial, dinámico y "
                        "mixto (discreto en ticks, continuo en tiempo). Requiere un agente basado en utilidad con "
                        "estimación de estado y aprendizaje continuo."
                    ),
                ),
                SolvedExercise(
                    id="1.a-sol-2",
                    title="Decisión racional bajo incertidumbre mediante Máxima Utilidad Esperada",
                    category="Práctico / Algorítmico",
                    statement=(
                        "Un agente de diagnóstico industrial debe decidir entre dos acciones: `Inspeccionar` (costo 20, "
                        "evita fallo catastrófico con certeza) o `Continuar` (costo 0 si no falla, pero pérdida de 500 "
                        "si falla). Si la probabilidad estimada de fallo dado el historial sensorial es P(Fallo)=0.06, "
                        "¿qué acción es racional?"
                    ),
                    steps=[
                        "1. Calcular la utilidad esperada de `Inspeccionar`: E[U(Inspeccionar)] = -20 (determinista).",
                        "2. Calcular la utilidad esperada de `Continuar`: E[U(Continuar)] = 0.06 * (-500) + 0.94 * (0) = -30.",
                        "3. Comparar utilidades esperadas: -20 > -30.",
                    ],
                    final_answer="La acción racional es `Inspeccionar`, pues maximiza la utilidad esperada (-20 frente a -30). El umbral de indiferencia es P(Fallo) = 20 / 500 = 0.04 (4%).",
                    code="""p_fallo = 0.06
u_inspeccionar = -20.0
u_continuar = p_fallo * (-500.0) + (1 - p_fallo) * 0.0
accion_racional = "Inspeccionar" if u_inspeccionar >= u_continuar else "Continuar"
print(f"EU(Inspeccionar)={u_inspeccionar:.2f}, EU(Continuar)={u_continuar:.2f} -> {accion_racional}")""",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="1.a-prop-1",
                    title="Falla de un agente reactivo simple en entorno parcialmente observable",
                    difficulty="Básico",
                    statement=(
                        "Considere un robot aspirador con dos habitaciones (A y B) cuyo único sensor indica si la "
                        "habitación actual está sucia o limpia, pero NO le indica en qué habitación se encuentra. "
                        "Demuestre por qué ningún agente reactivo simple determinista puede ser óptimo y proponga dos soluciones."
                    ),
                    hints=[
                        "Analice qué percibe el agente cuando ambas habitaciones están limpias o cuando la habitación actual está limpia.",
                        "¿Qué ocurre si la regla para 'Limpio' es siempre 'MoverDerecha' o siempre 'NoOp'?",
                    ],
                    solution=(
                        "Un agente reactivo determinista solo ve `{Limpio, Sucio}`. Si al ver `Limpio` elige `NoOp`, "
                        "jamás visitará la otra habitación si inició en una limpia. Si elige `MoverDerecha`, quedará "
                        "atascado contra la pared derecha en B sin volver a A. Soluciones: (1) añadir **estado interno** "
                        "(agente basado en modelos que recuerde su última acción/posición) o (2) introducir **aleatorización** "
                        "(elegir izquierda/derecha con probabilidad 0.5 al ver `Limpio`)."
                    ),
                ),
                ProposedExercise(
                    id="1.a-prop-2",
                    title="Diseño de arquitectura para un controlador de microrred eléctrica inteligente",
                    difficulty="Avanzado",
                    statement=(
                        "Diseñe el marco PEAS y justifique la arquitectura de agente para gestionar una microrred con "
                        "paneles solares, baterías y demanda variable con tarifas horarias dinámicas. Incluya el compromiso "
                        "entre costo económico, degradación de batería y confiabilidad del suministro."
                    ),
                    hints=[
                        "Piense en cómo modelar múltiples objetivos en conflicto dentro de una única función escalar.",
                        "Considere la incertidumbre meteorológica (radiación solar) y el horizonte temporal (secuencial).",
                    ],
                    solution=(
                        "PEAS: P = minimizar costo neto de energía + penalización por cortes + costo de degradación de ciclos "
                        "de batería; E = generación fotovoltaica estocástica, red principal, usuarios y mercado horario; "
                        "A = consignas de carga/descarga de inversor y compra/venta a la red; S = irradiancia, estado de carga (SoC), "
                        "medidores de demanda y pronóstico climático. Arquitectura óptima: **agente basado en utilidad con "
                        "modelo estocástico y aprendizaje** (ej. Control Predictivo Estocástico o MDP/RL), dado que existen "
                        "trade-offs cuantitativos bajo incertidumbre y acoplamiento temporal del SoC."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="1.a-q1",
                    subtopic_id="1.a",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es la diferencia fundamental entre un agente racional y un agente omnisciente?",
                    options=[
                        "El agente racional maximiza el desempeño esperado según sus percepciones y conocimiento previo; el omnisciente conoce el resultado real futuro.",
                        "El agente racional solo opera en entornos deterministas, mientras el omnisciente opera en entornos estocásticos.",
                        "El agente racional no puede equivocarse nunca, mientras el omnisciente aprende de sus errores.",
                        "Ambos conceptos son equivalentes cuando el entorno es totalmente observable.",
                    ],
                    correct_index=0,
                    explanation=(
                        "La racionalidad depende de la medida de desempeño, el historial perceptivo, el conocimiento previo y "
                        "las acciones posibles; busca maximizar el desempeño *esperado*, no garantiza resultados perfectos ante eventos impredecibles."
                    ),
                ),
                Question(
                    id="1.a-q2",
                    subtopic_id="1.a",
                    question_type="Caso aplicado",
                    prompt=(
                        "Un agente de triaje hospitalario debe equilibrar velocidad de atención, precisión diagnóstica "
                        "y disponibilidad limitada de camas UCI bajo incertidumbre clínica. ¿Qué arquitectura es más adecuada?"
                    ),
                    options=[
                        "Agente reactivo simple.",
                        "Agente basado en metas binarias sin ponderación.",
                        "Agente basado en utilidad.",
                        "Tabla de búsqueda estática.",
                    ],
                    correct_index=2,
                    explanation=(
                        "Cuando existen objetivos en conflicto (velocidad vs. precisión vs. recursos) e incertidumbre sobre "
                        "los resultados, solo un agente basado en utilidad puede cuantificar compromisos mediante utilidad esperada."
                    ),
                ),
                Question(
                    id="1.a-q3",
                    subtopic_id="1.a",
                    question_type="Selección múltiple",
                    prompt="¿Qué propiedad del entorno hace imprescindible mantener un estado interno o estado de creencias?",
                    options=[
                        "Entorno episódico.",
                        "Entorno parcialmente observable.",
                        "Entorno estático.",
                        "Entorno discreto.",
                    ],
                    correct_index=1,
                    explanation=(
                        "En un entorno parcialmente observable, la percepción instantánea no captura toda la información relevante "
                        "del estado del mundo, por lo que el agente debe rastrear aspectos no observados mediante un modelo interno."
                    ),
                ),
                Question(
                    id="1.a-q4",
                    subtopic_id="1.a",
                    question_type="Cálculo / Traza",
                    prompt=(
                        "Un agente debe elegir entre Acción A (utilidad +100 con p=0.4, utilidad -20 con p=0.6) "
                        "y Acción B (utilidad +30 con certeza). Según el principio MEU, ¿cuál elige y cuál es su utilidad esperada?"
                    ),
                    options=[
                        "Acción A, con utilidad esperada +28.",
                        "Acción B, con utilidad esperada +30.",
                        "Acción A, con utilidad esperada +40.",
                        "Son indiferentes porque ambas tienen utilidad esperada +30.",
                    ],
                    correct_index=1,
                    explanation=(
                        "EU(A) = 0.4(100) + 0.6(-20) = 40 - 12 = +28. EU(B) = +30. Como 30 > 28, el agente racional "
                        "elige la Acción B."
                    ),
                ),
                Question(
                    id="1.a-q5",
                    subtopic_id="1.a",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: En un entorno episódico, la acción elegida en el episodio actual influye directamente en el estado inicial del siguiente episodio.",
                    options=["Verdadero", "Falso"],
                    correct_index=1,
                    explanation=(
                        "Falso. Por definición, en un entorno episódico cada episodio es independiente de las acciones "
                        "tomadas en episodios anteriores; la dependencia entre decisiones corresponde a entornos secuenciales."
                    ),
                ),
            ],
        ),
        # ------------------------------------------------------------------
        # 1.b Implicancias éticas de los sistemas inteligentes
        # ------------------------------------------------------------------
        Subtopic(
            id="1.b",
            code="1.b",
            title="Implicancias éticas de los sistemas inteligentes",
            summary=(
                "Equidad algorítmica (fairness), sesgos, explicabilidad (XAI), privacidad, "
                "rendición de cuentas, alineamiento de objetivos y marcos regulatorios de IA."
            ),
            learning_objectives=[
                "Identificar fuentes técnicas y sociotécnicas de sesgo en el ciclo de vida de un sistema inteligente.",
                "Formular matemáticamente métricas de equidad (paridad demográfica, igualdad de oportunidades, calibración) y sus tensiones (teorema de imposibilidad).",
                "Evaluar requisitos de explicabilidad (XAI), trazabilidad y rendición de cuentas en dominios críticos.",
                "Analizar riesgos de desalineamiento de objetivos (specification gaming / reward hacking) y gobernanza de IA.",
            ],
            theory_markdown="""
### 1. ¿Por qué la Ética es un Problema Técnico y Sociotécnico en IA?
A nivel doctoral, las implicancias éticas de los sistemas inteligentes no son un apéndice discursivo, sino restricciones de diseño y modelado que impactan la función objetivo, los datos, la arquitectura y la evaluación. Un agente que optimiza una medida de desempeño mal especificada puede producir daño sistémico aun funcionando «racionalmente» respecto a su métrica interna (**problema de alineamiento de valores**).

### 2. Taxonomía de Sesgos y Equidad Algorítmica (*Fairness*)
El sesgo puede introducirse en múltiples etapas:
- **Sesgo histórico y de representación:** los datos reflejan desigualdades estructurales o subrepresentan grupos protegidos $A \in \{0, 1\}$.
- **Sesgo de medición y etiquetas (*proxy bias*):** utilizar una variable sustituta correlacionada con atributos sensibles (ej. gasto sanitario como proxy de necesidad médica).
- **Sesgo de agregación y despliegue:** un único modelo global ignora distribuciones condicionales heterogéneas entre subpoblaciones.

#### Métricas Formales de Equidad (Clasificación Binaria $\\hat{Y} \\in \\{0,1\\}$)
1. **Paridad Demográfica (Independencia):** $P(\\hat{Y}=1 \\mid A=0) = P(\\hat{Y}=1 \\mid A=1)$.
2. **Igualdad de Oportunidades (Separación parcial):** igualdad de Tasa de Verdaderos Positivos (TPR) entre grupos:
   $$P(\\hat{Y}=1 \\mid Y=1, A=0) = P(\\hat{Y}=1 \\mid Y=1, A=1)$$
3. **Igualdad de Probabilidades (*Equalized Odds*):** igualdad simultánea de TPR y FPR entre grupos.
4. **Calibración por Grupo (Suficiencia):** $P(Y=1 \\mid S=s, A=0) = P(Y=1 \\mid S=s, A=1)$.

> **Teorema de Imposibilidad (Chouldechova, 2017; Kleinberg et al., 2016):** Cuando las tasas base $P(Y=1 \\mid A=a)$ difieren entre grupos y el clasificador no es perfecto, **es matemáticamente imposible** satisfacer simultáneamente *Calibración*, *Igualdad de FPR* e *Igualdad de FNR*. Elegir una métrica de equidad es una decisión ética y normativa, no meramente técnica.

### 3. Transparencia, Explicabilidad (XAI) y Responsabilidad (*Accountability*)
- **Interpretabilidad intrínseca** (árboles pequeños, modelos lineales, sistemas basados en reglas) vs. **explicabilidad post-hoc** (LIME, SHAP, contrafactuales).
- **Explicaciones contrafactuales:** indican el cambio mínimo $\\Delta x$ en las entradas necesario para revertir una decisión adversa ($f(x + \\Delta x) \\neq f(x)$), promoviendo el recurso efectivo del ciudadano.
- **Accountability y supervisión humana (*Human-in-the-loop*):** asignación clara de responsabilidad legal y técnica ante fallos, auditorías algorítmicas y fichas de modelos (*Model Cards* y *Datasheets for Datasets*).

### 4. Privacidad, Seguridad y Regulación
- **Privacidad Diferencial ($\\epsilon$-DP):** acota cuánto cambia la distribución de salida al añadir o remover un individuo del conjunto de datos:
  $$P(\\mathcal{M}(D) \\in S) \\le e^{\\epsilon} P(\\mathcal{M}(D') \\in S)$$
- **Alineamiento y *Reward Hacking*:** los agentes pueden explotar atajos no deseados en la función de recompensa (ley de Goodhart: *cuando una medida se convierte en objetivo, deja de ser una buena medida*).
- **Marcos regulatorios:** enfoque basado en riesgo (ej. EU AI Act: riesgo inaceptable, alto riesgo, riesgo limitado, riesgo mínimo; principios OCDE y UNESCO).
""",
            key_formulas=[
                {
                    "name": "Igualdad de Oportunidades",
                    "latex": r"P(\hat{Y}=1 \mid Y=1, A=0) = P(\hat{Y}=1 \mid Y=1, A=1)",
                    "description": "Exige igual tasa de verdaderos positivos (sensibilidad) entre grupos protegidos.",
                },
                {
                    "name": "Privacidad Diferencial (ε-DP)",
                    "latex": r"\frac{P(\mathcal{M}(D) \in S)}{P(\mathcal{M}(D') \in S)} \le e^{\varepsilon}",
                    "description": "Garantiza que la participación de un individuo en D tenga impacto acotado por exp(ε).",
                },
            ],
            case_study={
                "title": "Sesgo por Variable Proxy en Algoritmos de Priorización Sanitaria (Obermeyer et al., Science 2019)",
                "body": (
                    "Un algoritmo comercial usado en millones de pacientes en EE. UU. predecía la necesidad de cuidados complejos "
                    "utilizando el **costo sanitario histórico** como etiqueta objetivo. Dado que pacientes de grupos históricamente "
                    "desfavorecidos registraban menor gasto a igual nivel de enfermedad real, el sistema los asignaba sistemáticamente "
                    "a niveles de menor prioridad. Al reformular la etiqueta objetivo hacia biomarcadores clínicos directos de morbilidad, "
                    "la disparidad se redujo en más de un 80%."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="1.b-sol-1",
                    title="Auditoría cuantitativa de Paridad Demográfica vs. Igualdad de Oportunidades",
                    category="Práctico / Algorítmico",
                    statement=(
                        "Un modelo de otorgamiento de becas evalúa dos grupos (A y B) de 100 postulantes cada uno. "
                        "En el grupo A: TP=36, FP=14, FN=4, TN=46. En el grupo B: TP=18, FP=12, FN=12, TN=58. "
                        "Calcule la tasa de selección (paridad demográfica) y el TPR (igualdad de oportunidades) para cada grupo."
                    ),
                    steps=[
                        "1. Tasa de selección P(Ŷ=1 | A): (36 + 14) / 100 = 0.50 (50%). Para B: (18 + 12) / 100 = 0.30 (30%). Brecha demográfica = 20 puntos porcentuales.",
                        "2. Tasa de verdaderos positivos TPR = TP / (TP + FN). Para A: 36 / (36 + 4) = 36 / 40 = 0.90 (90%).",
                        "3. Para B: 18 / (18 + 12) = 18 / 30 = 0.60 (60%). Brecha de Igualdad de Oportunidades = 30 puntos porcentuales.",
                        "4. Diagnóstico: aunque las tasas base difieren (40% en A vs 30% en B), un postulante calificado del grupo B tiene 30% menos probabilidad de ser aceptado que uno igualmente calificado del grupo A.",
                    ],
                    final_answer=(
                        "Paridad demográfica: A=50%, B=30% (violada, Δ=20%). Igualdad de oportunidades: TPR_A=90%, "
                        "TPR_B=60% (severamente violada, Δ=30%). Se requiere ajustar umbrales por grupo o revisar variables sesgadas."
                    ),
                    code="""def metricas_fairness(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    sel_rate = (tp + fp) / n
    tpr = tp / (tp + fn)
    fpr = fp / (fp + tn)
    return {"seleccion": sel_rate, "TPR": tpr, "FPR": fpr}

print("Grupo A:", metricas_fairness(36, 14, 4, 46))
print("Grupo B:", metricas_fairness(18, 12, 12, 58))""",
                ),
                SolvedExercise(
                    id="1.b-sol-2",
                    title="Análisis del Teorema de Imposibilidad de la Equidad",
                    category="Teórico / Analítico",
                    statement=(
                        "Demuestre algebraicamente la relación entre Valor Predictivo Positivo (VPP), tasa base p, "
                        "tasa de falsos positivos (FPR) y tasa de falsos negativos (FNR), y explique por qué impide "
                        "satisfacer simultáneamente calibración e igualdad de tasas de error cuando p_A ≠ p_B."
                    ),
                    steps=[
                        "1. Por definición, VPP = TP / (TP + FP). Dividiendo numerador y denominador por N: VPP = p·TPR / (p·TPR + (1 - p)·FPR).",
                        "2. Despejando FPR en función de p, VPP y FNR (donde TPR = 1 - FNR): FPR = [p / (1 - p)] · [(1 - VPP) / VPP] · (1 - FNR).",
                        "3. Si exigimos igual calibración (VPP_A = VPP_B) e igual FNR (FNR_A = FNR_B) con 0 < VPP < 1, entonces el factor [p / (1 - p)] difiere entre grupos cuando p_A ≠ p_B.",
                        "4. En consecuencia, necesariamente FPR_A ≠ FPR_B (a menos que el clasificador sea perfecto, con FNR = FPR = 0).",
                    ],
                    final_answer=(
                        "La identidad FPR = [p/(1-p)]·[(1-VPP)/VPP]·(1-FNR) prueba que, con tasas base distintas y "
                        "errores no nulos, calibración + igualdad de FNR + igualdad de FPR son mutuamente incompatibles."
                    ),
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="1.b-prop-1",
                    title="Detección de atributos proxy tras eliminar la variable sensible",
                    difficulty="Intermedio",
                    statement=(
                        "Un equipo elimina la columna 'género' y 'código postal' de un modelo crediticio pensando que "
                        "así garantiza equidad ('fairness through unawareness'). Explique por qué esta estrategia es "
                        "insuficiente y proponga un protocolo de auditoría técnica."
                    ),
                    hints=[
                        "Considere correlaciones multivariables entre variables aparentemente neutrales y atributos protegidos.",
                        "Piense en auditoría desagregada por subgrupos en un conjunto de validación retenido.",
                    ],
                    solution=(
                        "Eliminar el atributo protegido no impide la discriminación indirecta porque combinaciones de otras "
                        "variables (profesión, historial de compras, distancia al trabajo, interrupciones laborales) actúan "
                        "como **proxies redundantes**. Un protocolo riguroso debe conservar los atributos sensibles en un "
                        "entorno seguro de auditoría (fuera de las features del modelo) para medir TPR, FPR y calibración "
                        "desagregada, aplicar pruebas de impacto dispar y generar explicaciones contrafactuales."
                    ),
                ),
                ProposedExercise(
                    id="1.b-prop-2",
                    title="Identificación de Reward Hacking en un sistema inteligente de recomendación",
                    difficulty="Avanzado",
                    statement=(
                        "Un agente de recomendación de noticias maximiza exclusivamente el tiempo de permanencia "
                        "(watch-time / dwell-time). Analice qué comportamientos emergentes no éticos pueden aparecer "
                        "y formule una función objetivo multi-criterio con restricciones de seguridad."
                    ),
                    hints=[
                        "Relacione la ley de Goodhart con contenido polarizante o sensacionalista.",
                        "¿Cómo introducir restricciones (CMDP - Constrained MDP) para acotar la toxicidad o desinformación?",
                    ],
                    solution=(
                        "Maximizar únicamente tiempo de permanencia induce sesgo hacia contenido indignante, polarizante o "
                        "adictivo (reward hacking), erosionando el bienestar del usuario. Una formulación más alineada usa "
                        "un **MDP con restricciones (CMDP)**: maximizar utilidad a largo plazo (satisfacción reportada + "
                        "diversidad informativa) sujeto a cotas estrictas $E[C_{\\text{daño}}] \\le \\delta$ sobre toxicidad, "
                        "desinformación verificada y diversidad de fuentes, con auditoría humana periódica."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="1.b-q1",
                    subtopic_id="1.b",
                    question_type="Selección múltiple",
                    prompt="¿Qué establece el Teorema de Imposibilidad de la equidad algorítmica (Chouldechova / Kleinberg)?",
                    options=[
                        "Ningún algoritmo de IA puede superar el 50% de precisión cuando existen variables protegidas.",
                        "Con tasas base distintas entre grupos y un clasificador imperfecto, no es posible satisfacer simultáneamente calibración, igualdad de FPR e igualdad de FNR.",
                        "Eliminar la variable sensible del dataset garantiza automáticamente paridad demográfica y calibración.",
                        "La explicabilidad post-hoc elimina por completo los sesgos de entrenamiento.",
                    ],
                    correct_index=1,
                    explanation=(
                        "Matemáticamente, calibración, igualdad de FPR e igualdad de FNR están ligadas a través de las tasas "
                        "base p_A y p_B; si p_A ≠ p_B y hay error, no pueden cumplirse las tres a la vez."
                    ),
                ),
                Question(
                    id="1.b-q2",
                    subtopic_id="1.b",
                    question_type="Caso aplicado",
                    prompt=(
                        "Una entidad financiera entrena un modelo de scoring omitiendo el atributo 'etnia', pero utiliza "
                        "'barrio de residencia' y 'colegio de procedencia'. ¿Qué riesgo ético-técnico prevalece?"
                    ),
                    options=[
                        "Sobreajuste puro sin implicancias de equidad.",
                        "Discriminación indirecta mediante variables proxy (falla de 'fairness through unawareness').",
                        "Violación de la privacidad diferencial por exceso de ruido.",
                        "Subajuste por pérdida de características relevantes.",
                    ],
                    correct_index=1,
                    explanation=(
                        "El enfoque 'fairness through unawareness' falla cuando variables correlacionadas reconstruyen "
                        "el atributo protegido (redlining algorítmico)."
                    ),
                ),
                Question(
                    id="1.b-q3",
                    subtopic_id="1.b",
                    question_type="Selección múltiple",
                    prompt="¿Qué proporciona específicamente una explicación contrafactual en XAI?",
                    options=[
                        "El gradiente exacto de cada neurona oculta en una red profunda.",
                        "El cambio mínimo accionable en las variables de entrada que habría modificado la decisión del sistema.",
                        "La matriz de confusión agregada del conjunto de prueba.",
                        "Una garantía criptográfica de privacidad diferencial.",
                    ],
                    correct_index=1,
                    explanation=(
                        "Los contrafactuales responden preguntas del tipo 'si su ingreso hubiera sido X mayor, el crédito "
                        "habría sido aprobado', ofreciendo transparencia accionable para el afectado."
                    ),
                ),
                Question(
                    id="1.b-q4",
                    subtopic_id="1.b",
                    question_type="Cálculo / Traza",
                    prompt=(
                        "En Privacidad Diferencial (ε-DP), si se reduce el parámetro ε de 5.0 a 0.1, ¿qué ocurre con la "
                        "protección de privacidad y con la utilidad estadística típica?"
                    ),
                    options=[
                        "Aumenta la protección de privacidad, pero generalmente aumenta el ruido y disminuye la precisión estadística.",
                        "Disminuye la protección de privacidad y mejora la precisión.",
                        "No cambia la privacidad, solo acelera el entrenamiento.",
                        "Garantiza exactitud perfecta sin ruido.",
                    ],
                    correct_index=0,
                    explanation=(
                        "Cuando ε → 0, exp(ε) → 1, haciendo casi indistinguibles las salidas con o sin un individuo "
                        "(máxima privacidad), lo que exige inyectar mayor ruido y reduce la utilidad/precisión."
                    ),
                ),
                Question(
                    id="1.b-q5",
                    subtopic_id="1.b",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: El fenómeno de 'reward hacking' ocurre únicamente cuando el algoritmo tiene errores de programación, nunca cuando optimiza correctamente su función objetivo.",
                    options=["Verdadero", "Falso"],
                    correct_index=1,
                    explanation=(
                        "Falso. Precisamente el 'reward hacking' (o specification gaming) sucede cuando un agente optimiza "
                        "de forma muy eficaz una función de recompensa proxy que no captura fielmente la intención humana."
                    ),
                ),
            ],
        ),
    ],
)
