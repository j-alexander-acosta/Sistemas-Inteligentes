"""Unidad 5: Sistemas Expertos (Subtema 5.a — Alcance página 2 del programa)."""

from __future__ import annotations

from ..models import ProposedExercise, Question, SolvedExercise, Subtopic, Unit

UNIT_5 = Unit(
    id="U5",
    number=5,
    title="Sistemas Expertos",
    description=(
        "Introducción histórica, conceptual y aplicada a los sistemas expertos como disciplina "
        "pionera de los sistemas basados en conocimiento: características distintivas, taxonomía "
        "de tareas, beneficios, limitaciones y vigencia en la IA contemporánea."
    ),
    subtopics=[
        # ------------------------------------------------------------------
        # 5.a Introducción a los sistemas expertos
        # ------------------------------------------------------------------
        Subtopic(
            id="5.a",
            code="5.a",
            title="Introducción a los sistemas expertos",
            summary=(
                "Definición formal de Sistema Experto (Feigenbaum), hitos históricos (DENDRAL, MYCIN, "
                "XCON/R1, PROSPECTOR), categorías de aplicación, criterios de viabilidad, ventajas, limitaciones y rol actual."
            ),
            learning_objectives=[
                "Definir con rigor qué caracteriza a un Sistema Experto y cómo se sitúa dentro de los Sistemas Basados en Conocimiento.",
                "Analizar las lecciones técnicas de sistemas históricos fundacionales (DENDRAL, MYCIN, PROSPECTOR, XCON).",
                "Evaluar criterios de idoneidad para decidir cuándo conviene construir un sistema experto frente a otros enfoques de IA.",
                "Contrastar ventajas operacionales y limitaciones estructurales de los sistemas expertos.",
            ],
            theory_markdown="""
### 1. Definición de Sistema Experto
Edward Feigenbaum (Universidad de Stanford) definió un **Sistema Experto (SE)** como *«un programa de computadora inteligente que utiliza conocimiento y procedimientos de inferencia para resolver problemas lo suficientemente difíciles como para requerir una experiencia humana significativa en su solución»*.

Todo Sistema Experto es un **Sistema Basado en Conocimiento (KBS)** especializado en emular la capacidad decisional de un **experto humano en un dominio acotado y profundo**, integrando razonamiento simbólico, manejo de incertidumbre y capacidad explícita de **explicación y justificación**.

### 2. Hitos Históricos Fundacionales
| Sistema | Año | Dominio | Contribución Técnica Clave |
| :--- | :---: | :--- | :--- |
| **DENDRAL** | 1965 | Química orgánica (espectrometría de masas) | Primer sistema basado en conocimiento experto; demostró el principio *«en el conocimiento reside el poder»*. |
| **MYCIN** | 1974 | Diagnóstico de infecciones bacterianas y terapia | Separación KB/motor (dio origen a EMYCIN), factores de certeza (CF) y módulo de explicación *Cómo/Por qué*. |
| **PROSPECTOR** | 1978 | Geología y exploración mineral | Inferencia probabilística bayesiana aproximada; localizó un yacimiento real de molibdeno valorado en millones. |
| **R1 / XCON** | 1980 | Configuración de computadoras VAX (DEC) | Primer gran éxito comercial sostenido en industria (~2,500+ reglas, ahorros multimillonarios anuales). |

### 3. Categorías Clásicas de Tareas de Sistemas Expertos
- **Diagnóstico:** inferir fallas o patologías a partir de observables (medicina, mantenimiento industrial).
- **Diseño y Configuración:** ensamblar componentes respetando restricciones técnicas y regulatorias.
- **Planificación y Calendarización:** generar secuencias de acciones u horarios óptimos.
- **Interpretación y Monitoreo:** analizar flujos de sensores para detectar anomalías y emitir alarmas.
- **Prescripción y Asesoría:** recomendar acciones correctivas, inversiones o tratamientos auditables.

### 4. Criterios de Viabilidad, Ventajas y Limitaciones
Un problema es buen candidato a Sistema Experto cuando: (1) existen expertos humanos reconocidos que coinciden mayoritariamente, (2) el problema requiere razonamiento simbólico más que percepción sensorial pura o sentido común amplio, (3) los expertos son escasos o costosos, y (4) la explicabilidad regulatoria es obligatoria.

- **Ventajas:** disponibilidad 24/7, preservación del conocimiento institucional ante jubilación/rotación, consistencia en decisiones repetitivas, trazabilidad auditable y uso pedagógico para formar novatos.
- **Limitaciones:** alto costo de adquisición y mantenimiento de reglas, **fragilidad** (*brittleness*) fuera del dominio acotado, ausencia de sentido común y falta de aprendizaje autónomo en arquitecturas clásicas (hoy mitigada integrándolos con Machine Learning y LLMs en sistemas híbridos).
""",
            key_formulas=[
                {
                    "name": "Combinación de Factores de Certeza (MYCIN, Shortliffe & Buchanan)",
                    "latex": r"CF_{\text{comb}}(CF_1, CF_2) = \begin{cases} CF_1 + CF_2(1 - CF_1) & \text{si } CF_1, CF_2 > 0 \\ CF_1 + CF_2(1 + CF_1) & \text{si } CF_1, CF_2 < 0 \\ \dfrac{CF_1 + CF_2}{1 - \min(|CF_1|, |CF_2|)} & \text{si signos opuestos} \end{cases}",
                    "description": "Esquema heurístico histórico de MYCIN para combinar evidencia a favor (+1) o en contra (-1) de una hipótesis.",
                },
            ],
            case_study={
                "title": "Legado de MYCIN y su Evolución hacia Sistemas de Apoyo a Decisiones Clínicas (CDSS)",
                "body": (
                    "En evaluaciones ciegas de 1979 en Stanford, MYCIN obtuvo un 65% de prescripciones aceptables frente a un "
                    "promedio de 42.5%–62.5% de médicos infectólogos. Aunque nunca se desplegó directamente en hospitales por "
                    "barreras legales, éticas y de integración con fichas clínicas (en los años 70), sus principios —reglas "
                    "auditables, alertas de interacciones medicamentosas y explicación transparente— son hoy el núcleo de los "
                    "sistemas modernos de apoyo a decisiones clínicas (CDSS) integrados en hospitales."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="5.a-sol-1",
                    title="Cálculo de combinación de evidencia con Factores de Certeza de MYCIN",
                    category="Práctico / Algorítmico",
                    statement=(
                        "Dos reglas independientes aportan evidencia positiva hacia la hipótesis H='Falla en bomba hidráulica': "
                        "R1 aporta CF1 = 0.6 y R2 aporta CF2 = 0.5. Luego aparece una tercera regla R3 con evidencia en contra "
                        "CF3 = -0.4. Calcule el factor de certeza combinado final."
                    ),
                    steps=[
                        "1. Combinar R1 y R2 (ambos positivos): CF_12 = 0.6 + 0.5 × (1 - 0.6) = 0.6 + 0.2 = 0.80.",
                        "2. Combinar CF_12 = +0.80 con CF3 = -0.40 (signos opuestos): numerador = 0.80 + (-0.40) = 0.40.",
                        "3. Denominador: 1 - min(|0.80|, |-0.40|) = 1 - 0.40 = 0.60.",
                        "4. CF_final = 0.40 / 0.60 ≈ +0.6667.",
                    ],
                    final_answer="CF_final ≈ +0.67 (evidencia moderada-alta a favor de la falla tras descontar la evidencia contraria).",
                    code="""def combinar_cf(cf1, cf2):
    if cf1 > 0 and cf2 > 0:
        return cf1 + cf2 * (1 - cf1)
    if cf1 < 0 and cf2 < 0:
        return cf1 + cf2 * (1 + cf1)
    return (cf1 + cf2) / (1 - min(abs(cf1), abs(cf2)))

cf12 = combinar_cf(0.6, 0.5)
cf_final = combinar_cf(cf12, -0.4)
print(f"CF(R1,R2)={cf12:.4f} | CF_final={cf_final:.4f}")""",
                ),
                SolvedExercise(
                    id="5.a-sol-2",
                    title="Evaluación de viabilidad de un proyecto de Sistema Experto",
                    category="Teórico / Analítico",
                    statement=(
                        "Una organización propone construir un Sistema Experto clásico basado en reglas para: "
                        "(Caso 1) Verificar cumplimiento normativo ambiental en evaluación de proyectos mineros; "
                        "(Caso 2) Reconocer emociones sutiles en rostros humanos en video en vivo. Evalúe la viabilidad de cada caso."
                    ),
                    steps=[
                        "1. Caso 1: Dominio acotado, normativo, simbólico, con expertos disponibles y requisito estricto de trazabilidad legal → **Altamente viable** para Sistema Experto.",
                        "2. Caso 2: Tarea perceptual continua sobre píxeles donde los humanos no razonan mediante reglas simbólicas explícitas → **No viable** para Sistema Experto clásico (requiere visión computacional / Deep Learning).",
                    ],
                    final_answer="Caso 1: viable para SE. Caso 2: inviable para SE clásico; corresponde a aprendizaje profundo.",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="5.a-prop-1",
                    title="Por qué MYCIN no fue desplegado en clínica pese a su alto rendimiento",
                    difficulty="Básico",
                    statement=(
                        "Analice al menos tres factores no algorítmicos (éticos, legales u operacionales) que impidieron "
                        "el despliegue hospitalario de MYCIN y explique cómo siguen vigentes hoy para la IA médica moderna."
                    ),
                    hints=[
                        "Piense en responsabilidad legal por error médico, fricción en el flujo de trabajo (ingresar 30 minutos de datos manuales) y confianza del clínico.",
                    ],
                    solution=(
                        "1. **Responsabilidad legal (*liability*):** no estaba claro quién respondía si el sistema sugería un "
                        "tratamiento erróneo. 2. **Fricción operacional:** requería ~30 minutos de ingreso manual de datos en "
                        "terminales sin integración con historias clínicas electrónicas. 3. **Alcance acotado:** solo cubría "
                        "bacteriemia y meningitis, arriesgando fallos si el paciente tenía comorbilidades fuera de alcance. "
                        "Estos mismos factores explican hoy por qué muchos modelos de IA médica de alto AUC fallan en adopción clínica real."
                    ),
                ),
                ProposedExercise(
                    id="5.a-prop-2",
                    title="Limitación matemática de los Factores de Certeza frente a Redes Bayesianas",
                    difficulty="Avanzado",
                    statement=(
                        "Señale dos limitaciones formales del modelo de Factores de Certeza de MYCIN que llevaron a la "
                        "comunidad de IA a reemplazarlo progresivamente por Redes Bayesianas y teoría de la probabilidad."
                    ),
                    hints=[
                        "Piense en el supuesto implícito de independencia entre reglas y en el manejo de ciclos o evidencia correlacionada.",
                    ],
                    solution=(
                        "Heckerman (1986) demostró que las reglas de combinación de MYCIN solo son coherentes con la "
                        "probabilidad bajo supuestos muy restrictivos de independencia condicional entre todas las evidencias "
                        "y una estructura puramente en árbol. Cuando existen reglas correlacionadas o múltiples caminos "
                        "causales (doble conteo de evidencia), los CF producen valores sesgados e inconsistentes, problema "
                        "que las Redes Bayesianas resuelven rigurosamente mediante d-separación y factorización conjunta."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="5.a-q1",
                    subtopic_id="5.a",
                    question_type="Selección múltiple",
                    prompt="¿Cuál fue el sistema experto histórico que introdujo los Factores de Certeza, la separación en shell (EMYCIN) y la capacidad de explicación 'Cómo/Por qué' en diagnóstico médico?",
                    options=["DENDRAL", "MYCIN", "XCON / R1", "AlphaGo"],
                    correct_index=1,
                    explanation="MYCIN (Shortliffe, Stanford, 1974) sentó el estándar arquitectónico clásico de los sistemas expertos modernos.",
                ),
                Question(
                    id="5.a-q2",
                    subtopic_id="5.a",
                    question_type="Selección múltiple",
                    prompt="¿Qué principio formuló Edward Feigenbaum a partir de la experiencia con DENDRAL y MYCIN?",
                    options=[
                        "La potencia de un sistema inteligente reside principalmente en el conocimiento específico del dominio que posee, más que solo en algoritmos generales de búsqueda.",
                        "Los algoritmos ciegos siempre superan a los sistemas con conocimiento.",
                        "El hardware sustituye completamente al modelado del conocimiento.",
                        "Solo las redes profundas pueden resolver problemas de diagnóstico.",
                    ],
                    correct_index=0,
                    explanation="El principio 'In the knowledge lies the power' marcó el paso de buscadores generales a sistemas basados en conocimiento.",
                ),
                Question(
                    id="5.a-q3",
                    subtopic_id="5.a",
                    question_type="Cálculo / Traza",
                    prompt="En MYCIN, si dos reglas independientes aportan factores de certeza positivos CF1 = 0.5 y CF2 = 0.4 hacia la misma hipótesis, ¿cuál es el CF combinado?",
                    options=["0.90", "0.70", "0.20", "0.45"],
                    correct_index=1,
                    explanation="Para ambos positivos: CF = CF1 + CF2(1 - CF1) = 0.5 + 0.4(1 - 0.5) = 0.5 + 0.2 = 0.70.",
                ),
                Question(
                    id="5.a-q4",
                    subtopic_id="5.a",
                    question_type="Caso aplicado",
                    prompt="¿En cuál de los siguientes escenarios resulta MENOS adecuado utilizar un Sistema Experto clásico basado en reglas?",
                    options=[
                        "Auditoría de cumplimiento tributario y normativo.",
                        "Configuración técnica de equipos industriales con restricciones documentadas.",
                        "Clasificación de especies de aves directamente desde fotografías crudas con iluminación variable.",
                        "Asesoría de triaje siguiendo protocolos clínicos estandarizados.",
                    ],
                    correct_index=2,
                    explanation="La percepción visual de bajo nivel sobre imágenes crudas no es expresable eficazmente en reglas simbólicas manuales; corresponde a visión por computador / Deep Learning.",
                ),
                Question(
                    id="5.a-q5",
                    subtopic_id="5.a",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: Una ventaja clave de los sistemas expertos frente a modelos de caja negra es su capacidad inherente de ofrecer trazabilidad auditable y preservar conocimiento experto institucional.",
                    options=["Verdadero", "Falso"],
                    correct_index=0,
                    explanation="Verdadero. Por ello siguen siendo muy valorados en medicina, derecho, finanzas, aeronáutica y arquitecturas neuro-simbólicas actuales.",
                ),
            ],
        ),
    ],
)
