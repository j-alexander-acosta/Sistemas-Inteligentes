"""Unidad 3: Ingeniería del Conocimiento (Subtemas 3.a a 3.f)."""

from __future__ import annotations

from ..models import ProposedExercise, Question, SolvedExercise, Subtopic, Unit

UNIT_3 = Unit(
    id="U3",
    number=3,
    title="Ingeniería del Conocimiento",
    description=(
        "Fundamentos de la jerarquía DIKW, arquitectura y tipología de sistemas basados en "
        "conocimiento (KBS), metodologías de adquisición del conocimiento y formalismos de "
        "representación simbólica (reglas, redes semánticas y marcos)."
    ),
    subtopics=[
        # ------------------------------------------------------------------
        # 3.a Conceptos de datos, información, conocimiento
        # ------------------------------------------------------------------
        Subtopic(
            id="3.a",
            code="3.a",
            title="Conceptos de datos, información, conocimiento",
            summary=(
                "Jerarquía DIKW (Datos, Información, Conocimiento y Sabiduría), distinción entre "
                "conocimiento tácito y explícito, y dimensiones declarativa vs. procedimental."
            ),
            learning_objectives=[
                "Diferenciar con precisión datos crudos, información contextualizada, conocimiento accionable y sabiduría.",
                "Clasificar el conocimiento según su naturaleza (tácito vs. explícito; declarativo vs. procedimental; heurístico vs. metaconocimiento).",
                "Analizar cómo los sistemas inteligentes transforman flujos de datos en conocimiento inferencial.",
            ],
            theory_markdown="""
### 1. La Jerarquía DIKW (Ackoff, 1989; Kendal & Creen, 2006)
La Ingeniería del Conocimiento se sustenta en la progresiva agregación de significado y valor decisional sobre símbolos brutos:
1. **Datos (*Data*):** símbolos, medidas o hechos discretos sin contexto ni interpretación (ej. `39.2`, `140/95`, `2026-12-10`). Carecen por sí mismos de valor decisional.
2. **Información (*Information*):** datos procesados, estructurados y dotados de **contexto y relevancia** que responden a *quién, qué, dónde, cuándo* (ej. «El paciente Juan Pérez presenta temperatura corporal de 39.2 °C a las 14:00»).
3. **Conocimiento (*Knowledge*):** síntesis de información integrada con experiencia, relaciones causales, reglas y modelos que responde al **cómo** y permite **inferir o actuar** (ej. «Una temperatura > 38.5 °C combinada con leucocitosis sugiere un proceso infeccioso activo que requiere hemocultivo»).
4. **Sabiduría (*Wisdom*):** capacidad de juicio crítico y ético que responde al **por qué**, evaluando consecuencias a largo plazo y excepciones de alto nivel.

### 2. Taxonomía del Conocimiento en IA
| Dimensión | Tipos | Características y Rol en Sistemas Inteligentes |
| :--- | :--- | :--- |
| **Accesibilidad** | Explícito vs. Tácito | El explícito se codifica en documentos/reglas; el tácito (intuición experta) es difícil de verbalizar y origina el cuello de botella de adquisición. |
| **Forma de uso** | Declarativo vs. Procedimental | Declarativo = *saber qué* (hechos, ontologías); Procedimental = *saber cómo* (algoritmos, reglas de acción). |
| **Origen** | Teórico (profundo) vs. Heurístico (superficial) | El profundo deriva de primeros principios (física/fisiología); el heurístico son reglas empíricas rápidas (*rules of thumb*). |
| **Nivel** | Conocimiento de dominio vs. Metaconocimiento | El metaconocimiento es «conocimiento sobre el conocimiento» (ej. qué regla probar primero o cuál fuente es más confiable). |
""",
            key_formulas=[
                {
                    "name": "Cadena de Valor Semántico",
                    "latex": r"\text{Datos} \xrightarrow{+\text{Contexto}} \text{Información} \xrightarrow{+\text{Reglas / Modelos}} \text{Conocimiento} \xrightarrow{+\text{Juicio / Valores}} \text{Sabiduría}",
                    "description": "Cada transición añade estructura semántica y capacidad de inferencia y decisión.",
                },
            ],
            case_study={
                "title": "Monitoreo Predictivo de Turbinas Eólicas (De Sensores IoT a Conocimiento)",
                "body": (
                    "Un acelerómetro registra 10,000 muestras/segundo (datos). La transformada rápida de Fourier revela "
                    "un pico de 120 Hz en el rodamiento principal (información). Una base de conocimiento diagnóstico "
                    "asocia ese armónico específico con fatiga incipiente de la pista interna y estima una ventana de "
                    "fallo de 72 horas, recomendando reducir carga (conocimiento accionable)."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="3.a-sol-1",
                    title="Clasificación DIKW en un escenario de ciberseguridad",
                    category="Teórico / Analítico",
                    statement=(
                        "Clasifique los siguientes 4 elementos en Datos, Información, Conocimiento o Sabiduría: "
                        "(i) `192.168.1.45, 443, SYN`, (ii) 'La IP 192.168.1.45 envió 5,000 paquetes SYN en 2 s al puerto 443', "
                        "(iii) 'Más de 1,000 SYN/s sin completar handshake indica un ataque SYN Flood y debe mitigarse con SYN cookies', "
                        "(iv) 'Bloquear el rango IP completo podría afectar clientes legítimos detrás de un NAT corporativo; aplicar rate-limiting selectivo'."
                    ),
                    steps=[
                        "1. (i) Son tokens sin semántica ni agregación temporal → Datos.",
                        "2. (ii) Agrega métricas, sujeto, ventana de tiempo y contexto de red → Información.",
                        "3. (iii) Establece un patrón diagnóstico causal y una acción prescriptiva generalizable → Conocimiento.",
                        "4. (iv) Pondera impacto de negocio, falsos positivos y criterio estratégico → Sabiduría.",
                    ],
                    final_answer="(i) Datos, (ii) Información, (iii) Conocimiento, (iv) Sabiduría.",
                ),
                SolvedExercise(
                    id="3.a-sol-2",
                    title="Identificación de conocimiento declarativo, procedimental y metaconocimiento",
                    category="Teórico / Analítico",
                    statement="En un sistema de diagnóstico médico, formule un ejemplo concreto de conocimiento declarativo, procedimental y metaconocimiento.",
                    steps=[
                        "1. Declarativo: 'La amoxicilina pertenece a la familia de antibióticos betalactámicos' (hecho taxonómico).",
                        "2. Procedimental: 'SI el paciente tiene alergia a penicilinas ENTONCES descartar betalactámicos y prescribir macrólidos' (procedimiento/regla).",
                        "3. Metaconocimiento: 'Priorizar siempre las reglas de contraindicación vital antes que las reglas de costo-efectividad del fármaco' (estrategia sobre el conocimiento).",
                    ],
                    final_answer="Declarativo = relaciones/hechos; Procedimental = reglas de ejecución; Metaconocimiento = control sobre qué conocimiento aplicar y en qué orden.",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="3.a-prop-1",
                    title="Conversión de conocimiento tácito a explícito (Modelo SECI de Nonaka & Takeuchi)",
                    difficulty="Intermedio",
                    statement=(
                        "Un maestro operador de horno metalúrgico detecta 'por el sonido y color de la llama' cuándo "
                        "ajustar el flujo de oxígeno. Clasifique este conocimiento y proponga una estrategia para "
                        "exteriorizarlo e incorporarlo en un sistema inteligente."
                    ),
                    hints=[
                        "Piense en la diferencia entre conocimiento tácito y explícito.",
                        "Considere combinar entrevistas guiadas (protocolos verbales) con sensores ópticos/acústicos y aprendizaje supervisado.",
                    ],
                    solution=(
                        "Se trata de **conocimiento tácito y heurístico**. Para exteriorizarlo: (1) registrar simultáneamente "
                        "espectros ópticos/acústicos y las decisiones del operador durante turnos reales (captura implícita), "
                        "(2) aplicar técnicas de *think-aloud* y repertory grids para verbalizar reglas, y (3) inducir un "
                        "modelo híbrido (reglas difusas o árbol de decisión interpretable) validado luego por el propio experto."
                    ),
                ),
                ProposedExercise(
                    id="3.a-prop-2",
                    title="Conocimiento profundo vs. conocimiento superficial ante casos fuera de distribución",
                    difficulty="Avanzado",
                    statement=(
                        "Explique por qué un sistema basado únicamente en conocimiento heurístico superficial degrada "
                        "bruscamente ante fallos múltiples simultáneos en una planta industrial, mientras que un modelo "
                        "basado en conocimiento profundo (primeros principios) resiste mejor."
                    ),
                    hints=[
                        "Las reglas empíricas asocian síntomas típicos con causas únicas frecuentes.",
                        "Los primeros principios modelan balances de masa/energía o ecuaciones causales subyacentes.",
                    ],
                    solution=(
                        "El conocimiento superficial codifica atajos empíricos (*síntoma → fallo*) válidos solo para fallos "
                        "aislados vistos previamente. Ante fallos simultáneos los síntomas se superponen o cancelan. El "
                        "conocimiento profundo (diagnóstico basado en modelos, ej. Reiter) simula el comportamiento esperado "
                        "del sistema desde leyes físicas y explica cualquier discrepancia mediante conjuntos mínimos de "
                        "componentes defectuosos."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="3.a-q1",
                    subtopic_id="3.a",
                    question_type="Selección múltiple",
                    prompt="¿Qué distingue fundamentalmente a la 'información' del 'conocimiento' en la jerarquía DIKW?",
                    options=[
                        "La información siempre es numérica y el conocimiento siempre es texto.",
                        "La información contextualiza datos (describe qué ocurre), mientras el conocimiento integra modelos/reglas accionables que permiten inferir y decidir.",
                        "El conocimiento ocupa menos memoria que los datos.",
                        "No existe diferencia formal en ingeniería del conocimiento.",
                    ],
                    correct_index=1,
                    explanation="El conocimiento añade capacidad inferencial, relacional y prescriptiva sobre la información.",
                ),
                Question(
                    id="3.a-q2",
                    subtopic_id="3.a",
                    question_type="Selección múltiple",
                    prompt="¿A qué categoría pertenece la directiva 'evaluar primero las reglas con mayor certeza estadística antes que las heurísticas de respaldo'?",
                    options=[
                        "Dato crudo.",
                        "Conocimiento declarativo básico.",
                        "Metaconocimiento.",
                        "Conocimiento tácito no formalizable.",
                    ],
                    correct_index=2,
                    explanation="Es metaconocimiento: conocimiento de orden superior sobre cómo seleccionar, priorizar o gestionar el conocimiento del dominio.",
                ),
                Question(
                    id="3.a-q3",
                    subtopic_id="3.a",
                    question_type="Caso aplicado",
                    prompt="Un cardiólogo reconoce instantáneamente una arritmia sutil en un ECG, pero le cuesta describir verbalmente la regla exacta que aplicó. ¿Qué tipo de conocimiento ilustra?",
                    options=[
                        "Conocimiento explícito declarativo.",
                        "Conocimiento tácito.",
                        "Metadato relacional.",
                        "Información no estructurada.",
                    ],
                    correct_index=1,
                    explanation="El conocimiento tácito reside en la experiencia y pericia intuitiva del experto y es difícil de articular en reglas explícitas.",
                ),
                Question(
                    id="3.a-q4",
                    subtopic_id="3.a",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es una ventaja clave del conocimiento declarativo frente al conocimiento estrictamente procedimental embebido en código?",
                    options=[
                        "Siempre se ejecuta más rápido que código compilado.",
                        "Permite reutilizar el mismo hecho para múltiples tareas (diagnóstico, explicación, consulta) de forma modular.",
                        "No requiere motor de inferencia.",
                        "Elimina por completo las inconsistencias lógicas.",
                    ],
                    correct_index=1,
                    explanation="El conocimiento declarativo separa el 'qué es verdad' del 'cómo se procesa', facilitando mantenimiento, explicación y reutilización.",
                ),
                Question(
                    id="3.a-q5",
                    subtopic_id="3.a",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: Acumular grandes volúmenes de datos garantiza automáticamente la generación de conocimiento confiable.",
                    options=["Verdadero", "Falso"],
                    correct_index=1,
                    explanation="Falso. Sin contexto, curación, modelado semántico y validación, el exceso de datos produce ruido y correlaciones espurias, no conocimiento.",
                ),
            ],
        ),
        # ------------------------------------------------------------------
        # 3.b Sistemas basados en conocimiento
        # ------------------------------------------------------------------
        Subtopic(
            id="3.b",
            code="3.b",
            title="Sistemas basados en conocimiento",
            summary=(
                "Principio de separación entre conocimiento y control, arquitectura canónica de un KBS "
                "(Base de Conocimiento, Motor de Inferencia, Memoria de Trabajo, Explicador) y diferencias con el software convencional."
            ),
            learning_objectives=[
                "Explicar el principio fundamental de separación entre Base de Conocimiento (KB) y Motor de Inferencia.",
                "Identificar el rol de cada subsistema arquitectónico de un Sistema Basado en Conocimiento (KBS).",
                "Comparar el desarrollo de sistemas basados en conocimiento frente a la programación algorítmica convencional.",
            ],
            theory_markdown="""
### 1. Definición y Principio de Separación
Un **Sistema Basado en Conocimiento (KBS – *Knowledge-Based System*)** es un programa inteligente que resuelve problemas complejos en un dominio específico razonando sobre una **representación explícita del conocimiento** en lugar de depender de procedimientos algorítmicos rígidamente codificados.

Su principio arquitectónico central es la **separación entre Conocimiento y Control**:
$$\\text{KBS} = \\text{Base de Conocimiento (Qué)} + \\text{Motor de Inferencia (Cómo)}$$

Esta separación permite actualizar reglas, ontologías o hechos del dominio sin reescribir el núcleo inferencial del software, además de posibilitar **explicaciones trazables** de cada conclusión.

### 2. Arquitectura Canónica de un KBS
1. **Base de Conocimiento (KB):** repositorio estructurado de hechos, reglas, ontologías, casos o modelos causales del dominio.
2. **Memoria de Trabajo (Base de Hechos):** almacena los datos dinámicos del problema actual y las conclusiones intermedias derivadas durante la sesión.
3. **Motor de Inferencia:** algoritmo general de razonamiento (deductivo, inductivo, abductivo o analógico) que combina la KB con la Memoria de Trabajo para derivar nuevas conclusiones.
4. **Subsistema de Explicación:** responde preguntas del usuario sobre **«¿Cómo llegó a esa conclusión?»** (traza de inferencia) y **«¿Por qué pregunta este dato?»** (meta activa).
5. **Módulo de Adquisición y Mantenimiento:** herramientas para que ingenieros del conocimiento y expertos ingresen, validen y depuren conocimiento detectando contradicciones o redundancias.
6. **Interfaz de Usuario / APIs:** canal de interacción con humanos o sensores/sistemas externos.

### 3. Software Convencional vs. KBS
| Aspecto | Software Algorítmico Convencional | Sistema Basado en Conocimiento (KBS) |
| :--- | :--- | :--- |
| **Naturaleza del procesamiento** | Numérico / algorítmico determinista | Simbólico / inferencial / heurístico |
| **Ubicación del conocimiento** | Mezclado con el flujo de control en el código | Explícito y separado en la KB |
| **Capacidad de explicación** | Limitada o inexistente (caja negra procedimental) | Nativa (traza de reglas/hechos) |
| **Manejo de datos incompletos** | Suele fallar o arrojar excepciones | Opera con incertidumbre, valores por defecto o inferencia parcial |
| **Mantenimiento** | Requiere modificar y recompilar lógica de control | Alta modularidad al editar la KB |
""",
            key_formulas=[
                {
                    "name": "Descomposición Arquitectónica KBS",
                    "latex": r"\text{KBS} = \text{KB}_{\text{dominio}} \oplus \text{Motor}_{\text{inferencia}} \oplus \text{WM}_{\text{sesión}}",
                    "description": "Independencia modular entre el conocimiento estable del dominio, el razonador y los hechos transitorios.",
                },
            ],
            case_study={
                "title": "Validación Automática de Reclamaciones y Cumplimiento Regulatorio (RegTech)",
                "body": (
                    "En banca y seguros, las normativas cambian frecuentemente. Implementar políticas de cumplimiento como "
                    "un KBS (motor de reglas + ontología financiera) permite a auditores legales inspeccionar y actualizar "
                    "reglas en días, generando simultáneamente el rastro justificativo exigido por los entes reguladores."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="3.b-sol-1",
                    title="Diferenciación entre Memoria de Trabajo y Base de Conocimiento",
                    category="Teórico / Analítico",
                    statement=(
                        "En un KBS de diagnóstico agrícola, clasifique los siguientes elementos en Base de Conocimiento (KB) "
                        "o Memoria de Trabajo (WM): (a) 'SI hojas amarillentas Y suelo pH > 7.5 ENTONCES sospechar clorosis férrica', "
                        "(b) 'Parcela 12 presenta pH = 8.1 hoy', (c) 'La clorosis férrica se trata con quelato de hierro', "
                        "(d) 'Conclusión intermedia: Parcela 12 tiene probable clorosis férrica'."
                    ),
                    steps=[
                        "1. (a) y (c) son conocimiento general y persistente del dominio agronómico → Base de Conocimiento (KB).",
                        "2. (b) es una observación específica del caso actual → Memoria de Trabajo (WM).",
                        "3. (d) es una inferencia temporal derivada para la sesión de la Parcela 12 → Memoria de Trabajo (WM).",
                    ],
                    final_answer="KB: (a), (c). Memoria de Trabajo: (b), (d).",
                ),
                SolvedExercise(
                    id="3.b-sol-2",
                    title="Evaluación de pertinencia de un KBS frente a un algoritmo clásico",
                    category="Práctico / Algorítmico",
                    statement="Indique en cuál de estos dos problemas conviene un KBS y en cuál un algoritmo clásico: (A) Ordenar 10 millones de registros bancarios; (B) Configurar un servidor de alto rendimiento respetando 350 restricciones técnicas y de compatibilidad que cambian cada trimestre.",
                    steps=[
                        "1. Problema A posee una especificación matemática exacta, estable y de alto rendimiento → algoritmo clásico (Timsort/Quicksort en O(n log n)).",
                        "2. Problema B implica conocimiento simbólico cambiante, restricciones combinatorias y necesidad de explicar incompatibilidades al vendedor → KBS (sistema basado en conocimiento/configurador, al estilo R1/XCON).",
                    ],
                    final_answer="Problema A: software convencional. Problema B: KBS.",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="3.b-prop-1",
                    title="Riesgos de acoplar conocimiento en código imperativo",
                    difficulty="Básico",
                    statement=(
                        "Describa tres problemas concretos de mantenimiento y auditoría que ocurren cuando 200 reglas "
                        "de negocio clínicas se programan mediante bloques `if/elif/else` anidados en vez de una KB declarativa."
                    ),
                    hints=[
                        "Piense en trazabilidad ('¿por qué decidió esto?'), detección de contradicciones y orden de evaluación.",
                    ],
                    solution=(
                        "1. **Dependencia implícita del orden:** cambiar una condición altera silenciosamente ramas posteriores. "
                        "2. **Ausencia de explicabilidad automática:** generar trazas de justificación exige instrumentar manualmente cada rama. "
                        "3. **Imposibilidad de verificación formal:** un KBS declarativo permite detectar automáticamente reglas "
                        "redundantes, inalcanzables o contradictorias mediante análisis estático de la KB."
                    ),
                ),
                ProposedExercise(
                    id="3.b-prop-2",
                    title="Diseño del módulo de explicación 'Cómo' y 'Por qué'",
                    difficulty="Intermedio",
                    statement=(
                        "Explique qué estructura de datos adicional debe mantener el motor de inferencia para responder "
                        "satisfactoriamente tanto a la pregunta '¿CÓMO concluiste X?' como a '¿POR QUÉ me pides el dato Y?'."
                    ),
                    hints=[
                        "Piense en un grafo/árbol de derivación para 'Cómo' y una pila de metas activas para 'Por qué'.",
                    ],
                    solution=(
                        "Para responder **¿Cómo?**, el motor almacena un **árbol de prueba (provenance)** asociando cada "
                        "hecho derivado en la WM con la regla aplicada y los hechos premisa que la dispararon. Para responder "
                        "**¿Por qué?**, mantiene la **pila de subobjetivos activos** (en encadenamiento hacia atrás): "
                        "muestra qué regla está intentando probar actualmente y para qué meta superior necesita el dato Y."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="3.b-q1",
                    subtopic_id="3.b",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es la característica arquitectónica definitoria de un Sistema Basado en Conocimiento (KBS)?",
                    options=[
                        "El uso obligatorio de redes neuronales profundas.",
                        "La separación explícita entre la Base de Conocimiento del dominio y el Motor de Inferencia.",
                        "La ausencia total de memoria de trabajo.",
                        "La imposibilidad de explicar sus conclusiones.",
                    ],
                    correct_index=1,
                    explanation="Separar el conocimiento declarativo del mecanismo de control inferencial es la piedra angular de los KBS.",
                ),
                Question(
                    id="3.b-q2",
                    subtopic_id="3.b",
                    question_type="Selección múltiple",
                    prompt="¿Qué componente de un KBS almacena los hechos específicos del caso actual y las conclusiones intermedias generadas durante una consulta?",
                    options=[
                        "El compilador de reglas.",
                        "La Memoria de Trabajo (Working Memory).",
                        "La interfaz de adquisición.",
                        "El repositorio histórico de código fuente.",
                    ],
                    correct_index=1,
                    explanation="La Memoria de Trabajo mantiene el estado dinámico de la sesión actual, mientras la KB mantiene el conocimiento general del dominio.",
                ),
                Question(
                    id="3.b-q3",
                    subtopic_id="3.b",
                    question_type="Caso aplicado",
                    prompt="Un usuario pregunta al KBS: '¿Por qué me estás solicitando la presión arterial del paciente?'. ¿Qué información del motor de inferencia responde esta consulta?",
                    options=[
                        "El historial de reglas ya disparadas exitosamente.",
                        "La regla y el objetivo activo en la pila de inferencia que requieren ese dato para poder evaluarse.",
                        "El número total de reglas en la base de conocimiento.",
                        "El tiempo de CPU consumido hasta ese instante.",
                    ],
                    correct_index=1,
                    explanation="Las preguntas '¿Por qué?' se responden inspeccionando la meta actual que el motor intenta demostrar.",
                ),
                Question(
                    id="3.b-q4",
                    subtopic_id="3.b",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es el fenómeno conocido como 'fragilidad' (brittleness) en los KBS clásicos?",
                    options=[
                        "Consumo excesivo de memoria RAM al guardar enteros.",
                        "Degradación abrupta del rendimiento cuando el problema cae ligeramente fuera de los límites codificados en la KB.",
                        "Incapacidad para ejecutar reglas deterministas.",
                        "Lentitud en la lectura de archivos JSON.",
                    ],
                    correct_index=1,
                    explanation="Los KBS carecen de sentido común general; si un caso cae fuera del conocimiento explícitamente modelado, fallan bruscamente en lugar de degradarse suavemente.",
                ),
                Question(
                    id="3.b-q5",
                    subtopic_id="3.b",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: El mismo motor de inferencia (shell) puede reutilizarse en dominios completamente distintos cambiando únicamente la Base de Conocimiento.",
                    options=["Verdadero", "Falso"],
                    correct_index=0,
                    explanation="Verdadero. De hecho, ese principio dio origen a los 'shells' de sistemas expertos como EMYCIN (derivado de MYCIN) y CLIPS.",
                ),
            ],
        ),
        # ------------------------------------------------------------------
        # 3.c Tipos de sistemas basado en conocimiento
        # ------------------------------------------------------------------
        Subtopic(
            id="3.c",
            code="3.c",
            title="Tipos de sistemas basado en conocimiento",
            summary=(
                "Taxonomía de KBS según su mecanismo de conocimiento y razonamiento: Sistemas Expertos, "
                "Razonamiento Basado en Casos (CBR), Sistemas Basados en Modelos, Sistemas de Pizarra, Ontológicos y Híbridos Neuro-Simbólicos."
            ),
            learning_objectives=[
                "Comparar las principales familias de KBS: basados en reglas, basados en casos (CBR), basados en modelos y ontológicos.",
                "Describir el ciclo 4R del Razonamiento Basado en Casos (Retrieve, Reuse, Revise, Retain).",
                "Seleccionar el tipo de KBS más adecuado según la disponibilidad de expertos, casos históricos o modelos físicos.",
            ],
            theory_markdown="""
### 1. Principales Familias de Sistemas Basados en Conocimiento
No todos los KBS son sistemas de reglas *if-then*. Según cómo se estructure y explote el conocimiento del dominio, distinguimos:

1. **Sistemas Expertos (Basados en Reglas):** emulan el juicio de expertos humanos mediante reglas heurísticas de producción. Ideales cuando el conocimiento experto está bien articulado en normas.
2. **Sistemas de Razonamiento Basado en Casos (CBR – *Case-Based Reasoning*):** resuelven nuevos problemas recuperando y adaptando soluciones de **casos pasados similares** almacenados en una memoria episódica. Siguen el **ciclo 4R** (Aamodt & Plaza, 1994):
   - **Retrieve (Recuperar):** buscar los casos más similares usando una métrica ponderada $\\text{Sim}(q, c)$.
   - **Reuse (Reutilizar):** adaptar la solución del caso recuperado al contexto actual.
   - **Revise (Revisar):** evaluar/validar la solución propuesta en el mundo real o en simulación.
   - **Retain (Retener):** almacenar la nueva experiencia validada en la base de casos (aprendizaje incremental).
3. **Sistemas Basados en Modelos (*Model-Based Reasoning*):** razonan a partir de conocimiento profundo (estructura y leyes causales/físicas del sistema). Sobresalen en diagnóstico de fallos inéditos en circuitos y plantas industriales.
4. **Sistemas de Pizarra (*Blackboard Systems*):** arquitectura cooperativa donde múltiples fuentes de conocimiento heterogéneas (módulos especialistas) leen y escriben hipótesis parciales sobre un espacio compartido (*blackboard*) coordinado por un controlador.
5. **Sistemas Basados en Ontologías y Grafos de Conocimiento (KG):** utilizan lógicas descriptivas (OWL/RDF/SPARQL) para interoperabilidad semántica, clasificación automática e inferencia sobre entidades y relaciones a gran escala.
6. **Sistemas Híbridos Neuro-Simbólicos:** combinan modelos estadísticos/deep learning (percepción y aprendizaje de patrones) con bases de conocimiento simbólicas (restricciones, razonamiento lógico y explicabilidad).
""",
            key_formulas=[
                {
                    "name": "Similitud Global Ponderada en CBR",
                    "latex": r"\text{Sim}(q, c) = \frac{\sum_{i=1}^{m} w_i \, \text{sim}_i(q_i, c_i)}{\sum_{i=1}^{m} w_i}",
                    "description": "Combina similitudes locales por atributo con pesos de relevancia del dominio w_i.",
                },
            ],
            case_study={
                "title": "CBR en Soporte Técnico de Aeronáutica y Medicina Basada en Evidencia",
                "body": (
                    "En mantenimiento aeronáutico (ej. sistemas inspirados en CASSIOPÉE), los ingenieros documentan miles "
                    "de incidentes pasados con síntomas y reparaciones exitosas, pero pocas reglas generales completas. "
                    "CBR permite recuperar incidentes análogos al instante, adaptar la reparación y enriquecer continuamente "
                    "la memoria institucional con cada nuevo caso resuelto."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="3.c-sol-1",
                    title="Cálculo de recuperación (Retrieve) en un sistema CBR",
                    category="Práctico / Algorítmico",
                    statement=(
                        "Un nuevo problema industrial tiene atributos q = (Temp=80, Presión=50). En la base existen dos casos: "
                        "C1=(Temp=75, Presión=60) y C2=(Temp=90, Presión=52). Usando sim_local(a,b)=1 - |a-b|/100 y pesos "
                        "w_Temp=0.7, w_Presión=0.3, determine qué caso recupera el sistema CBR."
                    ),
                    steps=[
                        "1. Para C1: sim_Temp = 1 - |80-75|/100 = 0.95; sim_Pres = 1 - |50-60|/100 = 0.90.",
                        "2. Sim(q, C1) = 0.7(0.95) + 0.3(0.90) = 0.665 + 0.270 = 0.935.",
                        "3. Para C2: sim_Temp = 1 - |80-90|/100 = 0.90; sim_Pres = 1 - |50-52|/100 = 0.98.",
                        "4. Sim(q, C2) = 0.7(0.90) + 0.3(0.98) = 0.630 + 0.294 = 0.924.",
                    ],
                    final_answer="Se recupera el caso C1 (Sim = 0.935 > 0.924), porque la temperatura tiene mayor peso decisional.",
                    code="""def sim_cbr(q, c, w):
    return sum(wi * (1 - abs(qi - ci) / 100) for qi, ci, wi in zip(q, c, w)) / sum(w)

print("Sim C1:", round(sim_cbr((80, 50), (75, 60), (0.7, 0.3)), 4))
print("Sim C2:", round(sim_cbr((80, 50), (90, 52), (0.7, 0.3)), 4))""",
                ),
                SolvedExercise(
                    id="3.c-sol-2",
                    title="Selección del tipo de KBS adecuado por escenario",
                    category="Teórico / Analítico",
                    statement="Asigne el tipo de KBS más adecuado para: (1) Diagnóstico de fallos inéditos en un satélite con plano eléctrico completo; (2) Mesa de ayuda legal con 20 años de jurisprudencia previa; (3) Integración semántica de historiales médicos entre 15 hospitales.",
                    steps=[
                        "1. Satélite con modelo físico/eléctrico exacto y posibles fallos nunca vistos → Sistema Basado en Modelos.",
                        "2. Jurisprudencia basada en precedentes históricos sin reglas exhaustivas → Razonamiento Basado en Casos (CBR).",
                        "3. Interoperabilidad conceptual y vocabulario compartido con jerarquías formales → Sistema Basado en Ontologías / Grafo de Conocimiento (SNOMED-CT / OWL).",
                    ],
                    final_answer="(1) Basado en Modelos, (2) CBR, (3) Ontológico / Grafo de Conocimiento.",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="3.c-prop-1",
                    title="Problema del crecimiento descontrolado (Swamping Problem) en CBR",
                    difficulty="Intermedio",
                    statement=(
                        "En CBR, retener absolutamente todos los casos nuevos en la etapa Retain puede degradar el rendimiento "
                        "del sistema con el tiempo. Explique por qué ocurre esto y proponga dos políticas de mantenimiento de la base de casos."
                    ),
                    hints=[
                        "Considere el tiempo de recuperación y el riesgo de almacenar casos redundantes o ruidosos.",
                    ],
                    solution=(
                        "El *utility/swamping problem* ocurre porque al crecer indefinidamente la base con casos redundantes, "
                        "el costo computacional de recuperación supera el beneficio de la adaptación y los casos ruidosos "
                        "deterioran la precisión. Políticas: (1) retener solo casos que resuelvan fallos previos o aporten "
                        "cobertura en regiones poco pobladas (competencia/diversidad), y (2) poda periódica de casos redundantes u obsoletos."
                    ),
                ),
                ProposedExercise(
                    id="3.c-prop-2",
                    title="Arquitectura Neuro-Simbólica para diagnóstico radiológico explicable",
                    difficulty="Avanzado",
                    statement=(
                        "Proponga una arquitectura híbrida que combine una red neuronal de visión computacional con un KBS "
                        "ontológico/basado en reglas para emitir informes radiológicos auditables."
                    ),
                    hints=[
                        "Separe la extracción perceptual de hallazgos visuales del razonamiento clínico normativo.",
                    ],
                    solution=(
                        "Fase 1 (Neuronal): una CNN/ViT detecta hallazgos estructurados con grados de confianza (ej. 'opacidad "
                        "en lóbulo inferior derecho: 0.87', 'derrame pleural: 0.62') y genera mapas de saliencia. Fase 2 (Simbólica): "
                        "esos hallazgos alimentan la Memoria de Trabajo de un KBS enlazado a una ontología clínica (RadLex/SNOMED) "
                        "que combina signos, historia clínica y guías médicas para emitir hipótesis diagnósticas explicables y verificar contraindicaciones."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="3.c-q1",
                    subtopic_id="3.c",
                    question_type="Selección múltiple",
                    prompt="¿Cuáles son las cuatro etapas clásicas del ciclo de Razonamiento Basado en Casos (CBR)?",
                    options=[
                        "Train, Validate, Test, Deploy.",
                        "Retrieve (Recuperar), Reuse (Reutilizar), Revise (Revisar), Retain (Retener).",
                        "Fuzzify, Infer, Aggregate, Defuzzify.",
                        "Sense, Plan, Act, Halt.",
                    ],
                    correct_index=1,
                    explanation="El modelo clásico 4R de Aamodt & Plaza estructura el ciclo completo de aprendizaje experiencial en CBR.",
                ),
                Question(
                    id="3.c-q2",
                    subtopic_id="3.c",
                    question_type="Caso aplicado",
                    prompt="¿Qué tipo de KBS es más robusto para diagnosticar una falla física que jamás ha ocurrido anteriormente, siempre que se conozca la estructura interna y ecuaciones de los componentes?",
                    options=[
                        "Sistema experto puramente heurístico.",
                        "Sistema basado en modelos (Model-Based Reasoning).",
                        "Tabla de verdad estática.",
                        "CBR sin casos similares.",
                    ],
                    correct_index=1,
                    explanation="El razonamiento basado en modelos deriva el comportamiento esperado desde la estructura y leyes físicas, detectando discrepancias aun en fallos inéditos.",
                ),
                Question(
                    id="3.c-q3",
                    subtopic_id="3.c",
                    question_type="Selección múltiple",
                    prompt="¿Qué caracteriza a una arquitectura de Pizarra (Blackboard System)?",
                    options=[
                        "Un único conjunto plano de reglas secuenciales.",
                        "Un espacio de memoria global compartido donde múltiples módulos especialistas cooperan incrementalmente para construir una solución.",
                        "Un algoritmo genético sin población.",
                        "Una base de datos relacional sin inferencia.",
                    ],
                    correct_index=1,
                    explanation="Los sistemas de pizarra permiten integrar fuentes de conocimiento heterogéneas que contribuyen oportunistamente a una solución compartida.",
                ),
                Question(
                    id="3.c-q4",
                    subtopic_id="3.c",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es la ventaja principal de un sistema híbrido neuro-simbólico?",
                    options=[
                        "Elimina la necesidad de datos de entrenamiento y de conocimiento experto simultáneamente.",
                        "Combina la capacidad perceptual y de aprendizaje estadístico de redes neuronales con la consistencia lógica y explicabilidad simbólica.",
                        "Reduce cualquier problema NP-completo a tiempo constante O(1).",
                        "Evita utilizar memoria de trabajo.",
                    ],
                    correct_index=1,
                    explanation="Los sistemas neuro-simbólicos unen lo mejor de ambos paradigmas: percepción robusta sobre datos crudos + razonamiento verificable y restricciones formales.",
                ),
                Question(
                    id="3.c-q5",
                    subtopic_id="3.c",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: En CBR, el sistema aprende naturalmente con el uso al incorporar casos revisados y validados en su etapa Retain.",
                    options=["Verdadero", "Falso"],
                    correct_index=0,
                    explanation="Verdadero. La retención selectiva de nuevos casos validados amplía incrementalmente la cobertura del sistema sin reentrenamiento costoso.",
                ),
            ],
        ),
        # ------------------------------------------------------------------
        # 3.d Adquisición del conocimiento
        # ------------------------------------------------------------------
        Subtopic(
            id="3.d",
            code="3.d",
            title="Adquisición del conocimiento",
            summary=(
                "El cuello de botella de la adquisición del conocimiento (Feigenbaum), técnicas manuales "
                "de elicitación, adquisición semiautomática y automatizada (aprendizaje inductivo y minería) y metodologías como CommonKADS."
            ),
            learning_objectives=[
                "Analizar las causas cognitivas y organizacionales del cuello de botella de la adquisición del conocimiento.",
                "Seleccionar técnicas de elicitación adecuadas (entrevistas estructuradas, protocolos verbales, repertory grids, card sorting).",
                "Complementar la elicitación humana con inducción automática de reglas/ontologías desde datos y textos.",
                "Aplicar criterios de verificación y validación (consistencia, completitud, no redundancia) sobre el conocimiento adquirido.",
            ],
            theory_markdown="""
### 1. El Cuello de Botella de la Adquisición del Conocimiento
Feigenbaum identificó tempranamente que el principal obstáculo para construir sistemas inteligentes efectivos no es la potencia de cómputo ni el motor de inferencia, sino **extraer, estructurar y formalizar el conocimiento experto** en una representación computable. Las causas incluyen:
- **Paradoja de la pericia (*compiled knowledge*):** cuanto más experimentado es un experto, más automatizado y tácito es su razonamiento, dificultando su verbalización fiel.
- **Brecha comunicacional:** el ingeniero del conocimiento desconoce la jerga fina del dominio y el experto desconoce formalismos lógicos.
- **Sesgos cognitivos y desacuerdo entre múltiples expertos.**

### 2. Taxonomía de Técnicas de Adquisición
1. **Elicitación Manual (Directa e Indirecta):**
   - *Entrevistas estructuradas y semiestructuradas:* útiles para definir alcance, conceptos y casos típicos.
   - *Análisis de protocolos (*Think-Aloud*):* observar al experto resolviendo un problema real mientras verbaliza sus pensamientos (captura conocimiento procedimental real, no idealizado).
   - *Clasificación de tarjetas (*Card Sorting*) y escalamiento en escalera (*Laddering*):* descubren jerarquías taxonómicas y relaciones de clase-subclase.
   - *Rejillas de repertorio (*Repertory Grids*, Kelly):* comparan tríadas de conceptos para revelar dimensiones discriminantes implícitas.
2. **Adquisición Semiautomática:** editores guiados por ontologías y asistentes de depuración que preguntan al experto solo cuando detectan vacíos o conflictos.
3. **Adquisición Automática (Aprendizaje de Máquinas y NLP):** inducción de árboles de decisión/reglas (C4.5, RIPPER), programación lógica inductiva (ILP) y extracción de grafos de conocimiento desde corpus científicos con modelos de lenguaje.

### 3. Metodologías Estructuradas y Verificación/Validación (V&V)
Metodologías como **CommonKADS** tratan la ingeniería del conocimiento como un proceso de **modelado** (modelos de organización, tareas, agentes, conocimiento, comunicación y diseño) y no como simple transferencia lineal. Todo conocimiento adquirido debe pasar por:
- **Verificación (construir el sistema correctamente):** detectar reglas contradictorias, cíclicas, redundantes o subsunción.
- **Validación (construir el sistema correcto):** contrastar las conclusiones frente a casos de prueba de referencia (*gold standard*) y evaluación ciega por expertos independientes.
""",
            key_formulas=[
                {
                    "name": "Concordancia entre Expertos (Kappa de Cohen)",
                    "latex": r"\kappa = \frac{p_o - p_e}{1 - p_e}",
                    "description": "Cuantifica el acuerdo inter-evaluador corrigiendo por el acuerdo esperado al azar p_e durante la elicitación.",
                },
            ],
            case_study={
                "title": "Construcción de Ontologías Biomédicas Híbridas (Elicitación + Minería de Textos)",
                "body": (
                    "Para crear bases de conocimiento de interacciones farmacológicas, las entrevistas manuales no escalan "
                    "a millones de artículos en PubMed. Los equipos modernos combinan extracción automática de tripletas "
                    "`(Fármaco A, inhibe, Enzima X)` vía NLP con paneles curatoriales de farmacólogos que verifican "
                    "conflictos y validan el grafo resultante."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="3.d-sol-1",
                    title="Detección de anomalías en una base de reglas recién adquirida",
                    category="Práctico / Algorítmico",
                    statement=(
                        "Tras entrevistar a dos ingenieros se obtienen 4 reglas: "
                        "R1: A ∧ B → X; R2: A ∧ B ∧ C → X; R3: A ∧ B → ¬X; R4: D → E y E → D. "
                        "Identifique las tres anomalías de verificación presentes."
                    ),
                    steps=[
                        "1. Comparar R1 y R2: siempre que se dispara R2 (A ∧ B ∧ C), también se cumple R1 (A ∧ B) con idéntica conclusión X → **Subsunción / Redundancia** (R2 está subsumida por R1).",
                        "2. Comparar R1 y R3: bajo idénticas premisas (A ∧ B) derivan X y ¬X → **Contradicción / Inconsistencia directa**.",
                        "3. Analizar R4 (D → E y E → D): forman un ciclo inferencial sin hechos base → **Reglas circulares** (riesgo de bucle infinito en encadenamiento).",
                    ],
                    final_answer="Anomalías detectadas: subsunción (R2 en R1), contradicción (R1 vs R3) y circularidad (R4).",
                ),
                SolvedExercise(
                    id="3.d-sol-2",
                    title="Cálculo de concordancia inter-experto (Kappa de Cohen)",
                    category="Práctico / Algorítmico",
                    statement=(
                        "Dos expertos clasifican 100 casos en {Crítico, Normal}. Coinciden en 40 Críticos y 45 Normales; "
                        "el Experto 1 marca Crítico y el 2 Normal en 10 casos, y al revés en 5 casos. Calcule κ."
                    ),
                    steps=[
                        "1. Acuerdo observado: p_o = (40 + 45) / 100 = 0.85.",
                        "2. Marginales: Experto 1 marca Crítico = 50/100 = 0.50 (Normal = 0.50). Experto 2 marca Crítico = 45/100 = 0.45 (Normal = 0.55).",
                        "3. Acuerdo por azar: p_e = (0.50)(0.45) + (0.50)(0.55) = 0.225 + 0.275 = 0.50.",
                        "4. κ = (0.85 - 0.50) / (1 - 0.50) = 0.35 / 0.50 = 0.70 (acuerdo sustancial).",
                    ],
                    final_answer="κ = 0.70 (acuerdo sustancial; los 15 casos de desacuerdo deben revisarse en sesión de consenso antes de formalizar reglas).",
                    code="""po = (40 + 45) / 100
pe = (0.50 * 0.45) + (0.50 * 0.55)
kappa = (po - pe) / (1 - pe)
print(f"p_o={po:.2f}, p_e={pe:.2f}, kappa={kappa:.2f}")""",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="3.d-prop-1",
                    title="Selección de técnica de elicitación según tipo de conocimiento",
                    difficulty="Básico",
                    statement=(
                        "Justifique qué técnica de elicitación elegiría para: (a) construir la taxonomía de 60 tipos "
                        "de fallas en un motor, y (b) descubrir la secuencia real de decisiones que toma un piloto ante una alarma en cabina."
                    ),
                    hints=[
                        "Distinga entre eliciting taxonomías declarativas vs. procedimientos dinámicos bajo presión.",
                    ],
                    solution=(
                        "(a) **Card Sorting** y **Laddering**, pues permiten agrupar conceptos y extraer relaciones jerárquicas "
                        "(es-un / parte-de) sistemáticamente. (b) **Análisis de protocolos (*Think-Aloud*)** en simulador de "
                        "vuelo (o entrevistas retrospectivas sobre grabación), ya que las entrevistas abstractas suelen omitir "
                        "atajos cognitivos reales que el piloto ejecuta en la práctica."
                    ),
                ),
                ProposedExercise(
                    id="3.d-prop-2",
                    title="Resolución de conflictos entre múltiples expertos",
                    difficulty="Intermedio",
                    statement=(
                        "Al elicitar reglas de triage sísmico, dos ingenieros estructurales discrepan sobre el umbral de "
                        "evacuación de un edificio. Proponga un protocolo metodológico para resolver el conflicto sin "
                        "descartar arbitrariamente a uno de ellos."
                    ),
                    hints=[
                        "Piense en casos de prueba empíricos, método Delphi y modelado explícito de incertidumbre/contexto.",
                    ],
                    solution=(
                        "1. Verificar si la discrepancia se debe a **contextos implícitos distintos** (ej. tipo de suelo o "
                        "normativa de año de construcción) e incorporarlos como condiciones en las reglas. 2. Aplicar una "
                        "ronda estructurada tipo **Delphi** sobre casos históricos reales con resultado conocido. 3. Si "
                        "persiste incertidumbre epistémica legítima, modelarla probabilísticamente o con intervalos difusos "
                        "en lugar de imponer un umbral rígido artificial."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="3.d-q1",
                    subtopic_id="3.d",
                    question_type="Selección múltiple",
                    prompt="¿Qué se conoce como el 'cuello de botella de la adquisición del conocimiento'?",
                    options=[
                        "La velocidad limitada de los procesadores al ejecutar reglas.",
                        "La dificultad de extraer, verbalizar, estructurar y validar el conocimiento experto (a menudo tácito) para codificarlo en un sistema.",
                        "La falta de espacio en disco para guardar hechos.",
                        "La incompatibilidad entre Python y SQL.",
                    ],
                    correct_index=1,
                    explanation="Transformar pericia humana tácita y compleja en modelos formales completos y consistentes es históricamente la etapa más lenta y costosa.",
                ),
                Question(
                    id="3.d-q2",
                    subtopic_id="3.d",
                    question_type="Selección múltiple",
                    prompt="¿Qué técnica de elicitación consiste en pedir al experto que verbalice su razonamiento mientras resuelve un caso concreto real?",
                    options=[
                        "Card Sorting.",
                        "Análisis de protocolos (Think-Aloud).",
                        "Minería de asociación Apriori.",
                        "Normalización de bases de datos.",
                    ],
                    correct_index=1,
                    explanation="El protocolo 'Think-Aloud' captura la secuencia real de operaciones mentales en lugar de racionalizaciones teóricas posteriores.",
                ),
                Question(
                    id="3.d-q3",
                    subtopic_id="3.d",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es la diferencia entre Verificación y Validación (V&V) en una Base de Conocimiento?",
                    options=[
                        "Verificación comprueba consistencia interna/formal (sin contradicciones ni ciclos); Validación comprueba que las salidas sean correctas frente al mundo real/casos de referencia.",
                        "Verificación se hace con usuarios finales y Validación solo revisando sintaxis.",
                        "Son estrictamente sinónimos.",
                        "Validación solo aplica a algoritmos de búsqueda.",
                    ],
                    correct_index=0,
                    explanation="Verificación = 'construir el sistema correctamente' (propiedades lógicas); Validación = 'construir el sistema correcto' (exactitud en el dominio).",
                ),
                Question(
                    id="3.d-q4",
                    subtopic_id="3.d",
                    question_type="Cálculo / Traza",
                    prompt="Si en una KB existen las reglas R1: (P → Q) y R2: (P ∧ R → Q), ¿qué anomalía de verificación ocurre?",
                    options=[
                        "Contradicción directa.",
                        "Subsunción (R2 es redundante respecto a R1).",
                        "Ciclo infinito.",
                        "Variable huérfana.",
                    ],
                    correct_index=1,
                    explanation="Siempre que las premisas de R2 son verdaderas, las de R1 ya son verdaderas y producen la misma conclusión Q.",
                ),
                Question(
                    id="3.d-q5",
                    subtopic_id="3.d",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: El aprendizaje automático inductivo (como árboles de decisión o ILP) puede utilizarse como técnica automatizada de adquisición de conocimiento desde datos históricos.",
                    options=["Verdadero", "Falso"],
                    correct_index=0,
                    explanation="Verdadero. La adquisición automática induce reglas o estructuras simbólicas a partir de ejemplos etiquetados, que luego son depuradas por expertos.",
                ),
            ],
        ),
        # ------------------------------------------------------------------
        # 3.e Representación del conocimiento
        # ------------------------------------------------------------------
        Subtopic(
            id="3.e",
            code="3.e",
            title="Representación del conocimiento",
            summary=(
                "Propiedades de un buen esquema de representación, compromiso fundamental entre "
                "expresividad y tratabilidad inferencial, ingeniería ontológica y supuestos de mundo abierto vs. cerrado."
            ),
            learning_objectives=[
                "Evaluar formalismos de representación según adecuación representacional, adecuación inferencial, eficiencia y facilidad de adquisición.",
                "Analizar el trade-off fundamental entre poder expresivo e intratabilidad computacional (Levesque & Brachman).",
                "Distinguir la Hipótesis de Mundo Cerrado (CWA) de la Hipótesis de Mundo Abierto (OWA).",
                "Comprender el rol de las ontologías formales (clases, propiedades, axiomas) en la representación del conocimiento.",
            ],
            theory_markdown="""
### 1. ¿Qué es la Representación del Conocimiento (KR)?
Según Davis, Shrobe y Szolovits (1993), una representación del conocimiento cumple cinco roles: es un **sustituto** del mundo real, un conjunto de **compromisos ontológicos**, una teoría fragmentaria de **razonamiento inteligente**, un medio para el **cómputo eficiente** y un medio de **expresión humana**.

### 2. Propiedades de una Buena Representación
1. **Adecuación representacional:** capacidad de expresar todo el conocimiento relevante del dominio (objetos, relaciones, tiempo, incertidumbre, causalidad).
2. **Adecuación inferencial:** capacidad de manipular las estructuras representadas para derivar conocimiento nuevo implícito.
3. **Eficiencia inferencial:** permitir incorporar información de control para guiar la inferencia sin explosión combinatoria.
4. **Eficiencia adquisicional:** facilitar la inserción y actualización del conocimiento por humanos o algoritmos.

### 3. El Trade-off Fundamental: Expresividad vs. Tratabilidad
Un teorema central en KR (Brachman & Levesque) establece que existe una tensión inevitable entre **cuán expresivo** es un lenguaje y **cuán rápido (o decidible)** es razonar con él:
- **Lógica Proposicional:** decidible (NP-completo / co-NP), pero poco expresiva (no cuantifica sobre objetos).
- **Lógicas Descriptivas (DL / OWL-DL):** equilibrio diseñado para ontologías; suficientemente expresivas y **decidibles**.
- **Lógica de Primer Orden (FOL):** alta expresividad, pero solo **semidecidible** (indecidible en general).

### 4. Mundo Cerrado (CWA) vs. Mundo Abierto (OWA) y Ontologías
- **CWA (*Closed-World Assumption*):** todo hecho no presente en la KB (o no derivable) se asume **falso** (típico en bases de datos SQL y Prolog con negación por fallo).
- **OWA (*Open-World Assumption*):** la ausencia de un hecho significa **desconocido**, no falso (estándar en la Web Semántica / OWL y entornos incompletos).
- **Ontología formal (Gruber, 1993):** «especificación formal y explícita de una conceptualización compartida», compuesta por **clases (conceptos)**, **instancias (individuos)**, **relaciones/propiedades** y **axiomas** (restricciones lógicas de dominio, rango, cardinalidad y disyunción).
""",
            key_formulas=[
                {
                    "name": "Estructura Formal de una Ontología",
                    "latex": r"\mathcal{O} = \langle C, R, I, A \rangle",
                    "description": "Conjuntos de Clases (C), Relaciones/Propiedades (R), Instancias (I) y Axiomas lógicos (A).",
                },
            ],
            case_study={
                "title": "Ontología Clínica SNOMED-CT y Web Semántica (OWL 2)",
                "body": (
                    "SNOMED-CT modela más de 350,000 conceptos clínicos mediante una Lógica Descriptiva polinomial ($\mathcal{EL}^{++}$). "
                    "Esta elección deliberada sacrifica operadores lógicos extremadamente costosos para garantizar que un "
                    "razonador clasifique toda la jerarquía médica automáticamente en segundos sin perder rigor formal."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="3.e-sol-1",
                    title="Consecuencias prácticas de CWA vs. OWA",
                    category="Teórico / Analítico",
                    statement=(
                        "Una base de conocimiento contiene únicamente el hecho `Vuelo(SCL, LIM)`. "
                        "Si consultamos `¿Existe un vuelo de SCL a MAD?`, compare la respuesta bajo CWA y bajo OWA."
                    ),
                    steps=[
                        "1. Bajo CWA (Hipótesis de Mundo Cerrado, ej. base de datos completa de una aerolínea): como `Vuelo(SCL, MAD)` no figura en la tabla, el sistema concluye **Falso (NO existe)**.",
                        "2. Bajo OWA (Hipótesis de Mundo Abierto, ej. grafo de conocimiento web incompleto): la ausencia del hecho no demuestra inexistencia; el sistema responde **Desconocido** a menos que exista un axioma explícito de negación o clausura.",
                    ],
                    final_answer="CWA responde 'Falso'; OWA responde 'Desconocido'. Elegir el supuesto incorrecto produce falsos negativos críticos en entornos incompletos.",
                ),
                SolvedExercise(
                    id="3.e-sol-2",
                    title="Equilibrio entre expresividad y complejidad en la selección de lenguaje KR",
                    category="Teórico / Analítico",
                    statement="Un sistema debe responder consultas taxonómicas sobre 200,000 productos en < 50 ms. ¿Elegiría Lógica de Primer Orden completa o una Lógica Descriptiva tractable (OWL 2 EL/RL)?",
                    steps=[
                        "1. FOL general es semidecidible: una consulta falsa podría no terminar nunca o requerir tiempo prohibitivo.",
                        "2. Los perfiles tratables de OWL 2 (como EL o RL) garantizan clasificación e inferencia en tiempo polinomial respecto al tamaño de la ontología.",
                        "3. Dado el requisito estricto de latencia y el foco taxonómico, OWL 2 EL/RL ofrece el punto óptimo en la frontera expresividad/tratabilidad.",
                    ],
                    final_answer="OWL 2 EL/RL (Lógica Descriptiva polinomial), porque asegura decidibilidad y tiempos de respuesta acotados.",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="3.e-prop-1",
                    title="Detección de inconsistencia mediante axiomas ontológicos",
                    difficulty="Intermedio",
                    statement=(
                        "En una ontología universitaria tenemos: `Estudiante ⊑ Persona`, `Profesor ⊑ Persona`, "
                        "`Disjoint(Pregrado, Doctorado)`, y los hechos `Pregrado(Ana)` y `Doctorado(Ana)`. "
                        "¿Qué concluye un razonador ontológico y cómo ayuda esto a la calidad de datos?"
                    ),
                    hints=[
                        "Observe el axioma de disyunción entre Pregrado y Doctorado.",
                    ],
                    solution=(
                        "El razonador detecta una **ontología inconsistente** (contradicción lógica), pues el individuo `Ana` "
                        "pertenece simultáneamente a dos clases declaradas disjuntas. Esto actúa como un mecanismo automático "
                        "de control de calidad semántica mucho más potente que la simple validación de tipos sintácticos."
                    ),
                ),
                ProposedExercise(
                    id="3.e-prop-2",
                    title="El Problema del Marco (Frame Problem) en representación de acciones",
                    difficulty="Avanzado",
                    statement=(
                        "Explique qué es el Problema del Marco (McCarthy & Hayes) al representar acciones que modifican "
                        "un mundo dinámico en lógica, y cómo el enfoque de axiomas de estado sucesor lo mitiga."
                    ),
                    hints=[
                        "Cuando un robot mueve una taza, ¿qué ocurre con el color de las paredes, la posición de las sillas y otros 10,000 hechos no afectados?",
                    ],
                    solution=(
                        "El **Problema del Marco** consiste en representar de forma concisa todo aquello que **NO cambia** "
                        "al ejecutar una acción, sin escribir $O(|\\text{acciones}| \\times |\\text{fluentes}|)$ axiomas "
                        "explícitos de inercia. Los **axiomas de estado sucesor** (Reiter) resuelven esto expresando, para "
                        "cada fluente $F$, una única equivalencia: $F$ es cierto tras la acción $a$ si y solo si $a$ lo hace "
                        "cierto, o ya era cierto y $a$ no lo hace falso."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="3.e-q1",
                    subtopic_id="3.e",
                    question_type="Selección múltiple",
                    prompt="¿Qué describe el trade-off fundamental de Brachman & Levesque en Representación del Conocimiento?",
                    options=[
                        "A mayor expresividad de un lenguaje formal, mayor suele ser la complejidad computacional (incluso indecidibilidad) del razonamiento.",
                        "Los lenguajes más expresivos son siempre los más rápidos de procesar.",
                        "La expresividad depende únicamente del tamaño del disco duro.",
                        "Solo los lenguajes gráficos son expresivos.",
                    ],
                    correct_index=0,
                    explanation="Incrementar el poder expresivo introduce constructores lógicos que elevan la complejidad inferencial desde polinomial hasta NP, EXPTIME o indecidible.",
                ),
                Question(
                    id="3.e-q2",
                    subtopic_id="3.e",
                    question_type="Selección múltiple",
                    prompt="Bajo la Hipótesis de Mundo Abierto (OWA), si una afirmación P no está en la KB ni se deduce de ella, el sistema concluye que P es:",
                    options=["Verdadera.", "Falsa.", "Desconocida.", "Contradictoria."],
                    correct_index=2,
                    explanation="OWA asume que el conocimiento disponible puede ser incompleto: no saber que P es cierto no implica que P sea falso.",
                ),
                Question(
                    id="3.e-q3",
                    subtopic_id="3.e",
                    question_type="Selección múltiple",
                    prompt="Según la definición clásica de Gruber, ¿qué es una ontología en Inteligencia Artificial?",
                    options=[
                        "Una red neuronal recurrente entrenada con texto.",
                        "Una especificación formal y explícita de una conceptualización compartida (clases, relaciones, individuos y axiomas).",
                        "Un diagrama de flujo de código Python.",
                        "Un algoritmo de búsqueda heurística.",
                    ],
                    correct_index=1,
                    explanation="Las ontologías formalizan el vocabulario y las restricciones lógicas de un dominio para permitir interoperabilidad e inferencia automática.",
                ),
                Question(
                    id="3.e-q4",
                    subtopic_id="3.e",
                    question_type="Caso aplicado",
                    prompt="Una base de datos SQL de inventario asume que si un producto no aparece en la tabla `Stock`, entonces no hay unidades disponibles. ¿Qué supuesto está aplicando?",
                    options=[
                        "Hipótesis de Mundo Abierto (OWA).",
                        "Hipótesis de Mundo Cerrado (CWA).",
                        "Lógica difusa de Sugeno.",
                        "Razonamiento por analogía.",
                    ],
                    correct_index=1,
                    explanation="Las bases de datos relacionales clásicas operan bajo CWA: ausencia de tupla equivale a falsedad.",
                ),
                Question(
                    id="3.e-q5",
                    subtopic_id="3.e",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: Las Lógicas Descriptivas (base de OWL) fueron diseñadas específicamente para ofrecer un compromiso decidible entre la lógica proposicional y la lógica de primer orden completa.",
                    options=["Verdadero", "Falso"],
                    correct_index=0,
                    explanation="Verdadero. Las Lógicas Descriptivas restringen deliberadamente la sintaxis de FOL para conservar decidibilidad y razonadores eficientes.",
                ),
            ],
        ),
        # ------------------------------------------------------------------
        # 3.f Sistemas basados en reglas, redes semánticas y marcos
        # ------------------------------------------------------------------
        Subtopic(
            id="3.f",
            code="3.f",
            title="Sistemas basados en reglas, redes semánticas y marcos",
            summary=(
                "Formalismos simbólicos clásicos y su vigencia en grafos de conocimiento: reglas de "
                "producción (algoritmo Rete y resolución de conflictos), redes semánticas (herencia y excepciones) y marcos (frames, slots, facetas y demonios)."
            ),
            learning_objectives=[
                "Modelar conocimiento de dominio mediante reglas de producción, redes semánticas y marcos (frames).",
                "Explicar el ciclo emparejar-seleccionar-actuar y las estrategias de resolución de conflictos en sistemas de reglas.",
                "Gestionar la herencia múltiple, valores por defecto y excepciones en redes semánticas y marcos.",
                "Comparar las fortalezas y debilidades de cada formalismo simbólico.",
            ],
            theory_markdown="""
### 1. Sistemas Basados en Reglas de Producción
Representan conocimiento procedimental y heurístico mediante pares condición-acción:
$$\\text{SI } (C_1 \\land C_2 \\land \\dots \\land C_k) \\text{ ENTONCES } (A_1, \\dots, A_m)$$
Operan mediante el ciclo **Emparejar – Resolver Conflictos – Actuar** (*Match–Resolve–Act*). Cuando múltiples reglas coinciden con la Memoria de Trabajo (conjunto de conflicto), se aplican estrategias de **resolución de conflictos**:
- **Refractariedad:** no disparar dos veces la misma regla sobre los mismos hechos.
- **Especificidad:** priorizar la regla con más condiciones (más específica) sobre la general.
- **Recencia:** priorizar reglas que coinciden con los hechos más recientemente añadidos.
- **Prioridad explícita (*Salience*):** peso asignado por el ingeniero del conocimiento.

Para escalar a miles de reglas, motores como CLIPS y Drools emplean el **algoritmo Rete** (Forgy, 1982), que compila las condiciones en una red discriminativa con memoria incremental, evitando reevaluar todas las reglas desde cero en cada ciclo.

### 2. Redes Semánticas (Quillian, 1968)
Representan conocimiento declarativo como un **grafo dirigido etiquetado** $G = (V, E)$ donde los nodos son conceptos o instancias y las aristas son relaciones semánticas (especialmente `es-un` / `is-a` para taxonomía y `parte-de` / `part-of` para composición).
- **Herencia de propiedades:** un subconcepto hereda automáticamente propiedades de sus superclases, reduciendo redundancia.
- **Excepciones y herencia múltiple:** permiten sobreescribir valores por defecto (ej. `Pingüino es-un Ave`, `Ave puede-volar = Sí`, pero `Pingüino puede-volar = No`). La herencia múltiple (ej. el «diamante de Nixon») puede producir ambigüedades que requieren reglas de prioridad o distancia inferencial.
- Su evolución moderna son los **Grafos de Conocimiento (RDF/Wikidata/Neo4j)** basados en tripletas `(Sujeto, Predicado, Objeto)`.

### 3. Marcos (*Frames*, Minsky 1975)
Un **marco** agrupa todo el conocimiento estructurado sobre un objeto, situación o concepto estereotípico en una unidad modular similar a una clase/objeto orientada a datos, compuesta por:
- **Ranuras (*Slots*):** atributos o relaciones del concepto (incluyendo punteros `AKO` *a-kind-of* e `ISA` para herencia).
- **Facetas (*Facets*):** metadatos asociados a cada slot: `value`, `default`, `range/type`, `cardinality`.
- **Adjuntos procedimentales (*Demons*):** procedimientos disparados automáticamente ante eventos: `if-needed` (calcula un valor bajo demanda), `if-added` (propaga efectos al escribir) e `if-removed` (limpia dependencias).
""",
            key_formulas=[
                {
                    "name": "Tripleta de Red Semántica / Grafo de Conocimiento",
                    "latex": r"t = \langle s, p, o \rangle \in V \times R \times V",
                    "description": "Representación elemental (sujeto, predicado, objeto) que escala a grafos de millones de nodos.",
                },
            ],
            pseudocode="""MARCO Paciente_UCI:
    AKO: Paciente
    frecuencia_cardiaca:  [rango: (20, 240), unidad: "lpm"]
    presion_media:        [if-needed: calcular_PAM(sistolica, diastolica)]
    nivel_alerta:         [default: "Estable", if-added: notificar_enfermeria()]""",
            case_study={
                "title": "Grafos de Conocimiento Empresariales + Motor de Reglas (Fraud Detection)",
                "body": (
                    "En detección de fraude financiero, las relaciones entre cuentas, dispositivos, direcciones y comercios "
                    "se representan como una red semántica moderna (grafo de conocimiento), mientras que las políticas de "
                    "bloqueo e investigación se codifican como reglas de producción ejecutadas sobre el grafo."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="3.f-sol-1",
                    title="Resolución de conflictos por especificidad y herencia con excepciones",
                    category="Teórico / Analítico",
                    statement=(
                        "En una red semántica tenemos: `Ave → vuela: Sí (default)`, `Pingüino is-a Ave`, "
                        "`Pingüino → vuela: No`, `Pingu instance-of Pingüino`. Además, en un sistema de reglas se "
                        "disparan simultáneamente R1: `Ave(x) → Vuela(x)` y R2: `Ave(x) ∧ Pingüino(x) → ¬Vuela(x)`. "
                        "Explique cómo ambos formalismos resuelven el caso para `Pingu`."
                    ),
                    steps=[
                        "1. En la red semántica: la búsqueda de la propiedad `vuela` parte desde `Pingu` hacia arriba (`Pingüino` → `Ave`). Encuentra primero `vuela: No` en `Pingüino` (distancia inferencial menor) y sobreescribe el default de `Ave`.",
                        "2. En el sistema de reglas: aplicando la estrategia de **especificidad**, R2 tiene 2 condiciones (estrictamente más específica que R1 con 1 condición), por lo que R2 gana el conflicto y concluye `¬Vuela(Pingu)`.",
                    ],
                    final_answer="Ambos formalismos concluyen correctamente que `Pingu` no vuela: la red semántica por herencia con sobreescritura más cercana y las reglas por estrategia de especificidad.",
                ),
                SolvedExercise(
                    id="3.f-sol-2",
                    title="Diseño de un Marco (Frame) con facetas y demonios",
                    category="Práctico / Algorítmico",
                    statement="Modele el concepto `Batería_Litio` como un marco en Python con herencia de `Componente_Eléctrico`, valor por defecto de voltaje nominal, validación de rango y un demonio `if-needed` para calcular la energía almacenada (Wh = V × Ah).",
                    steps=[
                        "1. Definir marco padre `Componente_Eléctrico` con slot `fabricante` y `estado = 'Operativo'` (default).",
                        "2. Definir marco `Batería_Litio` con `AKO = Componente_Eléctrico`, slots `voltaje_v` (default 3.7), `capacidad_ah` y demonio `energia_wh` calculado dinámicamente.",
                        "3. Al consultar `energia_wh` si no está fijado explícitamente, se dispara el procedimiento `if-needed`.",
                    ],
                    final_answer="El marco encapsula datos, herencia, defaults y comportamiento reactivo en una sola estructura modular.",
                    code="""class Frame:
    def __init__(self, name, parent=None, slots=None, demons=None):
        self.name, self.parent = name, parent
        self.slots = slots or {}
        self.demons = demons or {}

    def get(self, slot):
        if slot in self.slots:
            return self.slots[slot]
        if slot in self.demons:
            return self.demons[slot](self)  # Demonio if-needed
        return self.parent.get(slot) if self.parent else None

comp = Frame("Componente_Electrico", slots={"estado": "Operativo"})
bat = Frame(
    "Bateria_Litio",
    parent=comp,
    slots={"voltaje_v": 3.7, "capacidad_ah": 5.0},
    demons={"energia_wh": lambda f: f.get("voltaje_v") * f.get("capacidad_ah")},
)
print("Estado heredado:", bat.get("estado"), "| Energía (Wh):", bat.get("energia_wh"))""",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="3.f-prop-1",
                    title="El problema del diamante en herencia múltiple",
                    difficulty="Intermedio",
                    statement=(
                        "Considere el clásico 'Diamante de Nixon': `Cuáquero → Pacifista(Sí)`, `Republicano → Pacifista(No)`, "
                        "`Nixon is-a Cuáquero`, `Nixon is-a Republicano`. Explique por qué la distancia inferencial no "
                        "resuelve esta ambigüedad y proponga dos mecanismos de solución."
                    ),
                    hints=[
                        "Ambos caminos desde Nixon hacia Pacifista tienen exactamente longitud 2.",
                    ],
                    solution=(
                        "Dado que ambas superclases están a igual distancia (1 salto), la herencia estándar entra en conflicto "
                        "irresoluble (inferencia escéptica = indeterminado). Soluciones: (1) imponer un **orden explícito de "
                        "precedencia de clases** (como C3 linearization en Python MRO), o (2) expresar la propiedad de forma "
                        "explícita en la instancia/subclase específica o modelarla probabilísticamente."
                    ),
                ),
                ProposedExercise(
                    id="3.f-prop-2",
                    title="¿Por qué el algoritmo Rete acelera dramáticamente los sistemas de reglas?",
                    difficulty="Avanzado",
                    statement=(
                        "Explique las dos observaciones empíricas en las que se basa el algoritmo Rete (redundancia temporal "
                        "y similitud estructural) para evitar el costo $O(|\\text{Reglas}| \\times |\\text{Hechos}|^k)$ en cada ciclo."
                    ),
                    hints=[
                        "¿Cuántos hechos cambian típicamente en la Memoria de Trabajo entre un ciclo y el siguiente?",
                        "¿Comparten muchas reglas condiciones similares en sus antecedentes?",
                    ],
                    solution=(
                        "1. **Redundancia temporal:** en cada ciclo solo cambian muy pocos hechos de la Memoria de Trabajo; "
                        "Rete guarda los emparejamientos parciales en nodos de memoria (alfa/beta) y solo propaga los cambios (deltas). "
                        "2. **Similitud estructural:** múltiples reglas comparten subcondiciones idénticas; Rete fusiona esos "
                        "nodos de prueba en un grafo acíclico compartido para evaluar cada condición una sola vez."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="3.f-q1",
                    subtopic_id="3.f",
                    question_type="Selección múltiple",
                    prompt="En un sistema basado en reglas, ¿qué estrategia de resolución de conflictos prioriza la regla con mayor número de condiciones coincidentes?",
                    options=["Recencia.", "Especificidad.", "Refractariedad.", "Aleatorización uniforme."],
                    correct_index=1,
                    explanation="La especificidad favorece reglas más detalladas (ej. excepciones) frente a reglas generales.",
                ),
                Question(
                    id="3.f-q2",
                    subtopic_id="3.f",
                    question_type="Selección múltiple",
                    prompt="¿Qué es un 'demonio' (procedural attachment) tipo `if-needed` en la representación por Marcos (Frames)?",
                    options=[
                        "Un error de sintaxis que detiene la inferencia.",
                        "Un procedimiento asociado a un slot que se ejecuta automáticamente para calcular su valor cuando alguien lo solicita y no está almacenado.",
                        "Una regla que borra la memoria de trabajo.",
                        "Un enlace de herencia múltiple prohibido.",
                    ],
                    correct_index=1,
                    explanation="Los demonios `if-needed` permiten evaluación perezosa (cálculo bajo demanda) dentro de los slots de un marco.",
                ),
                Question(
                    id="3.f-q3",
                    subtopic_id="3.f",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es la ventaja principal del algoritmo Rete en sistemas de reglas de gran escala?",
                    options=[
                        "Convierte reglas lógicas en redes neuronales convolucionales.",
                        "Evita reevaluar todas las reglas contra todos los hechos en cada ciclo guardando emparejamientos parciales y compartiendo condiciones comunes.",
                        "Elimina la necesidad de resolución de conflictos.",
                        "Garantiza que no existan contradicciones en la KB.",
                    ],
                    correct_index=1,
                    explanation="Rete explota la redundancia temporal y la similitud estructural entre reglas sacrificando algo de memoria por enorme velocidad.",
                ),
                Question(
                    id="3.f-q4",
                    subtopic_id="3.f",
                    question_type="Caso aplicado",
                    prompt="Si necesitas representar conocimiento altamente estructurado sobre entidades estereotípicas con atributos por defecto, rangos de validación y herencia taxonómica, ¿qué formalismo resulta más natural?",
                    options=[
                        "Marcos (Frames) u Ontologías orientadas a clases.",
                        "Lógica proposicional plana sin variables.",
                        "Un vector de números sin etiquetas.",
                        "Solo búsqueda en profundidad.",
                    ],
                    correct_index=0,
                    explanation="Los marcos fueron creados por Minsky precisamente para encapsular atributos, facetas, valores por defecto y herencia de conceptos estereotípicos.",
                ),
                Question(
                    id="3.f-q5",
                    subtopic_id="3.f",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: En una red semántica, una subclase nunca puede sobreescribir una propiedad heredada por defecto de su superclase.",
                    options=["Verdadero", "Falso"],
                    correct_index=1,
                    explanation="Falso. La sobreescritura de valores por defecto (herencia no monótona o por defecto) es una característica fundamental para modelar excepciones como 'Pingüino no vuela'.",
                ),
            ],
        ),
    ],
)
