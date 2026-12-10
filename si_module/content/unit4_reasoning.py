"""Unidad 4: Razonamiento Artificial (Subtemas 4.a a 4.e)."""

from __future__ import annotations

from ..models import ProposedExercise, Question, SolvedExercise, Subtopic, Unit

UNIT_4 = Unit(
    id="U4",
    number=4,
    title="Razonamiento Artificial",
    description=(
        "Agentes lógicos y deducción formal en lógica proposicional y de primer orden, "
        "cuantificación matemática de la incertidumbre, razonamiento probabilístico y redes "
        "bayesianas (integrado con el motor `bayes_reasoning.py`), y lógica difusa / razonamiento aproximado."
    ),
    subtopics=[
        # ------------------------------------------------------------------
        # 4.a Agentes lógicos
        # ------------------------------------------------------------------
        Subtopic(
            id="4.a",
            code="4.a",
            title="Agentes lógicos",
            summary=(
                "Arquitectura de agentes basados en conocimiento (TELL/ASK), sintaxis vs. semántica, "
                "implicación lógica (entailment), corrección (soundness), completitud y el Mundo de Wumpus."
            ),
            learning_objectives=[
                "Diseñar el ciclo TELL/ASK de un agente lógico que razona sobre un entorno parcialmente observable.",
                "Distinguir formalmente entre implicación semántica (KB ⊨ α) y derivación sintáctica (KB ⊢_i α).",
                "Explicar las propiedades de corrección (soundness) y completitud de un algoritmo de inferencia.",
                "Aplicar deducción sobre modelos en el entorno de referencia del Mundo de Wumpus.",
            ],
            theory_markdown="""
### 1. Arquitectura de un Agente Basado en Conocimiento (TELL / ASK)
Un **agente lógico** mantiene una **Base de Conocimiento (KB)** compuesta por sentencias escritas en un lenguaje de representación formal. Interactúa con su KB mediante dos operaciones primitivas:
- **`TELL(KB, sentencia)`:** incorpora nuevas percepciones o acciones ejecutadas a la KB.
- **`ASK(KB, consulta)`:** deduce si una acción es segura o óptima a partir de todo lo que se desprende de la KB.

Este enfoque permite combinar conocimiento general del entorno con percepciones locales parciales para deducir propiedades ocultas del mundo (como en el **Mundo de Wumpus**).

### 2. Sintaxis, Semántica e Implicación Lógica (*Entailment*)
- **Sintaxis:** define qué cadenas de símbolos son sentencias bien formadas (ej. $P_{1,2} \\lor P_{2,1}$).
- **Semántica:** define el valor de verdad de cada sentencia respecto a cada **modelo** $m$ (mundo posible o asignación de verdad). Denotamos $M(\\alpha)$ al conjunto de todos los modelos donde $\\alpha$ es verdadera.
- **Implicación lógica ($KB \\models \\alpha$):** $KB$ implica lógicamente a $\\alpha$ si y solo si en **todo modelo** donde $KB$ es verdadera, $\\alpha$ también es verdadera:
  $$KB \\models \\alpha \\iff M(KB) \\subseteq M(\\alpha)$$

### 3. Inferencia, Corrección (*Soundness*) y Completitud
Un algoritmo de inferencia $i$ opera sintácticamente derivando sentencias ($KB \\vdash_i \\alpha$). Exigimos dos metateoremas fundamentales:
1. **Corrección (*Soundness* / Preserva la verdad):** si $KB \\vdash_i \\alpha$, entonces $KB \\models \\alpha$ (el algoritmo nunca inventa conclusiones falsas).
2. **Completitud:** si $KB \\models \\alpha$, entonces $KB \\vdash_i \\alpha$ (el algoritmo es capaz de demostrar toda consecuencia verdadera).

### 4. El Mundo de Wumpus como Banco de Pruebas
En una grilla $4 \\times 4$ parcialmente observable con pozos (que emiten *Brisa* en casillas adyacentes) y un monstruo Wumpus (que emite *Hedor*), el agente percibe inicialmente `¬Brisa(1,1)` y `¬Hedor(1,1)`, deduciendo con **certeza lógica** que `(1,2)` y `(2,1)` son seguras. Al avanzar a `(2,1)` y percibir `Brisa`, deduce `Pozo(2,2) ∨ Pozo(3,1)`; si luego visita `(1,2)` y percibe `¬Brisa`, refuta `Pozo(2,2)` y deduce inexorablemente `Pozo(3,1)`.
""",
            key_formulas=[
                {
                    "name": "Definición Semántica de Entailment",
                    "latex": r"KB \models \alpha \iff M(KB) \subseteq M(\alpha)",
                    "description": "α es consecuencia lógica de KB si todos los mundos consistentes con KB hacen verdadera a α.",
                },
                {
                    "name": "Equivalencia por Insatisfacibilidad (Reducción al Absurdo)",
                    "latex": r"KB \models \alpha \iff (KB \land \neg\alpha) \text{ es insatisfacible}",
                    "description": "Fundamento teórico de la prueba por refutación y los solucionadores SAT.",
                },
            ],
            pseudocode="""FUNCIÓN Agente-Lógico(percepción):
    persistente: KB, t ← 0
    TELL(KB, Construir-Sentencia-Percepción(percepción, t))
    acción ← ASK(KB, Construir-Consulta-Acción(t))
    TELL(KB, Construir-Sentencia-Acción(acción, t))
    t ← t + 1
    RETORNAR acción""",
            case_study={
                "title": "Verificación Formal de Sistemas Ferroviarios y Protocolos Críticos",
                "body": (
                    "En sistemas de señalización ferroviaria (enclavamientos), un agente lógico codifica las reglas de "
                    "seguridad (ej. 'nunca autorizar dos trenes en el mismo cantón') como una KB y demuestra mediante "
                    "solucionadores SAT/SMT que ninguna transición permitida viola los invariantes de seguridad."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="4.a-sol-1",
                    title="Verificación de Entailment por comprobación de modelos en el Mundo de Wumpus",
                    category="Teórico / Analítico",
                    statement=(
                        "Considere las variables proposicionales P12, P22, P31 (existencia de pozo). La KB contiene: "
                        "`¬P12`, `P12 ∨ P22 ∨ P31` y `¬P22`. Verifique por enumeración de modelos si `KB ⊨ P31`."
                    ),
                    steps=[
                        "1. Existen 2^3 = 8 modelos posibles para (P12, P22, P31).",
                        "2. Restricción `¬P12` elimina los 4 modelos con P12=True (quedan 4).",
                        "3. Restricción `¬P22` elimina los 2 modelos con P22=True (quedan (F,F,F) y (F,F,T)).",
                        "4. Restricción `P12 ∨ P22 ∨ P31` elimina (F,F,F). Único modelo en M(KB): (P12=F, P22=F, P31=T).",
                        "5. Como en el único modelo de M(KB) se cumple P31=T, tenemos M(KB) ⊆ M(P31).",
                    ],
                    final_answer="Sí, KB ⊨ P31 está demostrado semánticamente.",
                    code="""from itertools import product
modelos_kb = []
for p12, p22, p31 in product([False, True], repeat=3):
    kb = (not p12) and (p12 or p22 or p31) and (not p22)
    if kb:
        modelos_kb.append((p12, p22, p31))
print("M(KB):", modelos_kb, "| ¿KB |= P31?:", all(m[2] for m in modelos_kb))""",
                ),
                SolvedExercise(
                    id="4.a-sol-2",
                    title="Relación entre validez, satisfacibilidad y entailment",
                    category="Teórico / Analítico",
                    statement="Demuestre que `KB ⊨ α` es equivalente a que la sentencia `(KB ⇒ α)` sea válida (tautología).",
                    steps=[
                        "1. `(KB ⇒ α)` es falsa en un modelo m si y solo si `KB` es verdadera en m y `α` es falsa en m.",
                        "2. Por tanto, `(KB ⇒ α)` es verdadera en todos los modelos (válida) si y solo si no existe ningún modelo donde `KB` sea verdadera y `α` falsa.",
                        "3. Eso significa exactamente que todo modelo de `KB` es modelo de `α`: M(KB) ⊆ M(α), que es la definición de `KB ⊨ α`.",
                    ],
                    final_answer="Queda demostrado el Teorema de la Deducción: KB ⊨ α ⟺ ⊨ (KB ⇒ α).",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="4.a-prop-1",
                    title="Límite de la comprobación exhaustiva de modelos (TT-Entails)",
                    difficulty="Básico",
                    statement=(
                        "Si un entorno industrial requiere 50 proposiciones booleanas para describir sensores y válvulas, "
                        "¿por qué el algoritmo de comprobación por tabla de verdad (`TT-Entails`) es computacionalmente inviable?"
                    ),
                    hints=[
                        "Calcule 2^50 y compárelo con operaciones por segundo de una CPU moderna (~10^9/s).",
                    ],
                    solution=(
                        "Con $n=50$ símbolos existen $2^{50} \\approx 1.12 \\times 10^{15}$ modelos. Aun evaluando $10^9$ "
                        "modelos por segundo tomaría más de 13 días una sola consulta. Por ello se requieren métodos "
                        "sintácticos como resolución, encadenamiento en cláusulas de Horn o solucionadores SAT modernos (DPLL/CDCL)."
                    ),
                ),
                ProposedExercise(
                    id="4.a-prop-2",
                    title="Monotonicidad de la lógica clásica y su limitación",
                    difficulty="Intermedio",
                    statement=(
                        "La lógica clásica es monótona: si $KB \\models \\alpha$, entonces $KB \\cup \\{\\beta\\} \\models \\alpha$. "
                        "Explique por qué esta propiedad dificulta modelar el razonamiento de sentido común con excepciones."
                    ),
                    hints=[
                        "Piense en concluir 'Vuela(Tweety)' al saber 'Ave(Tweety)' y luego recibir el nuevo hecho 'Pingüino(Tweety)'.",
                    ],
                    solution=(
                        "En lógica monótona, añadir nueva información jamás puede invalidar una conclusión previa (si se "
                        "agrega un hecho contradictorio con una regla universal, la KB entera se vuelve inconsistente y "
                        "deduce cualquier cosa por el principio de explosión). Modelar creencias revisables requiere "
                        "**lógicas no monótonas** (razonamiento por defecto) o **razonamiento probabilístico**."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="4.a-q1",
                    subtopic_id="4.a",
                    question_type="Selección múltiple",
                    prompt="¿Qué significa formalmente que un algoritmo de inferencia sea 'correcto' (sound)?",
                    options=[
                        "Que siempre termina en tiempo polinomial.",
                        "Que toda sentencia que logra derivar sintácticamente (KB ⊢ α) es efectivamente consecuencia lógica semántica (KB ⊨ α).",
                        "Que es capaz de derivar todas las sentencias verdaderas sin excepción.",
                        "Que nunca necesita operaciones TELL.",
                    ],
                    correct_index=1,
                    explanation="Soundness (corrección) garantiza que el algoritmo solo deriva verdades preservadas por la KB (nunca alucina conclusiones inválidas).",
                ),
                Question(
                    id="4.a-q2",
                    subtopic_id="4.a",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es la condición equivalente a KB ⊨ α en términos de satisfacibilidad?",
                    options=[
                        "(KB ∧ α) es insatisfacible.",
                        "(KB ∧ ¬α) es insatisfacible.",
                        "(KB ∨ α) es satisfacible.",
                        "(¬KB ∧ α) es válida.",
                    ],
                    correct_index=1,
                    explanation="Si no existe ningún modelo donde KB sea verdadero y α sea falso, entonces todo modelo de KB hace verdadero a α.",
                ),
                Question(
                    id="4.a-q3",
                    subtopic_id="4.a",
                    question_type="Cálculo / Traza",
                    prompt="Si M(KB) tiene exactamente 3 modelos y M(α) tiene 5 modelos tales que M(KB) ⊂ M(α), ¿se cumple KB ⊨ α?",
                    options=[
                        "Sí, porque todo modelo de KB pertenece también a M(α).",
                        "No, porque M(α) tiene más modelos que M(KB).",
                        "No, porque ambos conjuntos deberían ser exactamente iguales.",
                        "Solo si M(KB) es vacío.",
                    ],
                    correct_index=0,
                    explanation="La condición de entailment es precisamente la inclusión M(KB) ⊆ M(α); una KB más restrictiva implica más sentencias.",
                ),
                Question(
                    id="4.a-q4",
                    subtopic_id="4.a",
                    question_type="Caso aplicado",
                    prompt="En el Mundo de Wumpus, el agente está en (1,1) y percibe ¬Brisa. ¿Qué puede deducir con certeza?",
                    options=[
                        "Existe un pozo en (2,2).",
                        "No hay pozo en (1,2) ni en (2,1).",
                        "El oro está en (2,1).",
                        "No hay pozos en todo el tablero.",
                    ],
                    correct_index=1,
                    explanation="La regla física es B(1,1) ⇔ P(1,2) ∨ P(2,1). Al observar ¬B(1,1), se deduce ¬P(1,2) ∧ ¬P(2,1).",
                ),
                Question(
                    id="4.a-q5",
                    subtopic_id="4.a",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: Si una Base de Conocimiento en lógica clásica contiene una contradicción (M(KB) = ∅), entonces implica lógicamente cualquier sentencia α.",
                    options=["Verdadero", "Falso"],
                    correct_index=0,
                    explanation="Verdadero (Ex falso quodlibet / principio de explosión): el conjunto vacío es subconjunto de cualquier M(α), por lo que preservar consistencia en la KB es vital.",
                ),
            ],
        ),
        # ------------------------------------------------------------------
        # 4.b Razonamiento lógico
        # ------------------------------------------------------------------
        Subtopic(
            id="4.b",
            code="4.b",
            title="Razonamiento lógico",
            summary=(
                "Inferencia deductiva en Lógica Proposicional y Lógica de Primer Orden (FOL): "
                "forma normal conjuntiva (CNF), regla de resolución por refutación, cláusulas de Horn, "
                "encadenamiento hacia adelante/atrás y unificación."
            ),
            learning_objectives=[
                "Convertir sentencias lógicas a Forma Normal Conjuntiva (CNF) y aplicar resolución por refutación.",
                "Ejecutar encadenamiento hacia adelante y hacia atrás sobre cláusulas definidas (Horn) en tiempo lineal.",
                "Formular sentencias en Lógica de Primer Orden (cuantificadores ∀, ∃, predicados y funciones).",
                "Aplicar el algoritmo de Unificación (MGU) y Modus Ponens Generalizado en FOL.",
            ],
            theory_markdown="""
### 1. Razonamiento en Lógica Proposicional
Más allá de enumerar tablas de verdad, la deducción automatizada aplica reglas de inferencia sintácticas:
- **Modus Ponens:** de $\\alpha \\Rightarrow \\beta$ y $\\alpha$, inferir $\\beta$.
- **Resolución (Robinson, 1965):** dadas dos cláusulas $(l_1 \\lor \\dots \\lor l_k)$ y $(m_1 \\lor \\dots \\lor m_n)$ que contienen literales complementarios $l_i = \\neg m_j$, se infiere la cláusula resolvente eliminando ese par complementario.
  - **Prueba por refutación:** convertir $KB \\land \\neg \\alpha$ a **Forma Normal Conjuntiva (CNF)** y aplicar resolución iterativamente hasta derivar la **cláusula vacía** $\\square$ (contradicción). La resolución es **correcta y refutación-completa**.
- **Cláusulas de Horn y Encadenamiento:** una **cláusula definida** tiene exactamente un literal positivo ($P_1 \\land \\dots \\land P_k \\Rightarrow Q$). Sobre ellas, tanto el **encadenamiento hacia adelante** (*data-driven*) como el **encadenamiento hacia atrás** (*goal-driven*) son completos y corren en **tiempo lineal $O(|KB|)$**.
- **Solucionadores SAT modernos (DPLL / CDCL):** combinan búsqueda con retroceso, propagación unitaria, aprendizaje de cláusulas por conflicto y heurísticas de ramificación, resolviendo millones de variables en la práctica.

### 2. Lógica de Primer Orden (FOL) y Unificación
La lógica proposicional no puede generalizar sobre objetos sin repetir reglas para cada individuo. La **Lógica de Primer Orden (FOL)** añade **objetos, predicados, funciones y cuantificadores** ($\\forall, \\exists$):
$$\\forall x\\; (\\text{Agente}(x) \\land \\text{Racional}(x) \\Rightarrow \\text{MaximizaUtilidad}(x))$$

Para inferir en FOL sin instanciar todos los posibles términos del universo, se utiliza la **Unificación**: encontrar un **Unificador Más General (MGU)** $\\theta$ tal que $\\text{Subst}(\\theta, p) = \\text{Subst}(\\theta, q)$. Esto permite el **Modus Ponens Generalizado (GMP)** y la **Resolución en FOL** (previa estandarización de variables y Skolemización para eliminar $\\exists$).
""",
            key_formulas=[
                {
                    "name": "Regla de Resolución Proposicional",
                    "latex": r"\frac{\alpha \lor \beta, \quad \neg\beta \lor \gamma}{\alpha \lor \gamma}",
                    "description": "Única regla necesaria para un procedimiento correcto y completo por refutación sobre CNF.",
                },
                {
                    "name": "Unificación (MGU)",
                    "latex": r"\text{Unificar}(p, q) = \theta \iff p\theta = q\theta",
                    "description": "Sustitución más general de variables que hace sintácticamente idénticas dos expresiones lógicas.",
                },
            ],
            pseudocode="""FUNCIÓN Resolución-Proposicional(KB, alfa):
    cláusulas ← Convertir-A-CNF(KB ∧ ¬alfa)
    nuevas ← conjunto vacío
    REPETIR:
        PARA CADA par (Ci, Cj) EN cláusulas:
            resolventes ← Resolver(Ci, Cj)
            SI cláusula_vacía ∈ resolventes ENTONCES RETORNAR VERDADERO
            nuevas ← nuevas ∪ resolventes
        SI nuevas ⊆ cláusulas ENTONCES RETORNAR FALSO
        cláusulas ← cláusulas ∪ nuevas""",
            case_study={
                "title": "Planificación Automatizada y Programación Lógica (Prolog / Answer Set Programming)",
                "body": (
                    "Lenguajes como Prolog ejecutan encadenamiento hacia atrás con resolución SLD y unificación sobre "
                    "cláusulas de Horn, utilizándose en verificación de políticas de acceso (AWS Zelkova/Cedar), análisis "
                    "estático de programas (Datalog) y validación de configuraciones de red."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="4.b-sol-1",
                    title="Prueba completa por Resolución en CNF",
                    category="Teórico / Analítico",
                    statement="Dada KB = { `P ⇒ Q`, `Q ⇒ R`, `P` }, demuestre `KB ⊨ R` mediante resolución por refutación.",
                    steps=[
                        "1. Convertir KB a CNF: (1) `¬P ∨ Q`, (2) `¬Q ∨ R`, (3) `P`.",
                        "2. Añadir la negación de la meta `¬R`: (4) `¬R`.",
                        "3. Resolver (3) `P` con (1) `¬P ∨ Q` → (5) `Q`.",
                        "4. Resolver (5) `Q` con (2) `¬Q ∨ R` → (6) `R`.",
                        "5. Resolver (6) `R` con (4) `¬R` → cláusula vacía `□` (contradicción).",
                    ],
                    final_answer="Al derivar la cláusula vacía □, (KB ∧ ¬R) es insatisfacible y por tanto KB ⊨ R.",
                ),
                SolvedExercise(
                    id="4.b-sol-2",
                    title="Cálculo del Unificador Más General (MGU) en FOL",
                    category="Práctico / Algorítmico",
                    statement="Encuentre el MGU (si existe) para: (a) `Conoce(Juan, x)` y `Conoce(y, Madre(y))`; (b) `Conoce(Juan, x)` y `Conoce(x, Ana)`.",
                    steps=[
                        "1. Caso (a): comparar primer argumento `Juan` vs `y` → `{y / Juan}`. Comparar segundo argumento `x` vs `Madre(y)` sustituyendo `y`: `x` vs `Madre(Juan)` → `{x / Madre(Juan)}`. MGU = `{y / Juan, x / Madre(Juan)}`.",
                        "2. Caso (b): primer argumento `Juan` vs `x` → `{x / Juan}`. Segundo argumento sustituyendo `x`: `Juan` vs `Ana`. Dos constantes distintas no unifican → **FALLO** (salvo si se estandarizan variables previamente si provenían de cláusulas distintas).",
                    ],
                    final_answer="(a) θ = {y/Juan, x/Madre(Juan)}. (b) Falla sin estandarización previa de variables.",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="4.b-prop-1",
                    title="Conversión a CNF y Skolemización en FOL",
                    difficulty="Avanzado",
                    statement="Convierta la sentencia FOL `∀x (Persona(x) ⇒ ∃y (Corazón(y) ∧ Tiene(x, y)))` a forma clausal (CNF) explicando el paso de Skolemización.",
                    hints=[
                        "Elimine la implicación, reemplace `∃y` por una función de Skolem que dependa de las variables universales en su alcance (`x`) y distribuya `∨` sobre `∧`.",
                    ],
                    solution=(
                        "1. Eliminar implicación: `∀x (¬Persona(x) ∨ ∃y (Corazón(y) ∧ Tiene(x, y)))`. "
                        "2. Skolemizar `∃y` (está dentro del alcance de `∀x`, por lo que depende de x): reemplazar `y` por `F(x)` (función de Skolem que representa 'el corazón de x'): `∀x (¬Persona(x) ∨ (Corazón(F(x)) ∧ Tiene(x, F(x))))`. "
                        "3. Eliminar `∀x` y distribuir `∨` sobre `∧`: obtenemos dos cláusulas CNF: (1) `¬Persona(x) ∨ Corazón(F(x))` y (2) `¬Persona(x) ∨ Tiene(x, F(x))`."
                    ),
                ),
                ProposedExercise(
                    id="4.b-prop-2",
                    title="Encadenamiento hacia adelante vs. hacia atrás",
                    difficulty="Básico",
                    statement=(
                        "En una KB de 10,000 reglas Horn donde solo queremos verificar una hipótesis concreta (`¿TieneFallaBomba?`), "
                        "¿por qué suele ser mucho más eficiente el encadenamiento hacia atrás que el encadenamiento hacia adelante?"
                    ),
                    hints=[
                        "Compare cuántos hechos irrelevantes se derivan en un enfoque dirigido por datos frente a uno dirigido por la meta.",
                    ],
                    solution=(
                        "El encadenamiento hacia adelante dispara todas las reglas aplicables a los hechos conocidos, derivando "
                        "potencialmente miles de conclusiones irrelevantes para la pregunta. El encadenamiento hacia atrás "
                        "parte exclusivamente de la meta `TieneFallaBomba` y solo explora las reglas y premisas que contribuyen "
                        "a demostrarla, ahorrando gran parte del trabajo."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="4.b-q1",
                    subtopic_id="4.b",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es la complejidad temporal del encadenamiento hacia adelante y hacia atrás en una KB proposicional compuesta únicamente por cláusulas de Horn?",
                    options=["Exponencial O(2^n).", "Lineal O(|KB|).", "Factorial O(n!).", "Indecidible."],
                    correct_index=1,
                    explanation="Las cláusulas de Horn permiten inferencia proposicional completa en tiempo lineal respecto al tamaño de la KB.",
                ),
                Question(
                    id="4.b-q2",
                    subtopic_id="4.b",
                    question_type="Selección múltiple",
                    prompt="Al convertir una fórmula FOL a CNF para resolución, ¿para qué sirve la Skolemización?",
                    options=[
                        "Para eliminar cuantificadores universales ∀.",
                        "Para eliminar cuantificadores existenciales ∃ introduciendo constantes o funciones de Skolem que preservan satisfacibilidad.",
                        "Para convertir una disyunción en una conjunción.",
                        "Para calcular probabilidades condicionales.",
                    ],
                    correct_index=1,
                    explanation="La Skolemización reemplaza cada variable existencial por una constante (si no hay ∀ externo) o función de las variables universales que la engloban.",
                ),
                Question(
                    id="4.b-q3",
                    subtopic_id="4.b",
                    question_type="Cálculo / Traza",
                    prompt="¿Cuál es la cláusula resolvente de `(¬A ∨ B ∨ C)` y `(¬B ∨ D)`?",
                    options=[
                        "(¬A ∨ C ∨ D)",
                        "(A ∨ B ∨ C ∨ D)",
                        "(¬A ∨ B ∨ ¬B ∨ D)",
                        "Cláusula vacía □",
                    ],
                    correct_index=0,
                    explanation="Se cancelan los literales complementarios B y ¬B, conservando la disyunción de los literales restantes: (¬A ∨ C ∨ D).",
                ),
                Question(
                    id="4.b-q4",
                    subtopic_id="4.b",
                    question_type="Cálculo / Traza",
                    prompt="¿Cuál es el MGU de `P(x, f(y))` y `P(a, z)` (donde a es constante y x, y, z son variables)?",
                    options=[
                        "{x / a, z / f(y)}",
                        "{x / a, y / z}",
                        "No existe unificador.",
                        "{a / x, f(y) / z}",
                    ],
                    correct_index=0,
                    explanation="Sustituir x por la constante a y z por el término f(y) hace que ambas expresiones queden idénticas: P(a, f(y)).",
                ),
                Question(
                    id="4.b-q5",
                    subtopic_id="4.b",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: La Lógica de Primer Orden (FOL) es semidecidible: si KB ⊨ α existe una prueba finita por resolución, pero si KB ⊭ α el algoritmo podría no detenerse nunca.",
                    options=["Verdadero", "Falso"],
                    correct_index=0,
                    explanation="Verdadero (Teorema de completitud de Gödel + Teorema de indecidibilidad de Church-Turing).",
                ),
            ],
        ),
        # ------------------------------------------------------------------
        # 4.c Cuantificación de la Incertidumbre
        # ------------------------------------------------------------------
        Subtopic(
            id="4.c",
            code="4.c",
            title="Cuantificación de la Incertidumbre",
            summary=(
                "Límites de la lógica determinista (pereza, ignorancia teórica e ignorancia práctica), "
                "axiomas de Kolmogórov, probabilidad condicional, regla de la cadena, probabilidad total, "
                "regla de Bayes y falacia de la tasa base."
            ),
            learning_objectives=[
                "Justificar las tres razones fundamentales por las que la lógica pura falla en dominios reales.",
                "Aplicar los axiomas de Kolmogórov, la probabilidad conjunta, la marginalización y la regla de Bayes.",
                "Diagnosticar la falacia de la tasa base (base rate fallacy) en pruebas diagnósticas con baja prevalencia.",
                "Relacionar grados de creencia probabilísticos con la toma de decisiones racional (Teoría de la Decisión).",
            ],
            theory_markdown="""
### 1. ¿Por qué Falla la Lógica Pura en el Mundo Real?
Russell & Norvig identifican tres barreras que impiden escribir reglas lógicas universales sin excepciones en dominios como la medicina o la robótica:
1. **Pereza (*Laziness*):** enumerar el conjunto completo de antecedentes y excepciones es demasiado costoso y engorroso.
2. **Ignorancia teórica:** la ciencia del dominio aún no conoce todas las leyes causales exactas.
3. **Ignorancia práctica:** aun conociendo todas las leyes, nunca disponemos de todas las pruebas ni sensores sobre un paciente o entorno específico.

La solución normativa es representar **grados de creencia** mediante **Teoría de la Probabilidad** y combinarlos con **Teoría de la Utilidad** para tomar decisiones óptimas:
$$\\text{Teoría de la Decisión} = \\text{Teoría de la Probabilidad} + \\text{Teoría de la Utilidad}$$

### 2. Axiomas de Kolmogórov y Reglas Fundamentales
Para un espacio muestral $\\Omega$:
1. $0 \\le P(\\omega) \\le 1$ para todo evento elemental $\\omega \\in \\Omega$.
2. $\\sum_{\\omega \\in \\Omega} P(\\omega) = 1$.
3. Aditividad para eventos mutuamente excluyentes: $P(A \\lor B) = P(A) + P(B) - P(A \\land B)$.

De estos axiomas (y la apuesta coherente de De Finetti) derivan las operaciones esenciales de inferencia:
- **Probabilidad condicional:** $P(A \\mid B) = \\frac{P(A \\land B)}{P(B)}$ (para $P(B) > 0$).
- **Regla del producto:** $P(A \\land B) = P(A \\mid B) P(B) = P(B \\mid A) P(A)$.
- **Ley de la Probabilidad Total (Marginalización):** para una partición $\\{H_i\\}$, $P(E) = \\sum_i P(E \\mid H_i) P(H_i)$.
- **Teorema de Bayes:** actualiza la probabilidad **a priori** $P(H)$ al observar evidencia $E$ mediante la **verosimilitud** $P(E \\mid H)$ y la **evidencia marginal** $P(E)$:
  $$P(H \\mid E) = \\frac{P(E \\mid H)\\, P(H)}{P(E)} = \\frac{P(E \\mid H)\\, P(H)}{P(E \\mid H)P(H) + P(E \\mid \\neg H)P(\\neg H)}$$

### 3. La Falacia de la Tasa Base (*Base Rate Fallacy*)
Un error cognitivo y de ingeniería frecuente consiste en confundir la sensibilidad de un detector $P(+ \\mid C)$ con la probabilidad posterior real $P(C \\mid +)$ (Valor Predictivo Positivo, VPP), ignorando la prevalencia a priori $P(C)$. Como puedes comprobar en el **Simulador Bayesiano** integrado abajo (conectado a `bayes_reasoning.py`), incluso un test con 95% de sensibilidad y 90% de especificidad produce un VPP de apenas **16.24%** cuando la prevalencia es del 2%.
""",
            key_formulas=[
                {
                    "name": "Teorema de Bayes (Diagnóstico / Inferencia)",
                    "latex": r"P(C \mid +) = \frac{P(+ \mid C)\, P(C)}{P(+ \mid C)\, P(C) + P(+ \mid \neg C)\, P(\neg C)}",
                    "description": "Vincula prevalencia P(C), sensibilidad P(+|C) y tasa de falsos positivos P(+|¬C) = 1 - especificidad.",
                },
                {
                    "name": "Forma en Momios (Odds) de Bayes",
                    "latex": r"\frac{P(H \mid E)}{P(\neg H \mid E)} = \underbrace{\frac{P(E \mid H)}{P(E \mid \neg H)}}_{\text{Factor de Bayes / LR}} \cdot \frac{P(H)}{P(\neg H)}",
                    "description": "Expresa la actualización bayesiana como el producto entre los momios previos y la razón de verosimilitud.",
                },
            ],
            case_study={
                "title": "Tamizaje Clínico con Infección al 2% (Caso Integrado del Proyecto)",
                "body": (
                    "Retomando el caso registrado en `contexto/context2.md` y `bayes_reasoning.py`: con prevalencia $P(C)=0.02$, "
                    "sensibilidad $P(+\\mid C)=0.95$ y tasa de falsos positivos $P(+\\mid \\neg C)=0.10$ (especificidad $0.90$), "
                    "en una cohorte de 100,000 personas existen 2,000 enfermos (1,900 verdaderos positivos) y 98,000 sanos "
                    "(9,800 falsos positivos). Por tanto, $P(C\\mid +) = 1900 / (1900 + 9800) \\approx 16.24\\%$. "
                    "¡Más de 5 de cada 6 alertas positivas son falsas alarmas!"
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="4.c-sol-1",
                    title="Cálculo exacto del VPP con prevalencia 2% (integrado con bayes_reasoning.py)",
                    category="Práctico / Algorítmico",
                    statement=(
                        "Calcule analíticamente la evidencia marginal $P(+)$ y el Valor Predictivo Positivo $P(C\\mid +)$ "
                        "para prevalencia 2%, sensibilidad 95% y especificidad 90%."
                    ),
                    steps=[
                        "1. Identificar parámetros: P(C)=0.02, P(¬C)=0.98, P(+|C)=0.95, P(+|¬C)=1-0.90=0.10.",
                        "2. Evidencia marginal: P(+) = (0.95)(0.02) + (0.10)(0.98) = 0.019 + 0.098 = 0.117 (11.7%).",
                        "3. Posterior (VPP): P(C|+) = 0.019 / 0.117 ≈ 0.162393 (16.24%).",
                        "4. Valor Predictivo Negativo (VPN): P(¬C|-) = (0.90 × 0.98) / (0.883) = 0.882 / 0.883 ≈ 99.89%.",
                    ],
                    final_answer="P(+) = 11.70%, VPP = 16.24%, VPN = 99.89%.",
                    code="""from bayes_reasoning import calcular_vpp_bayes
res = calcular_vpp_bayes(prevalencia=0.02, sensibilidad=0.95, especificidad=0.90)
print(f"VPP: {res['vpp']*100:.2f}% | VPN: {res['vpn']*100:.2f}% | P(+): {res['evidencia_positiva']*100:.2f}%")""",
                ),
                SolvedExercise(
                    id="4.c-sol-2",
                    title="Actualización bayesiana secuencial con dos pruebas independientes",
                    category="Teórico / Analítico",
                    statement=(
                        "En el caso anterior (VPP tras la primera prueba = 16.24%), si al mismo paciente se le aplica "
                        "una segunda prueba independiente con la misma sensibilidad (95%) y especificidad (90%) y vuelve "
                        "a dar positivo, ¿cuál es la nueva probabilidad posterior?"
                    ),
                    steps=[
                        "1. Usar el posterior de la primera prueba como nuevo prior: P_1(C) = 0.162393, P_1(¬C) = 0.837607.",
                        "2. Numerador: 0.95 × 0.162393 = 0.154273.",
                        "3. Denominador: 0.154273 + 0.10 × 0.837607 = 0.154273 + 0.083761 = 0.238034.",
                        "4. Nuevo VPP: 0.154273 / 0.238034 ≈ 0.6481 (64.81%). (Equivalente a multiplicar los odds por LR² = 9.5² = 90.25).",
                    ],
                    final_answer="Tras dos pruebas positivas independientes, la probabilidad sube de 2% → 16.24% → 64.81%.",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="4.c-prop-1",
                    title="Sensibilidad vs. Especificidad en enfermedades raras",
                    difficulty="Intermedio",
                    statement=(
                        "Para una enfermedad con prevalencia 0.1%, compare qué mejora más el VPP partiendo de (Sens=95%, Esp=95%): "
                        "(A) subir la Sensibilidad a 99.9% manteniendo Esp=95%, o (B) subir la Especificidad a 99.9% manteniendo Sens=95%. "
                        "Compruebe luego su cálculo en el simulador bayesiano."
                    ),
                    hints=[
                        "En baja prevalencia, el término dominante en el denominador P(+) es P(+|¬C)·P(¬C).",
                    ],
                    solution=(
                        "Base (95%, 95%): VPP = 0.00095 / (0.00095 + 0.04995) ≈ **1.87%**. "
                        "Opción A (Sens 99.9%, Esp 95%): VPP = 0.000999 / (0.000999 + 0.04995) ≈ **1.96%** (mejora mínima). "
                        "Opción B (Sens 95%, Esp 99.9%): VPP = 0.00095 / (0.00095 + 0.000999) ≈ **48.74%** (mejora de 26×). "
                        "Conclusión: en eventos raros, reducir falsos positivos (subir especificidad) domina el VPP."
                    ),
                ),
                ProposedExercise(
                    id="4.c-prop-2",
                    title="Independencia absoluta vs. Independencia condicional",
                    difficulty="Avanzado",
                    statement=(
                        "Explique con un ejemplo clínico por qué dos síntomas S1 y S2 (ej. fiebre y tos) pueden ser "
                        "estadísticamente dependientes en la población general, pero condicionalmente independientes dada "
                        "la enfermedad D (gripe): $P(S_1, S_2 \\mid D) = P(S_1 \\mid D) P(S_2 \\mid D)$."
                    ),
                    hints=[
                        "Si observas fiebre sin saber si hay gripe, sube tu creencia de gripe y por ende sube tu creencia de tos.",
                        "Pero una vez que ya sabes con certeza que el paciente tiene gripe, ¿aporta la fiebre información extra sobre si toserá?",
                    ],
                    solution=(
                        "Marginalmente, observar fiebre aumenta la probabilidad de gripe, lo cual aumenta la probabilidad de "
                        "observar tos ($P(\\text{Tos}\\mid \\text{Fiebre}) > P(\\text{Tos})$): son dependientes. Sin embargo, "
                        "si la causa común (Gripe) ya es conocida, la presencia de fiebre no altera el mecanismo biológico "
                        "que produce tos, estableciendo **independencia condicional** dada la causa común. Esta propiedad es "
                        "la base de Naive Bayes y de las Redes Bayesianas."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="4.c-q1",
                    subtopic_id="4.c",
                    question_type="Selección múltiple",
                    prompt="¿En qué consiste la 'falacia de la tasa base' (base rate fallacy)?",
                    options=[
                        "Suponer que todas las variables son Gaussianas.",
                        "Ignorar la probabilidad a priori (prevalencia) al interpretar la probabilidad posterior de un evento tras una evidencia positiva.",
                        "Olvidar dividir por el número de muestras al calcular la media.",
                        "Confundir la suma de probabilidades con el producto.",
                    ],
                    correct_index=1,
                    explanation="Consiste en equiparar P(C|+) con P(+|C), omitiendo el peso determinante de la prevalencia P(C).",
                ),
                Question(
                    id="4.c-q2",
                    subtopic_id="4.c",
                    question_type="Cálculo / Traza",
                    prompt="Con prevalencia P(C)=0.02, sensibilidad P(+|C)=0.95 y tasa de falsos positivos P(+|¬C)=0.10, ¿cuál es el Valor Predictivo Positivo P(C|+)?",
                    options=["95.00%", "85.00%", "16.24%", "2.00%"],
                    correct_index=2,
                    explanation="P(C|+) = (0.95×0.02) / (0.95×0.02 + 0.10×0.98) = 0.019 / 0.117 ≈ 16.24%.",
                ),
                Question(
                    id="4.c-q3",
                    subtopic_id="4.c",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es la relación matemática entre Especificidad y Tasa de Falsos Positivos (FPR)?",
                    options=[
                        "FPR = Especificidad",
                        "FPR = 1 - Especificidad",
                        "FPR = 1 - Sensibilidad",
                        "FPR = Sensibilidad / Especificidad",
                    ],
                    correct_index=1,
                    explanation="Especificidad es P(-|¬C); su complemento entre los sanos es P(+|¬C) = 1 - Especificidad.",
                ),
                Question(
                    id="4.c-q4",
                    subtopic_id="4.c",
                    question_type="Caso aplicado",
                    prompt="En un detector de fraude bancario donde solo el 0.05% de las transacciones son fraudulentas, ¿qué parámetro tiene mayor impacto para reducir las falsas alarmas (aumentar VPP)?",
                    options=[
                        "Aumentar la especificidad (reducir la tasa de falsos positivos).",
                        "Aumentar la sensibilidad de 98% a 99% dejando la especificidad en 90%.",
                        "Aumentar el tamaño de la población evaluada.",
                        "Usar lógica proposicional sin probabilidades.",
                    ],
                    correct_index=0,
                    explanation="Al ser el 99.95% transacciones legítimas, incluso un pequeño descenso en falsos positivos elimina miles de falsas alarmas y dispara el VPP.",
                ),
                Question(
                    id="4.c-q5",
                    subtopic_id="4.c",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: Según los axiomas de Kolmogórov, P(A ∨ B) = P(A) + P(B) siempre se cumple para cualquier par de eventos A y B.",
                    options=["Verdadero", "Falso"],
                    correct_index=1,
                    explanation="Falso. Solo se cumple si A y B son mutuamente excluyentes (P(A ∧ B)=0); en general P(A ∨ B) = P(A) + P(B) - P(A ∧ B).",
                ),
            ],
            simulator_id="bayes_clinical",
        ),
        # ------------------------------------------------------------------
        # 4.d Razonamiento Probabilístico
        # ------------------------------------------------------------------
        Subtopic(
            id="4.d",
            code="4.d",
            title="Razonamiento Probabilístico",
            summary=(
                "Redes Bayesianas (grafos acíclicos dirigidos y CPTs), factorización de la distribución "
                "conjunta, d-separación (cadenas, bifurcaciones y colisionadores / explaining away), e inferencia exacta y aproximada (MCMC, muestreo)."
            ),
            learning_objectives=[
                "Factorizar una distribución conjunta exponencial en una Red Bayesiana compacta usando independencia condicional.",
                "Aplicar las tres estructuras canónicas de d-separación (cadena, causa común, efecto común / colisionador).",
                "Explicar el fenómeno de 'explaining away' en nodos colisionadores.",
                "Diferenciar métodos de inferencia exacta (enumeración, eliminación de variables) y aproximada (muestreo por rechazo, ponderación por verosimilitud, Gibbs/MCMC).",
            ],
            theory_markdown="""
### 1. Redes Bayesianas (Pearl, 1988)
Especificar la distribución conjunta completa sobre $n$ variables booleanas requiere $2^n - 1$ parámetros (intratable para $n=30$). Una **Red Bayesiana (BN)** es un **Grafo Acíclico Dirigido (DAG)** que representa relaciones de dependencia e independencia condicional, reduciendo la complejidad a parámetros locales en **Tablas de Probabilidad Condicional (CPT)**:

$$P(X_1, \\dots, X_n) = \\prod_{i=1}^{n} P\\bigl(X_i \\mid \\text{Padres}(X_i)\\bigr)$$

Si cada nodo tiene a lo sumo $k$ padres, el número total de parámetros cae de $O(2^n)$ a $O(n \\cdot 2^k)$.

### 2. Semántica Topológica: d-Separación y *Explaining Away*
Las independencias condicionales de una Red Bayesiana se leen directamente del grafo analizando tres tríadas elementales:
1. **Cadena causal ($A \\to B \\to C$):** $A$ y $C$ son independientes **dado $B$** ($B$ bloquea el flujo de información).
2. **Bifurcación / Causa común ($A \\leftarrow B \\to C$):** $A$ y $C$ son independientes **dado $B$** ($B$ bloquea el flujo).
3. **Colisionador / Efecto común ($A \\to B \\leftarrow C$):** comportamiento **opuesto**: $A$ y $C$ son marginalmente independientes cuando $B$ (y sus descendientes) **NO** están observados, pero **se vuelven dependientes al observar $B$**!
   - Esto produce el célebre fenómeno ***explaining away***: si suena la alarma ($B$ observado), Robo ($A$) y Terremoto ($C$) compiten por explicar la alarma; si luego confirman un terremoto ($C=\\text{True}$), la probabilidad de robo ($A$) **disminuye**.

Además, cada nodo $X$ es condicionalmente independiente de todos los demás nodos de la red dada su **Manta de Markov (*Markov Blanket*)**: sus padres, sus hijos y los otros padres de sus hijos.

### 3. Algoritmos de Inferencia en Redes Bayesianas
Dado un conjunto de variables de consulta $X$, evidencia observada $\\mathbf{e}$ y variables ocultas $\\mathbf{Y}$, buscamos $P(X \\mid \\mathbf{e}) = \\alpha \\sum_{\\mathbf{y}} P(X, \\mathbf{e}, \\mathbf{y})$:
- **Inferencia Exacta:**
  - *Enumeración:* suma directa; sencilla pero repite subcálculos.
  - *Eliminación de Variables (VE):* aplica programación dinámica factorizando sumas hacia adentro; polinomial en poliárboles, NP-difícil (#P-completo) en redes densas arbitrarias.
- **Inferencia Aproximada (Estocástica / Monte Carlo):**
  - *Muestreo por Rechazo:* descarta muestras incompatibles con $\\mathbf{e}$ (ineficiente si $P(\\mathbf{e})$ es muy pequeña).
  - *Ponderación por Verosimilitud (Likelihood Weighting):* fija $\\mathbf{e}$ y pondera cada muestra por $\\prod P(e_i \\mid \\text{Padres}(e_i))$.
  - *MCMC / Muestreo de Gibbs:* recorre una cadena de Markov remuestreando cada variable no observada condicionada a su Manta de Markov, convergiendo asintóticamente a la posterior exacta.
""",
            key_formulas=[
                {
                    "name": "Factorización de una Red Bayesiana",
                    "latex": r"P(X_1, \dots, X_n) = \prod_{i=1}^{n} P\!\left(X_i \mid \mathrm{Parents}(X_i)\right)",
                    "description": "Cada variable depende condicionalmente solo de sus padres directos en el DAG.",
                },
                {
                    "name": "Inferencia por Marginalización de Ocultas",
                    "latex": r"P(X \mid \mathbf{e}) = \alpha \sum_{\mathbf{y}} P(X, \mathbf{e}, \mathbf{y})",
                    "description": "α es la constante de normalización 1 / P(e) que evita calcular P(e) por separado.",
                },
            ],
            case_study={
                "title": "Red de Alarma de Pearl y Diagnóstico Médico Probabilístico (QMR-DT / Pathfinder)",
                "body": (
                    "En la clásica red de Alarma (`Robo → Alarma ← Terremoto`, `Alarma → LlamaJuan`, `Alarma → LlamaMaría`), "
                    "especificar la distribución completa de 5 variables booleanas exigiría 31 parámetros; la Red Bayesiana "
                    "solo necesita **10 parámetros** y responde simultáneamente inferencia diagnóstica (causa dado efecto), "
                    "causal (efecto dada causa) e intercausal (*explaining away*)."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="4.d-sol-1",
                    title="Reducción de parámetros y cálculo conjunto en la Red de Alarma",
                    category="Práctico / Algorítmico",
                    statement=(
                        "En la red `R → A ← T`, `A → J`, `A → M` (5 variables binarias), cuente el número exacto de "
                        "parámetros independientes en sus CPTs frente a la tabla conjunta completa, y escriba la fórmula "
                        "para P(¬R, ¬T, A, J, M)."
                    ),
                    steps=[
                        "1. Tabla conjunta completa: 2^5 - 1 = 31 parámetros independientes.",
                        "2. Parámetros en la BN: P(R)=1, P(T)=1, P(A|R,T)=4, P(J|A)=2, P(M|A)=2. Total = 1+1+4+2+2 = 10 parámetros.",
                        "3. Factorización: P(¬R, ¬T, A, J, M) = P(¬R)·P(¬T)·P(A|¬R,¬T)·P(J|A)·P(M|A).",
                        "4. Con los valores de Russell & Norvig (P(R)=0.001, P(T)=0.002, P(A|¬R,¬T)=0.001, P(J|A)=0.90, P(M|A)=0.70): 0.999 × 0.998 × 0.001 × 0.90 × 0.70 ≈ 0.000628.",
                    ],
                    final_answer="10 parámetros frente a 31 (ahorro de 68%); P(¬R, ¬T, A, J, M) ≈ 0.000628.",
                    code="""p_joint = 0.999 * 0.998 * 0.001 * 0.90 * 0.70
print(f"P(¬R, ¬T, A, J, M) = {p_joint:.6f}")""",
                ),
                SolvedExercise(
                    id="4.d-sol-2",
                    title="Análisis de d-separación en tres caminos",
                    category="Teórico / Analítico",
                    statement="Dada la red `Lluvia → CéspedMojado ← Aspersor` y `Lluvia → Tráfico`, determine: (a) ¿Son Lluvia y Aspersor independientes sin evidencia? (b) ¿Siguen siéndolo si observamos `CéspedMojado = Sí`? (c) ¿Son `Tráfico` y `CéspedMojado` independientes dado `Lluvia`?",
                    steps=[
                        "1. (a) `Lluvia → CéspedMojado ← Aspersor` es un colisionador. Al NO observar CéspedMojado ni descendientes, el camino está bloqueado → **Sí, son independientes**.",
                        "2. (b) Al observar el colisionador `CéspedMojado = Sí`, el camino se abre (explaining away) → **No, se vuelven dependientes**.",
                        "3. (c) `Tráfico ← Lluvia → CéspedMojado` es una causa común (bifurcación). Al observar el nodo central `Lluvia`, el camino queda bloqueado → **Sí, son condicionalmente independientes dado Lluvia**.",
                    ],
                    final_answer="(a) Independientes; (b) Dependientes (explaining away); (c) Condicionalmente independientes dado Lluvia.",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="4.d-prop-1",
                    title="Identificación de la Manta de Markov",
                    difficulty="Básico",
                    statement=(
                        "En una Red Bayesiana con aristas `A→C`, `B→C`, `C→D`, `E→D`, `D→F`, identifique todos los nodos "
                        "que componen la Manta de Markov del nodo `C`."
                    ),
                    hints=[
                        "Incluya: padres de C, hijos de C, y los otros padres de los hijos de C (co-padres).",
                    ],
                    solution=(
                        "Padres de C: `{A, B}`. Hijos de C: `{D}`. Otros padres de D: `{E}`. "
                        "Por tanto, $\\text{MarkovBlanket}(C) = \\{A, B, D, E\\}$. Note que `F` queda fuera porque "
                        "está d-separado de C dado D, mientras `E` sí entra porque observar el colisionador D abre dependencia entre C y E."
                    ),
                ),
                ProposedExercise(
                    id="4.d-prop-2",
                    title="Por qué el muestreo por rechazo falla con evidencia rara",
                    difficulty="Intermedio",
                    statement=(
                        "Si en una Red Bayesiana de sensores la evidencia observada tiene probabilidad $P(\\mathbf{e}) = 10^{-4}$, "
                        "explique cuántas muestras se desperdician con muestreo por rechazo y cómo lo soluciona la ponderación por verosimilitud."
                    ),
                    hints=[
                        "De cada 10,000 muestras generadas desde la red previa, ¿cuántas coinciden con e?",
                    ],
                    solution=(
                        "En muestreo por rechazo se descarta el **99.99%** de las muestras (solo ~1 de cada 10,000 coincide "
                        "con $\\mathbf{e}$), generando varianza altísima y desperdicio computacional. **Likelihood Weighting** "
                        "fija directamente las variables de evidencia al valor observado $\\mathbf{e}$ y asigna a cada muestra "
                        "un peso $w = \\prod P(e_i \\mid \\text{Padres}(e_i))$, aprovechando el 100% de las muestras generadas."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="4.d-q1",
                    subtopic_id="4.d",
                    question_type="Selección múltiple",
                    prompt="En una Red Bayesiana con estructura colisionador `A → B ← C`, ¿cuándo son dependientes A y C?",
                    options=[
                        "Siempre, independientemente de si se observa B.",
                        "Cuando se observa B (o algún descendiente de B), activando el fenómeno de 'explaining away'.",
                        "Solo cuando B NO es observado.",
                        "Nunca; dos nodos sin arista directa son siempre independientes.",
                    ],
                    correct_index=1,
                    explanation="Un colisionador bloquea el camino por defecto y lo abre cuando se condiciona sobre él o sobre cualquiera de sus descendientes.",
                ),
                Question(
                    id="4.d-q2",
                    subtopic_id="4.d",
                    question_type="Cálculo / Traza",
                    prompt="¿Cuántos parámetros independientes requiere la CPT de un nodo booleano que tiene exactamente 3 padres booleanos?",
                    options=["3", "6", "8", "16"],
                    correct_index=2,
                    explanation="Hay 2^3 = 8 combinaciones de los 3 padres; para cada fila basta especificar P(X=True | padres), pues P(False) = 1 - P(True). Total: 8 parámetros.",
                ),
                Question(
                    id="4.d-q3",
                    subtopic_id="4.d",
                    question_type="Selección múltiple",
                    prompt="¿Qué nodos integran la Manta de Markov (Markov Blanket) de un nodo X en una Red Bayesiana?",
                    options=[
                        "Solo los padres de X.",
                        "Los padres de X y los hijos de X únicamente.",
                        "Los padres de X, los hijos de X y los demás padres de los hijos de X.",
                        "Todos los ancestros de X hasta la raíz.",
                    ],
                    correct_index=2,
                    explanation="Los co-padres son indispensables para bloquear los caminos colisionadores que pasan por los hijos de X.",
                ),
                Question(
                    id="4.d-q4",
                    subtopic_id="4.d",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es la complejidad computacional en el peor caso de la inferencia exacta en una Red Bayesiana general (con ciclos no dirigidos / múltiples caminos)?",
                    options=["O(n)", "O(n log n)", "NP-difícil (#P-completo)", "Constante O(1)"],
                    correct_index=2,
                    explanation="Aunque es lineal en poliárboles, la inferencia exacta en redes densas generales es #P-completa, motivando algoritmos aproximados como MCMC/Gibbs o inferencia variacional.",
                ),
                Question(
                    id="4.d-q5",
                    subtopic_id="4.d",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: El clasificador Naive Bayes es un caso particular de Red Bayesiana en el que todas las características son condicionalmente independientes dada la clase.",
                    options=["Verdadero", "Falso"],
                    correct_index=0,
                    explanation="Verdadero. Corresponde a una topología estrella Clase → X_i para cada característica X_i.",
                ),
            ],
            simulator_id="bayes_clinical",
        ),
        # ------------------------------------------------------------------
        # 4.e Lógica difusa y razonamiento aproximado
        # ------------------------------------------------------------------
        Subtopic(
            id="4.e",
            code="4.e",
            title="Lógica difusa y razonamiento aproximado",
            summary=(
                "Teoría de conjuntos difusos (Zadeh), funciones de pertenencia, diferencia entre "
                "vaguedad y aleatoriedad, operadores difusos (T-normas/S-normas), inferencia Mamdani y Sugeno, y defuzzificación por centroide."
            ),
            learning_objectives=[
                "Distinguir formalmente la incertidumbre por vaguedad (lógica difusa) de la incertidumbre aleatoria (probabilidad).",
                "Construir y evaluar funciones de pertenencia triangulares, trapezoidales y gaussianas.",
                "Ejecutar las cuatro etapas de un sistema de inferencia difusa Mamdani: fuzzificación, reglas, agregación y defuzzificación.",
                "Experimentar con el controlador difuso Mamdani interactivo observando cómo varía la salida crisp.",
            ],
            theory_markdown="""
### 1. Conjuntos Difusos vs. Probabilidad (Zadeh, 1965)
Mientras la teoría clásica de conjuntos asigna pertenencia binaria $\\mu_A(x) \\in \\{0, 1\\}$, un **conjunto difuso** $A$ sobre un universo de discurso $U$ asigna un **grado de pertenencia continuo**:
$$\\mu_A : U \\longrightarrow [0, 1]$$

Es crucial no confundir **lógica difusa** con **probabilidad**:
- **Probabilidad** modela incertidumbre sobre la ocurrencia de un evento nítido futuro o desconocido (*«hay 70% de probabilidad de que la botella contenga veneno»* — es veneno o agua, no ambos).
- **Lógica Difusa** modela **vaguedad gradual** de conceptos lingüísticos (*«la temperatura de 27 °C pertenece con grado 0.65 a Templada y 0.35 a Calurosa»* — no hay aleatoriedad, el valor 27 °C es conocido exactamente).

### 2. Operadores Lógicos Difusos (Zadeh)
- **Intersección (AND / T-norma):** $\\mu_{A \\cap B}(x) = \\min(\\mu_A(x), \\mu_B(x))$ (o producto algebraico $\\mu_A \\cdot \\mu_B$).
- **Unión (OR / S-norma):** $\\mu_{A \\cup B}(x) = \\max(\\mu_A(x), \\mu_B(x))$ (o suma probabilística $\\mu_A + \\mu_B - \\mu_A\\mu_B$).
- **Complemento (NOT):** $\\mu_{\\neg A}(x) = 1 - \\mu_A(x)$.

### 3. Arquitectura de un Sistema de Inferencia Difusa (Mamdani vs. Sugeno)
Un controlador difuso **Mamdani** transforma entradas numéricas (*crisp*) en una acción numérica en 4 etapas:
1. **Fuzzificación:** evalúa el grado de pertenencia de cada entrada en sus conjuntos lingüísticos (ej. Fría, Templada, Calurosa).
2. **Evaluación de Reglas (Implicación):** calcula la fuerza de disparo $\\alpha_r$ de cada regla `SI ... ENTONCES ...` y recorta (o escala) el conjunto de salida consecuente.
3. **Agregación:** combina todos los consecuentes activados en un único conjunto difuso de salida $\\mu_{\\text{agg}}(y) = \\max_r \\mu_r'(y)$.
4. **Defuzzificación:** convierte el conjunto agregado en un valor escalar ejecutable $y^*$, usualmente mediante el **Centroide (Centro de Gravedad, CoG)**:
   $$y^* = \\frac{\\int_U y \\, \\mu_{\\text{agg}}(y)\\, dy}{\\int_U \\mu_{\\text{agg}}(y)\\, dy}$$

En el modelo **Takagi-Sugeno-Kang (TSK)**, el consecuente de cada regla es una función matemática explícita (constante o lineal $y_r = a_r x + b_r$) y la salida final es un promedio ponderado $y^* = \\frac{\\sum \\alpha_r y_r}{\\sum \\alpha_r}$, lo que reduce costo computacional y facilita optimización con redes neuronales (**ANFIS**).
""",
            key_formulas=[
                {
                    "name": "Defuzzificación por Centroide (Mamdani)",
                    "latex": r"y^* = \frac{\int_U y \, \mu_{\text{agg}}(y)\, dy}{\int_U \mu_{\text{agg}}(y)\, dy}",
                    "description": "Calcula el centro de masa del área bajo la curva difusa agregada.",
                },
                {
                    "name": "Salida Promedio Ponderado (Takagi-Sugeno)",
                    "latex": r"y^* = \frac{\sum_{r=1}^{R} \alpha_r \, f_r(\mathbf{x})}{\sum_{r=1}^{R} \alpha_r}",
                    "description": "Evita la integración numérica del centroide y se integra directamente en sistemas adaptativos ANFIS.",
                },
            ],
            case_study={
                "title": "Control de Frenado Suave del Metro de Sendai y Controladores Industriales",
                "body": (
                    "El sistema de conducción automática difusa del metro de Sendai (Japón, 1987) demostró cómo un pequeño "
                    "conjunto de reglas lingüísticas extraídas de conductores expertos logra paradas más precisas, menor "
                    "consumo energético y mayor confort para los pasajeros que controladores PID lineales convencionales "
                    "frente a variaciones no lineales de carga y pendiente."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="4.e-sol-1",
                    title="Evaluación de una función triangular y operadores de Zadeh",
                    category="Práctico / Algorítmico",
                    statement=(
                        "Sea el conjunto difuso 'Templada' dado por una función triangular trimf(16, 24, 32) y 'Humedad Alta' "
                        "por trapmf(45, 70, 100, 100). Para T = 26 °C y H = 55%, calcule μ_Templada(26), μ_HumedadAlta(55) "
                        "y la activación de la regla `SI Templada Y Humedad Alta` y `SI Templada O Humedad Alta`."
                    ),
                    steps=[
                        "1. Como 26 ∈ [24, 32] (pendiente descendente del triángulo): μ_Templada(26) = (32 - 26) / (32 - 24) = 6 / 8 = 0.75.",
                        "2. Como 55 ∈ [45, 70] (pendiente ascendente del trapecio): μ_HumedadAlta(55) = (55 - 45) / (70 - 45) = 10 / 25 = 0.40.",
                        "3. Conjunción (AND = min): min(0.75, 0.40) = 0.40.",
                        "4. Disyunción (OR = max): max(0.75, 0.40) = 0.75.",
                    ],
                    final_answer="μ_Templada=0.75, μ_HumedadAlta=0.40; AND=0.40, OR=0.75.",
                    code="""from si_module.simulators import trimf, trapmf
mu_t = trimf(26, 16, 24, 32)
mu_h = trapmf(55, 45, 70, 100, 100)
print(f"mu_T={mu_t:.2f}, mu_H={mu_h:.2f}, AND={min(mu_t, mu_h):.2f}, OR={max(mu_t, mu_h):.2f}")""",
                ),
                SolvedExercise(
                    id="4.e-sol-2",
                    title="Cálculo de salida crisp en un modelo Sugeno de orden cero",
                    category="Práctico / Algorítmico",
                    statement=(
                        "Un controlador Sugeno tiene 3 reglas con niveles de activación α1=0.2, α2=0.7, α3=0.5 y "
                        "consecuentes constantes y1=20%, y2=55%, y3=90%. Calcule la salida defuzzificada y*."
                    ),
                    steps=[
                        "1. Numerador: (0.2)(20) + (0.7)(55) + (0.5)(90) = 4.0 + 38.5 + 45.0 = 87.5.",
                        "2. Denominador: 0.2 + 0.7 + 0.5 = 1.4.",
                        "3. Salida crisp: y* = 87.5 / 1.4 = 62.5%.",
                    ],
                    final_answer="y* = 62.5%.",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="4.e-prop-1",
                    title="Propiedades algebraicas perdidas en Lógica Difusa",
                    difficulty="Intermedio",
                    statement=(
                        "En lógica booleana clásica se cumplen siempre la Ley del Tercero Excluido ($A \\lor \\neg A = 1$) "
                        "y la Ley de No Contradicción ($A \\land \\neg A = 0$). Demuestre con un contraejemplo numérico "
                        "que ambas leyes dejan de cumplirse en lógica difusa de Zadeh."
                    ),
                    hints=[
                        "Evalúe $\\mu_A(x) = 0.5$ bajo los operadores min, max y 1 - μ.",
                    ],
                    solution=(
                        "Si $\\mu_A(x) = 0.5$, entonces $\\mu_{\\neg A}(x) = 1 - 0.5 = 0.5$. "
                        "Así: $\\mu_{A \\cup \\neg A}(x) = \\max(0.5, 0.5) = 0.5 \\neq 1$ (viola tercero excluido) y "
                        "$\\mu_{A \\cap \\neg A}(x) = \\min(0.5, 0.5) = 0.5 \\neq 0$ (viola no contradicción). "
                        "Esto refleja precisamente que un elemento en la frontera pertenece parcialmente tanto a un conjunto como a su complemento."
                    ),
                ),
                ProposedExercise(
                    id="4.e-prop-2",
                    title="Comparación práctica entre Mamdani y Takagi-Sugeno",
                    difficulty="Básico",
                    statement="Compare en qué escenario conviene diseñar un sistema difuso Mamdani frente a uno Takagi-Sugeno (TSK).",
                    hints=[
                        "Considere interpretabilidad intuitiva por expertos humanos frente a eficiencia computacional y ajuste de parámetros con datos.",
                    ],
                    solution=(
                        "**Mamdani** es preferible cuando la interpretabilidad lingüística de las salidas y el apoyo a "
                        "decisiones humanas son prioritarios (reglas legibles tipo 'SI riesgo alto ENTONCES alerta severa'). "
                        "**Takagi-Sugeno** es superior en lazos de control rápido, hardware embebido y modelado basado en "
                        "datos (ANFIS), porque reemplaza la costosa integración del centroide por un promedio ponderado "
                        "suave y diferenciable."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="4.e-q1",
                    subtopic_id="4.e",
                    question_type="Selección múltiple",
                    prompt="¿Qué diferencia conceptualmente a la Lógica Difusa de la Teoría de la Probabilidad?",
                    options=[
                        "La lógica difusa modela grados de pertenencia a conceptos vagos o graduales; la probabilidad modela la incertidumbre sobre la ocurrencia de eventos nítidos.",
                        "Los grados de pertenencia difusa deben sumar obligatoriamente 1 entre todos los conjuntos; las probabilidades no.",
                        "La lógica difusa solo admite valores 0 y 1.",
                        "Son matemáticamente idénticas y siempre producen el mismo resultado.",
                    ],
                    correct_index=0,
                    explanation="Vaguedad (grados de verdad/pertenencia) y aleatoriedad (frecuencia/creencia sobre un hecho bien definido) modelan fenómenos distintos.",
                ),
                Question(
                    id="4.e-q2",
                    subtopic_id="4.e",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es la secuencia correcta de etapas en un sistema de inferencia difusa Mamdani?",
                    options=[
                        "Defuzzificación → Fuzzificación → Agregación → Reglas.",
                        "Fuzzificación → Evaluación de Reglas → Agregación → Defuzzificación.",
                        "Agregación → Fuzzificación → Unificación → Resolución.",
                        "Entrenamiento → Backtracking → Centroide.",
                    ],
                    correct_index=1,
                    explanation="Primero se convierten entradas crisp en grados de pertenencia, se evalúan reglas, se agregan los consecuentes y finalmente se defuzzifica a un número escalar.",
                ),
                Question(
                    id="4.e-q3",
                    subtopic_id="4.e",
                    question_type="Cálculo / Traza",
                    prompt="Si μ_A(x) = 0.8 y μ_B(x) = 0.3, ¿cuál es el valor de μ_(A ∧ ¬B)(x) usando los operadores estándar de Zadeh (min y 1-μ)?",
                    options=["0.3", "0.7", "0.8", "0.2"],
                    correct_index=1,
                    explanation="μ_¬B(x) = 1 - 0.3 = 0.7. Luego min(μ_A, μ_¬B) = min(0.8, 0.7) = 0.7.",
                ),
                Question(
                    id="4.e-q4",
                    subtopic_id="4.e",
                    question_type="Selección múltiple",
                    prompt="¿Qué ventaja computacional ofrece el modelo Takagi-Sugeno frente al modelo Mamdani?",
                    options=[
                        "No necesita funciones de pertenencia en las entradas.",
                        "Sustituye la defuzzificación por integración de centroide por un promedio ponderado directo de funciones lineales o constantes.",
                        "Elimina por completo las reglas SI-ENTONCES.",
                        "Solo funciona con 1 variable de entrada.",
                    ],
                    correct_index=1,
                    explanation="Al usar consecuentes funcionales en vez de conjuntos difusos de salida, el cálculo de y* es algebraico directo y muy rápido.",
                ),
                Question(
                    id="4.e-q5",
                    subtopic_id="4.e",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: En un sistema difuso, la suma de los grados de pertenencia de un valor x a las distintas etiquetas lingüísticas (ej. Fría, Templada, Calurosa) debe ser siempre exactamente igual a 1.",
                    options=["Verdadero", "Falso"],
                    correct_index=1,
                    explanation="Falso. Aunque a veces se diseñan particiones de Ruspini que suman 1, no es un requisito obligatorio de los conjuntos difusos (a diferencia de una distribución de probabilidad).",
                ),
            ],
            simulator_id="fuzzy_mamdani",
        ),
    ],
)
