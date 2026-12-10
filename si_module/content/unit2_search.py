"""Unidad 2: Resolución de Problemas por Búsquedas (Subtemas 2.a a 2.f)."""

from __future__ import annotations

from ..models import ProposedExercise, Question, SolvedExercise, Subtopic, Unit

UNIT_2 = Unit(
    id="U2",
    number=2,
    title="Resolución de Problemas por Búsquedas",
    description=(
        "Formulación formal de espacios de estados, estrategias de búsqueda no informada e informada, "
        "búsqueda estocástica local (HC, TS), metaheurísticas poblacionales (GA, ACO, PSO) y "
        "problemas de satisfacción de restricciones (CSP)."
    ),
    subtopics=[
        # ------------------------------------------------------------------
        # 2.a Agentes de resolución de problemas
        # ------------------------------------------------------------------
        Subtopic(
            id="2.a",
            code="2.a",
            title="Agentes de resolución de problemas",
            summary=(
                "Formulación matemática de problemas de búsqueda (espacio de estados, acciones, "
                "modelo de transición, prueba de meta y costo de camino) y estructura de nodos."
            ),
            learning_objectives=[
                "Modelar un problema complejo mediante la tupla formal de 5 componentes.",
                "Distinguir rigurosamente entre un estado del mundo y un nodo del árbol de búsqueda.",
                "Evaluar el factor de ramificación efectivo y el crecimiento combinatorio del espacio de estados.",
                "Aplicar la búsqueda en grafo para evitar ciclos y estados redundantes.",
            ],
            theory_markdown="""
### 1. Ciclo del Agente Basado en Metas
Un **agente de resolución de problemas** opera en cuatro fases: **(1) Formulación de la meta**, **(2) Formulación del problema**, **(3) Búsqueda** (hallar una secuencia de acciones que alcance la meta) y **(4) Ejecución** de la solución encontrada. Este paradigma asume inicialmente un entorno observable, determinista, conocido y discreto.

### 2. Definición Formal de un Problema de Búsqueda
Un problema se formaliza mediante la tupla $\\mathcal{P} = \\langle \\mathcal{S}, s_0, \\mathcal{A}, T, G, c \\rangle$:
- **Espacio de estados $\\mathcal{S}$:** conjunto de todas las configuraciones alcanzables del entorno.
- **Estado inicial $s_0 \\in \\mathcal{S}$:** punto de partida del agente.
- **Acciones $\\mathcal{A}(s)$:** conjunto de acciones aplicables en el estado $s$.
- **Modelo de transición $T(s, a) = s'$:** devuelve el estado resultante de aplicar la acción $a$ en $s$.
- **Prueba de meta $G(s) \\in \\{\\text{True}, \\text{False}\\}$:** determina si $s$ es un estado objetivo.
- **Costo de paso $c(s, a, s') \\ge 0$:** costo aditivo de la transición; el costo de un camino es $g(n) = \\sum c(s_i, a_i, s_{i+1})$.

### 3. Estado vs. Nodo y Frontera
Es un error frecuente confundir **estado** con **nodo**:
- Un **estado** representa una configuración física o lógica del problema.
- Un **nodo** $n$ es una estructura de datos en el árbol de búsqueda con cuatro atributos: `n.ESTADO`, `n.PADRE`, `n.ACCIÓN` y `n.COSTO_CAMINO` $g(n)$. Dos nodos distintos pueden apuntar al mismo estado mediante caminos diferentes.

La búsqueda mantiene una **frontera** (*open list*) de nodos generados pendientes de expandir y, en **búsqueda en grafo**, un conjunto de **alcanzados/explorados** (*closed list*) para prevenir bucles infinitos y expansiones redundantes.

### 4. Criterios de Evaluación de Algoritmos de Búsqueda
- **Completitud:** ¿garantiza hallar una solución si existe?
- **Optimalidad:** ¿garantiza la solución de menor costo de camino $g^*$?
- **Complejidad temporal:** número de nodos generados/expandidos, en función del factor de ramificación $b$, profundidad de la solución óptima $d$ y profundidad máxima $m$.
- **Complejidad espacial:** número máximo de nodos simultáneamente en memoria.
""",
            key_formulas=[
                {
                    "name": "Tupla Formal del Problema",
                    "latex": r"\mathcal{P} = \langle \mathcal{S}, s_0, \mathcal{A}, T, G, c \rangle",
                    "description": "Abstracción matemática que separa la definición del dominio del algoritmo de búsqueda.",
                },
                {
                    "name": "Costo Acumulado de Camino",
                    "latex": r"g(n) = g(\text{padre}(n)) + c(\text{estado}(\text{padre}(n)), a, \text{estado}(n))",
                    "description": "Recurrencia aditiva que permite calcular costos de ruta incrementalmente.",
                },
            ],
            pseudocode="""FUNCIÓN Búsqueda-En-Grafo(problema, frontera):
    nodo ← Nodo(problema.ESTADO_INICIAL, costo=0)
    frontera.INSERTAR(nodo)
    explorados ← conjunto vacío
    MIENTRAS NO frontera.VACÍA():
        nodo ← frontera.EXTRAER()
        SI problema.ES_META(nodo.ESTADO) ENTONCES RETORNAR Reconstruir-Camino(nodo)
        SI nodo.ESTADO NO EN explorados ENTONCES:
            explorados.AGREGAR(nodo.ESTADO)
            PARA CADA acción EN problema.ACCIONES(nodo.ESTADO):
                hijo ← Nodo-Hijo(problema, nodo, acción)
                SI hijo.ESTADO NO EN explorados ENTONCES frontera.INSERTAR(hijo)
    RETORNAR FALLO""",
            case_study={
                "title": "Planificación de Rutas de Flotas de Robots en Bodegas Automatizadas",
                "body": (
                    "En centros logísticos con cientos de robots móviles (AGV), una abstracción adecuada reduce el espacio "
                    "continuo 2D a una grilla discreta de celdas y orientaciones $(x, y, \\theta)$. Modelar solo los detalles "
                    "relevantes (obstáculos, intersecciones y tiempos de giro) permite resolver rutas en milisegundos, "
                    "mientras que incluir variables irrelevantes provocaría explosión combinatoria."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="2.a-sol-1",
                    title="Formulación formal del problema del 8-puzzle",
                    category="Teórico / Analítico",
                    statement="Formule los 6 componentes del 8-puzzle y calcule el tamaño total del espacio de estados.",
                    steps=[
                        "1. Estados S: permutaciones de las 9 posiciones (fichas 1..8 más el espacio vacío 0).",
                        "2. Tamaño de S: existen 9! = 362,880 permutaciones totales, pero el grafo está particionado en 2 componentes conexas disjuntas (paridad de inversiones), por lo que solo 9!/2 = 181,440 estados son alcanzables desde un s0 dado.",
                        "3. Acciones A(s): mover el hueco {Arriba, Abajo, Izquierda, Derecha} dentro de los bordes de la grilla 3x3.",
                        "4. Modelo de transición T(s, a): intercambia el hueco con la ficha adyacente en la dirección a.",
                        "5. Prueba de meta G(s): configuración ordenada [0,1,2,3,4,5,6,7,8]. Costo c(s,a,s') = 1 por movimiento.",
                    ],
                    final_answer="|S| = 9! = 362,880 estados (181,440 alcanzables por componente conexa), b promedio ≈ 2.67 (2 en esquinas, 3 en bordes, 4 en el centro).",
                ),
                SolvedExercise(
                    id="2.a-sol-2",
                    title="Cálculo de la diferencia entre árbol de búsqueda y grafo de estados",
                    category="Práctico / Algorítmico",
                    statement=(
                        "En una grilla de 5x5 sin obstáculos, ¿cuántos estados únicos existen frente a cuántos nodos "
                        "generaría un árbol de búsqueda sin detección de repetidos hasta profundidad d=10 (suponiendo b=4)?"
                    ),
                    steps=[
                        "1. Número de estados únicos en el espacio de estados: |S| = 5 × 5 = 25.",
                        "2. Número de nodos en un árbol sin poda de ciclos hasta profundidad d=10: 1 + 4 + 4^2 + ... + 4^10 = (4^11 - 1)/3.",
                        "3. 4^11 = 4,194,304 -> (4,194,303)/3 = 1,398,101 nodos.",
                    ],
                    final_answer="Solo hay 25 estados únicos, pero la búsqueda en árbol sin memoria de explorados genera 1,398,101 nodos (~55,924× redundancia).",
                    code="""estados_unicos = 5 * 5
nodos_arbol = sum(4**k for k in range(11))
print(f"Estados únicos: {estados_unicos} | Nodos en árbol (d=10): {nodos_arbol:,}")""",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="2.a-prop-1",
                    title="Formulación del problema de misioneros y caníbales",
                    difficulty="Básico",
                    statement=(
                        "Formule el problema de 3 misioneros y 3 caníbales que deben cruzar un río en un bote de "
                        "capacidad máxima 2, sin que en ninguna orilla los caníbales superen en número a los misioneros "
                        "(si hay al menos un misionero). Indique el vector de estado mínimo y las transiciones válidas."
                    ),
                    hints=[
                        "Solo necesita guardar el conteo en la orilla izquierda y la posición del bote.",
                        "Verifique la restricción de seguridad en ambas orillas simultáneamente.",
                    ],
                    solution=(
                        "Estado s = (M_izq, C_izq, Bote) con M_izq, C_izq ∈ {0,1,2,3} y Bote ∈ {0,1}. Estado inicial (3,3,1), "
                        "meta (0,0,0). Acciones: mover (ΔM, ΔC) ∈ {(1,0),(2,0),(0,1),(0,2),(1,1)} con signo según la dirección del bote. "
                        "Estado válido si (M_izq == 0 o M_izq >= C_izq) y ((3-M_izq) == 0 o (3-M_izq) >= (3-C_izq)). "
                        "Solución óptima requiere 11 cruces."
                    ),
                ),
                ProposedExercise(
                    id="2.a-prop-2",
                    title="Abstracción y factor de ramificación en problemas de ruteo con ventanas de tiempo",
                    difficulty="Intermedio",
                    statement=(
                        "Si un agente de reparto debe visitar N=12 clientes exactamente una vez y regresar al depósito, "
                        "estime el tamaño del espacio de soluciones (rutas completas) y explique cómo incluir la restricción "
                        "de combustible limitado modifica la definición del estado s."
                    ),
                    hints=[
                        "Para el TSP simétrico/asimétrico, cuente permutaciones de los N clientes.",
                        "Si el combustible es limitado, ¿basta conocer la ciudad actual y las visitadas?",
                    ],
                    solution=(
                        "Sin restricciones adicionales, existen 12! = 479,001,600 rutas dirigidas. Con combustible limitado, "
                        "el estado debe ampliarse a s = (ciudad_actual, conjunto_visitadas, combustible_restante), pues "
                        "alcanzar la misma ciudad con más combustible domina estrictamente a alcanzarla con menos; el estado "
                        "debe ser markoviano para que las acciones válidas dependan únicamente de s."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="2.a-q1",
                    subtopic_id="2.a",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es la principal diferencia entre un estado y un nodo en búsqueda?",
                    options=[
                        "No hay diferencia; son sinónimos exactos.",
                        "Un estado es una configuración del dominio, mientras un nodo almacena un estado más su puntero al padre, acción generadora y costo acumulado g(n).",
                        "Un nodo pertenece al entorno físico y un estado a la cola de prioridad.",
                        "Un estado siempre tiene un único nodo asociado en cualquier árbol de búsqueda.",
                    ],
                    correct_index=1,
                    explanation="Múltiples nodos en el árbol pueden corresponder al mismo estado alcanzado por caminos distintos.",
                ),
                Question(
                    id="2.a-q2",
                    subtopic_id="2.a",
                    question_type="Selección múltiple",
                    prompt="¿Por qué es indispensable la abstracción al formular un problema de búsqueda?",
                    options=[
                        "Para aumentar el factor de ramificación b.",
                        "Para eliminar detalles irrelevantes del mundo real haciendo tratable el espacio de estados sin perder validez de las soluciones.",
                        "Para evitar definir una función de costo de paso.",
                        "Para convertir cualquier entorno estocástico en uno completamente aleatorio.",
                    ],
                    correct_index=1,
                    explanation="Una buena abstracción preserva las transiciones y metas esenciales reduciendo drásticamente |S|.",
                ),
                Question(
                    id="2.a-q3",
                    subtopic_id="2.a",
                    question_type="Cálculo / Traza",
                    prompt="En un árbol regular con factor de ramificación b=3 y profundidad d=4, ¿cuántos nodos hay exactamente en el nivel de profundidad 4 (raíz en nivel 0)?",
                    options=["12", "27", "81", "121"],
                    correct_index=2,
                    explanation="En el nivel d existen b^d nodos: 3^4 = 81 nodos (121 es el total acumulado desde nivel 0 a 4).",
                ),
                Question(
                    id="2.a-q4",
                    subtopic_id="2.a",
                    question_type="Caso aplicado",
                    prompt="Si en un grafo con ciclos ejecutamos búsqueda en árbol sin lista de explorados ni detección de ciclos, ¿qué riesgo inmediato enfrentamos?",
                    options=[
                        "Garantizar siempre optimalidad.",
                        "Entrar en bucles infinitos o sufrir explosión exponencial de nodos redundantes.",
                        "Reducir la complejidad espacial a O(1) manteniendo completitud.",
                        "Perder la validez del modelo de transición.",
                    ],
                    correct_index=1,
                    explanation="Los caminos cíclicos (A → B → A → B...) generan infinitos nodos en un árbol si no se controlan estados repetidos.",
                ),
                Question(
                    id="2.a-q5",
                    subtopic_id="2.a",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: Si un algoritmo de búsqueda es completo, necesariamente es también óptimo.",
                    options=["Verdadero", "Falso"],
                    correct_index=1,
                    explanation="Falso. Un algoritmo puede garantizar hallar *alguna* solución (completo) sin garantizar que sea la de menor costo (óptimo), como BFS con costos variables.",
                ),
            ],
        ),
        # ------------------------------------------------------------------
        # 2.b Búsquedas no informadas
        # ------------------------------------------------------------------
        Subtopic(
            id="2.b",
            code="2.b",
            title="Búsquedas no informadas",
            summary=(
                "Estrategias ciegas sin heurística de dominio: BFS, DFS, DLS, IDS y Búsqueda de "
                "Costo Uniforme (UCS). Análisis comparativo de completitud, optimalidad y complejidad."
            ),
            learning_objectives=[
                "Implementar y trazar BFS, DFS, DLS, IDS y UCS diferenciando la estructura de la frontera.",
                "Demostrar por qué IDS combina la completitud/optimalidad de BFS con la memoria lineal de DFS.",
                "Explicar por qué UCS verifica la prueba de meta al *extraer* el nodo de la frontera y no al generarlo.",
                "Comparar experimentalmente el desempeño de algoritmos no informados sobre un grafo real.",
            ],
            theory_markdown="""
### 1. Concepto de Búsqueda No Informada (Ciega)
Las estrategias **no informadas** solo utilizan la información contenida en la definición formal del problema (generación de sucesores y prueba de meta). No disponen de ninguna estimación de cuán cerca está un estado de la meta.

### 2. Estrategias Fundamentales
1. **Búsqueda en Anchura (BFS – *Breadth-First Search*):** frontera tipo cola **FIFO**. Expande todos los nodos a profundidad $d$ antes de pasar a $d+1$. Es óptima solo si todos los costos de paso son idénticos ($c=1$). Su cuello de botella principal es el **consumo exponencial de memoria** $O(b^d)$.
2. **Búsqueda en Profundidad (DFS – *Depth-First Search*):** frontera tipo pila **LIFO**. Memoria lineal $O(bm)$ en búsqueda en árbol, pero **incompleta** en espacios infinitos o con ciclos (sin control) y **no óptima**.
3. **Búsqueda en Profundidad Limitada (DLS):** impone un límite máximo de profundidad $\\ell$. Evita ramas infinitas pero es incompleta si $d > \\ell$.
4. **Búsqueda en Profundidad Iterativa (IDS – *Iterative Deepening Search*):** ejecuta DLS secuencialmente para $\\ell = 0, 1, 2, \\dots$ hasta hallar la meta. Aunque regenera niveles superiores, el costo asintótico sigue siendo $O(b^d)$ porque la mayoría de nodos reside en el último nivel, logrando **memoria lineal $O(bd)$** junto con **completitud y optimalidad** (costos uniformes).
5. **Búsqueda de Costo Uniforme (UCS – *Uniform-Cost Search* / Dijkstra):** frontera tipo **cola de prioridad** ordenada por $g(n)$. Es completa y óptima para cualquier costo de paso estrictamente positivo $c(s,a,s') \\ge \\epsilon > 0$.

### 3. Tabla Comparativa de Complejidad y Garantías
| Algoritmo | Frontera | Completo | Óptimo | Tiempo | Espacio |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **BFS** | Cola FIFO | Sí ($b$ finito) | Solo si $c=1$ | $O(b^d)$ | $O(b^d)$ |
| **UCS** | Min-Heap por $g(n)$ | Sí ($c \\ge \\epsilon > 0$) | **Sí** | $O(b^{1 + \\lfloor C^*/\\epsilon \\rfloor})$ | $O(b^{1 + \\lfloor C^*/\\epsilon \\rfloor})$ |
| **DFS** | Pila LIFO | No (árbol) / Sí (grafo finito) | No | $O(b^m)$ | $O(bm)$ |
| **DLS** | Pila con límite $\\ell$ | Solo si $\\ell \\ge d$ | No | $O(b^\\ell)$ | $O(b\\ell)$ |
| **IDS** | DLS iterativo | Sí ($b$ finito) | Solo si $c=1$ | $O(b^d)$ | **$O(bd)$** |

> **Regla crítica en UCS:** La prueba de meta debe aplicarse al **extraer (expandir)** el nodo de la cola de prioridad, nunca al generarlo, ya que el primer camino generado hacia la meta podría tener un costo $g(n)$ mayor que otro camino aún en la frontera.
""",
            key_formulas=[
                {
                    "name": "Nodos generados por IDS",
                    "latex": r"N(\text{IDS}) = d\,b + (d-1)b^2 + \dots + 1\cdot b^d = O(b^d)",
                    "description": "Para b=10 y d=5, la sobrecarga de IDS sobre BFS es apenas ~11%, reduciendo la memoria de exponencial a lineal.",
                },
                {
                    "name": "Complejidad de UCS",
                    "latex": r"O\!\left(b^{1 + \lfloor C^* / \varepsilon \rfloor}\right)",
                    "description": "Depende del costo óptimo C* y del costo mínimo de paso ε > 0.",
                },
            ],
            pseudocode="""FUNCIÓN Costo-Uniforme(problema):
    frontera ← ColaPrioridad(clave = g)
    frontera.INSERTAR(Nodo(problema.ESTADO_INICIAL, g=0))
    alcanzados ← {problema.ESTADO_INICIAL: 0}
    MIENTRAS NO frontera.VACÍA():
        nodo ← frontera.EXTRAER_MIN()
        SI problema.ES_META(nodo.ESTADO) ENTONCES RETORNAR Reconstruir-Camino(nodo)
        PARA CADA acción EN problema.ACCIONES(nodo.ESTADO):
            hijo ← Nodo-Hijo(problema, nodo, acción)
            SI hijo.ESTADO NO EN alcanzados O hijo.g < alcanzados[hijo.ESTADO]:
                alcanzados[hijo.ESTADO] ← hijo.g
                frontera.INSERTAR(hijo)
    RETORNAR FALLO""",
            case_study={
                "title": "Enrutamiento de Paquetes en Redes IP (OSPF / Dijkstra)",
                "body": (
                    "El protocolo OSPF (*Open Shortest Path First*) utiliza la búsqueda de costo uniforme (algoritmo de Dijkstra) "
                    "donde cada enlace tiene un costo inversamente proporcional a su ancho de banda. BFS fallaría aquí porque "
                    "un camino de menos saltos podría atravesar un enlace congestionado de baja capacidad, mientras UCS garantiza "
                    "la ruta de latencia/costo acumulado mínimo."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="2.b-sol-1",
                    title="Por qué BFS falla con costos variables y UCS encuentra el óptimo",
                    category="Teórico / Analítico",
                    statement=(
                        "Dado un grafo dirigido con aristas S→A (costo 1), A→G (costo 1) y S→G (costo 10), "
                        "compare la ruta devuelta por BFS y por UCS desde S hasta G."
                    ),
                    steps=[
                        "1. BFS expande S (profundidad 0), genera A y G (profundidad 1). Al inspeccionar G en profundidad 1, devuelve S → G con costo 10.",
                        "2. UCS extrae S (g=0), inserta (A, g=1) y (G, g=10). El mínimo en la frontera es A (g=1).",
                        "3. UCS expande A, genera (G, g=2) que mejora g(G)=10. Luego extrae (G, g=2) y termina devolviendo S → A → G.",
                    ],
                    final_answer="BFS devuelve S → G (costo 10, subóptimo); UCS devuelve S → A → G (costo 2, óptimo).",
                ),
                SolvedExercise(
                    id="2.b-sol-2",
                    title="Sobrecarga exacta de IDS frente a BFS",
                    category="Práctico / Algorítmico",
                    statement="Calcule la razón de nodos generados N(IDS) / N(BFS) para un árbol con b=10 y solución a profundidad d=5.",
                    steps=[
                        "1. N(BFS) = b + b^2 + b^3 + b^4 + b^5 = 10 + 100 + 1,000 + 10,000 + 100,000 = 111,110.",
                        "2. N(IDS) = 5(10) + 4(100) + 3(1,000) + 2(10,000) + 1(100,000) = 50 + 400 + 3,000 + 20,000 + 100,000 = 123,450.",
                        "3. Razón = 123,450 / 111,110 ≈ 1.111 (solo 11.1% más nodos generados).",
                    ],
                    final_answer="IDS genera solo un 11.1% más nodos que BFS, pero reduce el pico de memoria de ~100,000 nodos a ~50 nodos.",
                    code="""b, d = 10, 5
n_bfs = sum(b**k for k in range(1, d + 1))
n_ids = sum((d - k + 1) * (b**k) for k in range(1, d + 1))
print(f"BFS={n_bfs:,}, IDS={n_ids:,}, sobrecarga={(n_ids/n_bfs - 1)*100:.2f}%")""",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="2.b-prop-1",
                    title="Falla de UCS ante aristas de costo cero o negativo",
                    difficulty="Intermedio",
                    statement=(
                        "Explique qué ocurre con la completitud de UCS si existen ciclos de costo 0 (sin lista de "
                        "explorados) y qué ocurre con su optimalidad si existen aristas de costo negativo."
                    ),
                    hints=[
                        "Recuerde la condición c(s,a,s') >= ε > 0.",
                        "Construya un grafo de 3 nodos S, A, B con una arista A→B negativa.",
                    ],
                    solution=(
                        "Con ciclos de costo 0 sin control de explorados, UCS puede quedarse expandiendo el ciclo "
                        "infinitamente sin incrementar g(n). Con aristas negativas (ej. S→B costo 2, S→A costo 5, A→B costo -10), "
                        "UCS extrae B con g=2 y lo marca definitivo antes de descubrir el camino S→A→B de costo -5, "
                        "perdiendo la optimalidad (se requeriría Bellman-Ford)."
                    ),
                ),
                ProposedExercise(
                    id="2.b-prop-2",
                    title="Búsqueda Bidireccional y reducción de complejidad",
                    difficulty="Avanzado",
                    statement=(
                        "Demuestre cómo la búsqueda bidireccional (dos BFS simultáneos desde s0 y desde la meta) "
                        "reduce la complejidad temporal de O(b^d) a O(b^{d/2}) y mencione dos requisitos para poder aplicarla."
                    ),
                    hints=[
                        "Compare 10^10 con 2 × 10^5.",
                        "¿Qué se necesita saber sobre los predecesores de un estado y sobre el conjunto de metas?",
                    ],
                    solution=(
                        "Al expandir dos árboles de profundidad d/2 hasta que sus fronteras se intersecten, el número total "
                        "de nodos es O(2·b^{d/2}) = O(b^{d/2}) (ej. para b=10, d=6: 2,000 nodos vs. 1,000,000). Requisitos: "
                        "(1) las acciones deben ser reversibles (poder generar predecesores), y (2) la meta debe estar "
                        "explícitamente especificada (no solo una prueba abstracta como en N-Reinas)."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="2.b-q1",
                    subtopic_id="2.b",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es el algoritmo no informado preferido cuando el espacio de estados es muy grande, los costos de paso son uniformes y se desconoce la profundidad d de la solución?",
                    options=[
                        "BFS, por su bajo consumo de memoria.",
                        "DFS sin límite, por ser completo y óptimo.",
                        "IDS (Profundidad Iterativa), por combinar memoria O(bd) con completitud y optimalidad.",
                        "DLS con límite fijo l=3.",
                    ],
                    correct_index=2,
                    explanation="IDS mantiene memoria lineal O(bd) y asegura hallar la solución más superficial en tiempo O(b^d).",
                ),
                Question(
                    id="2.b-q2",
                    subtopic_id="2.b",
                    question_type="Selección múltiple",
                    prompt="En Búsqueda de Costo Uniforme (UCS), ¿cuándo debe ejecutarse la prueba de meta?",
                    options=[
                        "Inmediatamente al generar cada nodo hijo.",
                        "Al extraer el nodo de la cola de prioridad para expandirlo.",
                        "Solo cuando la frontera queda completamente vacía.",
                        "Antes de insertar el estado inicial.",
                    ],
                    correct_index=1,
                    explanation="Al extraer el nodo de menor g(n) se garantiza que ningún otro camino pendiente en la frontera pueda alcanzar ese estado con costo estrictamente menor (con costos positivos).",
                ),
                Question(
                    id="2.b-q3",
                    subtopic_id="2.b",
                    question_type="Cálculo / Traza",
                    prompt="En el simulador del Mapa de Rumania (Arad → Bucharest), ¿qué algoritmo encuentra la ruta más corta en kilómetros totales (418 km)?",
                    options=[
                        "BFS (Arad → Sibiu → Fagaras → Bucharest, 450 km).",
                        "UCS (Arad → Sibiu → Rimnicu Vilcea → Pitesti → Bucharest, 418 km).",
                        "DFS (garantiza siempre el camino más corto en distancia).",
                        "Ningún algoritmo no informado puede hallar 418 km.",
                    ],
                    correct_index=1,
                    explanation="BFS minimiza el número de saltos (3 saltos = 450 km), mientras UCS minimiza el costo acumulado en km (4 saltos = 418 km).",
                ),
                Question(
                    id="2.b-q4",
                    subtopic_id="2.b",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: La principal limitación práctica de BFS en problemas de gran escala suele ser la memoria RAM antes que el tiempo de CPU.",
                    options=["Verdadero", "Falso"],
                    correct_index=0,
                    explanation="Verdadero. BFS almacena O(b^d) nodos simultáneamente en frontera y explorados; con b=10 y d=12 la memoria requerida supera petabytes en cuestión de minutos.",
                ),
                Question(
                    id="2.b-q5",
                    subtopic_id="2.b",
                    question_type="Selección múltiple",
                    prompt="Si todos los costos de paso son iguales a una constante c > 0, ¿a qué algoritmo equivale UCS?",
                    options=["DFS", "BFS", "Hill Climbing", "Greedy Best-First"],
                    correct_index=1,
                    explanation="Cuando cada transición cuesta c constante, g(n) = c·profundidad(n), por lo que expandir por menor g(n) equivale exactamente a expandir nivel por nivel (BFS).",
                ),
            ],
            simulator_id="search_graph",
        ),
        # ------------------------------------------------------------------
        # 2.c Búsquedas heurísticas e informadas
        # ------------------------------------------------------------------
        Subtopic(
            id="2.c",
            code="2.c",
            title="Búsquedas heurísticas e informadas",
            summary=(
                "Uso de conocimiento específico del dominio mediante funciones heurísticas h(n): "
                "Greedy Best-First, A*, admisibilidad, consistencia, dominancia y diseño de heurísticas por relajación."
            ),
            learning_objectives=[
                "Distinguir la función de evaluación de Greedy Best-First f(n)=h(n) y de A* f(n)=g(n)+h(n).",
                "Demostrar formalmente las condiciones de admisibilidad y consistencia (monotonicidad) para la optimalidad de A*.",
                "Diseñar heurísticas admisibles mediante relajación de problemas y bases de datos de patrones.",
                "Comparar heurísticas mediante el concepto de dominancia (h2 ≥ h1).",
            ],
            theory_markdown="""
### 1. Funciones Heurísticas $h(n)$
Una **función heurística** $h(n)$ estima el costo mínimo restante desde el estado del nodo $n$ hasta el estado meta más cercano (con $h(n_{\\text{meta}}) = 0$). Incorporar $h(n)$ permite guiar la frontera hacia regiones prometedoras del espacio de estados.

### 2. Greedy Best-First Search vs. Algoritmo A*
- **Búsqueda Voraz Primero el Mejor (Greedy Best-First):** evalúa $f(n) = h(n)$. Suele ser rápida, pero **no es óptima** (ignora el costo ya recorrido $g(n)$) y es incompleta en árboles con ciclos.
- **Algoritmo A* (Hart, Nilsson & Raphael, 1968):** combina el costo real acumulado y la estimación futura:
  $$f(n) = g(n) + h(n)$$
  $f(n)$ representa el costo total estimado de la solución más barata que pasa por el nodo $n$.

### 3. Admisibilidad y Consistencia (Monotonicidad)
- **Heurística Admisible:** nunca sobrestima el costo real óptimo restante $h^*(n)$:
  $$0 \\le h(n) \\le h^*(n) \\quad \\forall n$$
  *Teorema:* Si $h(n)$ es admisible, **A* en árbol** (o en grafo permitiendo reabrir nodos si se halla un menor $g$) es **óptimo**.
- **Heurística Consistente (Monótona):** satisface la desigualdad triangular para toda transición $n \\xrightarrow{a} n'$:
  $$h(n) \\le c(n, a, n') + h(n')$$
  *Implicaciones clave:*
  1. Toda heurística consistente (con $h(\\text{meta})=0$) es **admisible**.
  2. $f(n)$ es no decreciente a lo largo de cualquier camino: $f(n') = g(n') + h(n') = g(n) + c(n,a,n') + h(n') \\ge g(n) + h(n) = f(n)$.
  3. En **A* en grafo** con $h$ consistente, la primera vez que un nodo es extraído de la frontera ya se conoce su camino óptimo $g^*(n)$ (no requiere reapertura) y A* es **óptimamente eficiente** entre algoritmos que expanden solo con la misma heurística.

### 4. Dominancia y Construcción de Heurísticas
Dadas dos heurísticas admisibles $h_1$ y $h_2$, decimos que **$h_2$ domina a $h_1$** si $h_2(n) \\ge h_1(n)$ para todo $n$. En ese caso, A* con $h_2$ nunca expande más nodos que A* con $h_1$ (salvo empates en $f = C^*$).

**Técnicas sistemáticas para inventar heurísticas admisibles:**
- **Relajación del problema:** eliminar restricciones de las acciones; el costo óptimo en el problema relajado es automáticamente admisible y consistente (ej. Distancia Manhattan en el 8-puzzle al relajar la restricción de que las casillas estén libres).
- **Combinación máxima:** si $h_1, \\dots, h_k$ son admisibles, entonces $h(n) = \\max(h_1(n), \\dots, h_k(n))$ también es admisible y domina a cada una.
- **Variantes de memoria acotada:** IDA* (*Iterative Deepening A**) y SMA* (*Simplified Memory-Bounded A**) resuelven el problema de memoria exponencial de A*.
""",
            key_formulas=[
                {
                    "name": "Función de Evaluación de A*",
                    "latex": r"f(n) = g(n) + h(n)",
                    "description": "Suma del costo exacto acumulado g(n) más la estimación heurística restante h(n).",
                },
                {
                    "name": "Condición de Consistencia",
                    "latex": r"h(n) \le c(n, a, n') + h(n')",
                    "description": "Desigualdad triangular que garantiza monotonicidad de f(n) y optimalidad de A* en grafo sin reapertura.",
                },
            ],
            pseudocode="""FUNCIÓN A-Estrella(problema, h):
    frontera ← ColaPrioridad(clave = g + h)
    frontera.INSERTAR(Nodo(problema.ESTADO_INICIAL, g=0))
    mejor_g ← {problema.ESTADO_INICIAL: 0}
    MIENTRAS NO frontera.VACÍA():
        nodo ← frontera.EXTRAER_MIN()
        SI problema.ES_META(nodo.ESTADO) ENTONCES RETORNAR Reconstruir-Camino(nodo)
        SI nodo.g > mejor_g[nodo.ESTADO] ENTONCES CONTINUAR
        PARA CADA acción EN problema.ACCIONES(nodo.ESTADO):
            hijo ← Nodo-Hijo(problema, nodo, acción)
            SI hijo.ESTADO NO EN mejor_g O hijo.g < mejor_g[hijo.ESTADO]:
                mejor_g[hijo.ESTADO] ← hijo.g
                frontera.INSERTAR(hijo)
    RETORNAR FALLO""",
            case_study={
                "title": "Navegación GPS y Planificación de Movimientos en Robótica (A* y Weighted A*)",
                "body": (
                    "Los sistemas de navegación vial usan A* (o A* bidireccional con *contraction hierarchies*) donde $g(n)$ "
                    "es el tiempo de conducción real acumulado y $h(n) = d_{\\text{geodésica}}(n, \\text{meta}) / v_{\\max}$ es "
                    "una cota inferior admisible y consistente del tiempo restante. En robótica con restricciones estrictas de "
                    "tiempo real suele usarse Weighted A* ($f = g + w\\cdot h$, con $w > 1$), sacrificando optimalidad exacta "
                    "(acotada a factor $w$) a cambio de una reducción drástica de nodos expandidos."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="2.c-sol-1",
                    title="Traza completa de A* desde Arad hasta Bucarest",
                    category="Práctico / Algorítmico",
                    statement=(
                        "Ejecute manualmente A* sobre el mapa de Rumania desde Arad hasta Bucarest utilizando la "
                        "distancia en línea recta $h_{SLD}$ e indique los valores $f=g+h$ en cada expansión."
                    ),
                    steps=[
                        "1. Inicio: Arad (g=0, h=366, f=366). Expande Arad -> Sibiu(140+253=393), Timisoara(118+329=447), Zerind(75+374=449).",
                        "2. Menor f: Sibiu (f=393). Expande Sibiu -> Rimnicu Vilcea(220+193=413), Fagaras(239+176=415), Oradea(291+380=671).",
                        "3. Menor f: Rimnicu Vilcea (f=413). Expande RV -> Pitesti(317+100=417), Craiova(366+160=526).",
                        "4. Menor f: Fagaras (f=415). Expande Fagaras -> Bucharest(450+0=450). ¡OJO: NO se detiene aún porque Pitesti tiene f=417 < 450!",
                        "5. Menor f: Pitesti (f=417). Expande Pitesti -> Bucharest(418+0=418), Craiova(455+160=615).",
                        "6. Menor f: Bucharest (f=418). Extrae meta y termina con ruta óptima de 418 km.",
                    ],
                    final_answer="Ruta óptima: Arad → Sibiu → Rimnicu Vilcea → Pitesti → Bucharest (418 km), expandiendo solo 6 nodos.",
                ),
                SolvedExercise(
                    id="2.c-sol-2",
                    title="Comparación de heurísticas por dominancia en el 8-puzzle",
                    category="Teórico / Analítico",
                    statement=(
                        "Compare h1 (número de fichas fuera de lugar) y h2 (suma de distancias Manhattan) en el 8-puzzle. "
                        "Demuestre que h2 es admisible y que h2 domina a h1."
                    ),
                    steps=[
                        "1. En cada paso, solo una ficha puede moverse a una casilla adyacente, cambiando su distancia Manhattan en a lo sumo 1.",
                        "2. Por tanto, cada ficha i requiere al menos d_Manhattan(i) movimientos independientes; sumar sobre todas las fichas es una cota inferior del costo real: h2(n) ≤ h*(n) (admisible).",
                        "3. Si una ficha está en su lugar, contribuye 0 a h1 y 0 a h2. Si está fuera de lugar, contribuye 1 a h1 y al menos 1 a h2 (su distancia Manhattan es ≥ 1).",
                        "4. Sumando sobre todas las fichas: h2(n) ≥ h1(n) para todo estado n.",
                    ],
                    final_answer="h2 es admisible y domina estrictamente a h1 (h2 ≥ h1), por lo que A* con h2 expande muchos menos nodos.",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="2.c-prop-1",
                    title="Heurística admisible pero NO consistente",
                    difficulty="Avanzado",
                    statement=(
                        "Construya un pequeño grafo de 4 nodos (S, A, B, G) con una heurística h que sea admisible "
                        "en todos los nodos pero viole la consistencia, y muestre por qué A* en grafo sin reapertura "
                        "puede devolver una ruta subóptima."
                    ),
                    hints=[
                        "Haga que exista una ruta barata a B pasando por A, pero que B sea expandido primero por una ruta cara debido a un h(A) grande y un h(B) pequeño.",
                    ],
                    solution=(
                        "Considere aristas: S→A (1), A→B (1), S→B (3), B→G (3). Costos óptimos reales: h*(S)=5, h*(A)=4, h*(B)=3, h*(G)=0. "
                        "Defina h(S)=5, h(A)=4, h(B)=1, h(G)=0. Es admisible (h ≤ h* en todos), pero viola consistencia en A→B: "
                        "h(A)=4 > c(A,B)+h(B)=1+1=2. Desde S se generan A(f=1+4=5) y B(f=3+1=4). Se extrae B primero con g=3; "
                        "si B se cierra permanentemente, cuando se expanda A (g=1) no se actualizará B a g=2, devolviendo S→B→G (costo 6) en vez de S→A→B→G (costo 5)."
                    ),
                ),
                ProposedExercise(
                    id="2.c-prop-2",
                    title="Efecto del peso w en Weighted A*",
                    difficulty="Intermedio",
                    statement=(
                        "Analice qué algoritmos conocidos se recuperan en $f(n) = g(n) + w \\cdot h(n)$ para "
                        "$w=0$, $w=1$ y $w \\to \\infty$, y demuestre que con $h$ admisible y $w > 1$ el costo "
                        "de la solución devuelta está acotado por $w \\cdot C^*$."
                    ),
                    hints=[
                        "Sustituya directamente w=0 y w=1 en f(n).",
                        "Considere el nodo n* sobre el camino óptimo que permanece en la frontera cuando se extrae una meta G.",
                    ],
                    solution=(
                        "Para w=0 se obtiene UCS; para w=1 se obtiene A*; cuando w → ∞ domina h(n) y se comporta como Greedy Best-First. "
                        "Si se extrae una meta G con costo g(G), cualquier nodo n* del camino óptimo aún en la frontera cumple "
                        "g(G) = f(G) ≤ f(n*) = g(n*) + w·h(n*) ≤ g(n*) + w·h*(n*) ≤ w·(g(n*) + h*(n*)) = w·C*."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="2.c-q1",
                    subtopic_id="2.c",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es la condición matemática de admisibilidad de una heurística h(n)?",
                    options=[
                        "h(n) ≥ h*(n) para todo n.",
                        "0 ≤ h(n) ≤ h*(n) para todo n (nunca sobrestima el costo real restante).",
                        "h(n) = g(n) para todo n.",
                        "h(n) debe ser estrictamente creciente hacia la meta.",
                    ],
                    correct_index=1,
                    explanation="Una heurística es admisible si jamás sobrestima el costo mínimo real h*(n) hasta la meta.",
                ),
                Question(
                    id="2.c-q2",
                    subtopic_id="2.c",
                    question_type="Selección múltiple",
                    prompt="Si h1 y h2 son dos heurísticas admisibles tales que h2(n) ≥ h1(n) para todo n, ¿cuál afirmación es correcta?",
                    options=[
                        "h1 es mejor porque expande menos nodos.",
                        "h2 domina a h1 y A* con h2 expandirá menos o igual cantidad de nodos (salvo empates en C*).",
                        "h(n) = h1(n) + h2(n) siempre es admisible.",
                        "h2 deja de ser consistente automáticamente.",
                    ],
                    correct_index=1,
                    explanation="Mientras más cercana a h*(n) por debajo sea una heurística admisible, más informada es y mejor poda el árbol.",
                ),
                Question(
                    id="2.c-q3",
                    subtopic_id="2.c",
                    question_type="Cálculo / Traza",
                    prompt="En un problema, h(A)=10, h(B)=4 y el costo real de la arista A→B es c(A,B)=3. ¿Es h consistente en esta arista?",
                    options=[
                        "Sí, porque 10 ≥ 3 + 4.",
                        "No, porque viola h(A) ≤ c(A,B) + h(B) dado que 10 > 7.",
                        "Sí, porque h(B) < h(A).",
                        "No se puede saber sin conocer g(A).",
                    ],
                    correct_index=1,
                    explanation="La consistencia exige h(A) ≤ c(A,B) + h(B). Aquí 10 > 3 + 4 = 7, por lo que no es consistente.",
                ),
                Question(
                    id="2.c-q4",
                    subtopic_id="2.c",
                    question_type="Caso aplicado",
                    prompt="¿Qué sucede con la optimalidad de A* si multiplicamos una heurística admisible h por 2 (es decir, f = g + 2h)?",
                    options=[
                        "Se mantiene la optimalidad exacta siempre.",
                        "Se pierde la garantía de optimalidad exacta (la solución puede costar hasta 2·C*), pero suele acelerar mucho la búsqueda.",
                        "El algoritmo se vuelve equivalente a BFS.",
                        "Deja de ser completo en grafos finitos.",
                    ],
                    correct_index=1,
                    explanation="2h puede sobrestimar h*, convirtiendo el algoritmo en Weighted A* con factor de suboptimalidad acotado por w=2.",
                ),
                Question(
                    id="2.c-q5",
                    subtopic_id="2.c",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: Si h1 y h2 son heurísticas admisibles, entonces h(n) = max(h1(n), h2(n)) también es admisible.",
                    options=["Verdadero", "Falso"],
                    correct_index=0,
                    explanation="Verdadero. Si h1(n) ≤ h*(n) y h2(n) ≤ h*(n), entonces su máximo también cumple max(h1(n), h2(n)) ≤ h*(n) y domina a ambas.",
                ),
            ],
            simulator_id="search_graph",
        ),
        # ------------------------------------------------------------------
        # 2.d Búsqueda estocástica (HC, TS)
        # ------------------------------------------------------------------
        Subtopic(
            id="2.d",
            code="2.d",
            title="Búsqueda estocástica (HC, TS)",
            summary=(
                "Búsqueda local y optimización combinatoria/continua en paisajes de estado: "
                "Ascenso de Colinas (Hill Climbing) y sus variantes, junto con Búsqueda Tabú (Tabu Search)."
            ),
            learning_objectives=[
                "Distinguir problemas donde importa el estado final (optimización) de aquellos donde importa la trayectoria.",
                "Identificar las patologías de Hill Climbing: óptimos locales, mesetas y crestas.",
                "Formular los componentes de Tabu Search: memoria a corto plazo (lista tabú), tenencia tabú y criterio de aspiración.",
                "Experimentar comparativamente cómo Tabu Search escapa de óptimos locales donde Hill Climbing queda atrapado.",
            ],
            theory_markdown="""
### 1. Búsqueda Local y Paisaje de Espacio de Estados
En muchos problemas científicos y de ingeniería (diseño de circuitos, calendarización, calibración de hiperparámetros, TSP), el camino hacia la solución es irrelevante: solo importa el **estado final** que optimiza una función objetivo $f(x)$. Los algoritmos de **búsqueda local** operan manteniendo uno (o pocos) estados actuales y moviéndose a estados vecinos $x' \\in \\mathcal{N}(x)$, con **memoria $O(1)$**.

### 2. Hill Climbing (HC – Ascenso de Colinas)
**Hill Climbing** es un bucle voraz que en cada iteración se desplaza hacia un vecino que mejora estrictamente $f(x)$ y se detiene cuando ningún vecino mejora el valor actual.

**Patologías geométricas del paisaje:**
- **Máximos/mínimos locales:** picos inferiores al óptimo global donde todo vecino empeora $f(x)$.
- **Mesetas (*plateaus*) y hombros:** regiones planas donde $f(x') = f(x)$, estancando la dirección de ascenso.
- **Crestas (*ridges*):** secuencias de máximos locales alineados en una dirección no cubierta por los movimientos elementales.

**Variantes clásicas para mitigar estancamiento:**
- *Stochastic Hill Climbing:* elige probabilísticamente entre vecinos ascendentes.
- *First-Choice Hill Climbing:* genera sucesores aleatorios hasta hallar uno mejor (útil con vecindades enormes).
- *Random-Restart Hill Climbing:* reinicia desde múltiples puntos aleatorios; si la probabilidad de caer en la cuenca global es $p$, el número esperado de reinicios es $1/p$.

### 3. Tabu Search (TS – Búsqueda Tabú, Glover 1986)
**Tabu Search** supera el estancamiento de HC permitiendo **movimientos de empeoramiento** cuando se alcanza un óptimo local, pero evitando regresar inmediatamente al mismo óptimo (ciclado) mediante **memoria adaptativa**:
1. **Lista Tabú ($T$):** almacena atributos de movimientos recientes prohibidos durante un número de iteraciones llamado **tenencia tabú** (*tabu tenure*).
2. **Criterio de Aspiración:** anula el estatus tabú de un movimiento si este produce una solución estrictamente mejor que el **mejor óptimo global conocido** $f(x^*)$.
3. **Intensificación y Diversificación (memoria a largo plazo):** frecuencias de atributos para explorar intensivamente regiones prometedoras o forzar saltos hacia zonas inexploradas.
""",
            key_formulas=[
                {
                    "name": "Regla de Transición de Tabu Search",
                    "latex": r"x_{t+1} = \arg\max_{x' \in \mathcal{N}(x_t) \setminus T_t \,\cup\, \mathcal{A}(x_t)} f(x')",
                    "description": "Selecciona el mejor vecino admisible (no tabú o que satisface el criterio de aspiración A), incluso si f(x') < f(x_t).",
                },
                {
                    "name": "Reinicios Esperados en Random-Restart HC",
                    "latex": r"\mathbb{E}[R] = \frac{1}{p_{\text{global}}}",
                    "description": "Si la cuenca del óptimo global ocupa fracción p del espacio, se requieren en promedio 1/p reinicios.",
                },
            ],
            pseudocode="""FUNCIÓN Tabu-Search(x0, tenencia, max_iter):
    x ← x0;  mejor ← x0
    lista_tabú ← ColaFIFO(capacidad=tenencia)
    PARA t = 1 HASTA max_iter:
        candidatos ← Vecinos(x)
        x_sig ← Mejor vecino en candidatos tal que (mov(x→x_sig) NO EN lista_tabú) O (f(x_sig) > f(mejor))
        x ← x_sig
        lista_tabú.AGREGAR(movimiento_inverso)
        SI f(x) > f(mejor) ENTONCES mejor ← x
    RETORNAR mejor""",
            case_study={
                "title": "Programación de Horarios Universitarios y Turnos Hospitalarios (Timetabling)",
                "body": (
                    "En problemas NP-duros de asignación de turnos médicos con decenas de restricciones blandas (equidad de "
                    "noches, descanso mínimo, preferencias), Hill Climbing se atasca rápidamente en asignaciones con penalizaciones "
                    "altas. Tabu Search con vecindades de intercambio de turnos (swap) y tenencia adaptativa logra soluciones "
                    "cercanas al óptimo en segundos, siendo uno de los métodos estándar en investigación operativa."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="2.d-sol-1",
                    title="Escapando de un óptimo local mediante Lista Tabú",
                    category="Teórico / Analítico",
                    statement=(
                        "Considere un espacio discreto lineal de 5 estados con valores f(1)=4, f(2)=8, f(3)=6, f(4)=7, f(5)=10 "
                        "y vecindad ±1. Iniciando en x=1, trace Hill Climbing y luego Tabu Search (tenencia=2)."
                    ),
                    steps=[
                        "1. Hill Climbing: inicia en x=1 (f=4) → único vecino x=2 (f=8 > 4) → vecinos de x=2 son x=1 (4) y x=3 (6), ambos menores que 8 → HC se detiene atrapado en el óptimo local x=2 (f=8).",
                        "2. Tabu Search (tenencia=2): t=0: x=1 (mejor=1, f=4). t=1: va a x=2 (f=8, mejor=2, Tabú={1}).",
                        "3. t=2: vecinos de x=2 son {1 (tabú), 3 (f=6)}. Acepta movimiento de empeoramiento x=3 (f=6, Tabú={1,2}).",
                        "4. t=3: vecinos de x=3 son {2 (tabú), 4 (f=7)}. Avanza a x=4 (f=7, Tabú={2,3}).",
                        "5. t=4: vecinos de x=4 son {3 (tabú), 5 (f=10)}. Avanza a x=5 (f=10, nuevo óptimo global encontrado).",
                    ],
                    final_answer="HC queda atrapado en x=2 (f=8). Tabu Search acepta el descenso temporal a x=3 y alcanza el óptimo global x=5 (f=10).",
                ),
                SolvedExercise(
                    id="2.d-sol-2",
                    title="Cálculo de probabilidad de éxito con Random-Restart Hill Climbing",
                    category="Práctico / Algorítmico",
                    statement=(
                        "En el problema de 8-Reinas, Hill Climbing básico desde un estado aleatorio tiene una probabilidad "
                        "de éxito de p=0.14 (14%). ¿Cuántos reinicios independientes se requieren para garantizar una "
                        "probabilidad ≥ 99% de encontrar una solución válida?"
                    ),
                    steps=[
                        "1. Probabilidad de fallar en un intento: 1 - p = 0.86.",
                        "2. Probabilidad de fallar en k intentos independientes: (0.86)^k.",
                        "3. Queremos 1 - (0.86)^k ≥ 0.99  ⟺  (0.86)^k ≤ 0.01.",
                        "4. Tomando logaritmos: k ≥ ln(0.01) / ln(0.86) = -4.6052 / -0.1508 ≈ 30.53.",
                    ],
                    final_answer="Se requieren k = 31 reinicios aleatorios para superar el 99% de probabilidad de éxito (promedio esperado: 1/0.14 ≈ 7.14 intentos).",
                    code="""import math
p = 0.14
k = math.ceil(math.log(0.01) / math.log(1 - p))
print(f"Reinicios para 99% de éxito: {k} | Esperado: {1/p:.2f}")""",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="2.d-prop-1",
                    title="Rol del criterio de aspiración en Tabu Search",
                    difficulty="Básico",
                    statement=(
                        "¿Por qué guardar *atributos* de movimientos en la lista tabú (en lugar de soluciones completas) "
                        "hace indispensable definir un criterio de aspiración?"
                    ),
                    hints=[
                        "Piense en que un atributo prohibido puede estar presente tanto en soluciones ya visitadas como en soluciones nunca vistas de excelente calidad.",
                    ],
                    solution=(
                        "Almacenar soluciones completas es costoso en memoria y comparación, por lo que Tabu Search prohíbe "
                        "atributos (ej. 'no intercambiar las tareas i y j'). Sin embargo, esa prohibición puede bloquear "
                        "accidentalmente un movimiento hacia una solución inédita que supera el mejor global actual. El "
                        "**criterio de aspiración** revoca la prohibición tabú precisamente cuando el vecino mejora el mejor "
                        "global histórico, evitando perder óptimos sin riesgo de ciclado."
                    ),
                ),
                ProposedExercise(
                    id="2.d-prop-2",
                    title="Sensibilidad a la tenencia tabú (Tabu Tenure)",
                    difficulty="Intermedio",
                    statement=(
                        "Analice el comportamiento de Tabu Search cuando la tenencia tabú es (a) demasiado pequeña (ej. L=1) "
                        "y (b) demasiado grande (cercana al tamaño de la vecindad)."
                    ),
                    hints=[
                        "Considere el equilibrio entre evitar ciclos y mantener suficientes grados de libertad en la vecindad.",
                    ],
                    solution=(
                        "(a) Si L es demasiado pequeña, el algoritmo vuelve rápidamente a óptimos locales previos, generando "
                        "**ciclado** y pobre diversificación. (b) Si L es demasiado grande, restringe excesivamente los "
                        "movimientos factibles, impidiendo la intensificación alrededor de buenas cuencas y forzando "
                        "trayectorias erráticas. En la práctica se suele usar tenencia reactiva o aleatoria en un intervalo $[L_{\\min}, L_{\\max}]$."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="2.d-q1",
                    subtopic_id="2.d",
                    question_type="Selección múltiple",
                    prompt="¿Por qué Hill Climbing estándar se detiene prematuramente en funciones multimodales?",
                    options=[
                        "Porque consume demasiada memoria exponencial.",
                        "Porque solo acepta movimientos que mejoran estrictamente la función objetivo y queda atrapado en óptimos locales o mesetas.",
                        "Porque requiere conocer la derivada segunda exacta.",
                        "Porque siempre explora el espacio completo antes de decidir.",
                    ],
                    correct_index=1,
                    explanation="Al ser puramente voraz (nunca acepta empeoramientos), Hill Climbing no puede descender de un pico local para cruzar un valle hacia el óptimo global.",
                ),
                Question(
                    id="2.d-q2",
                    subtopic_id="2.d",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es la función principal de la Lista Tabú en Tabu Search?",
                    options=[
                        "Guardar las mejores soluciones para cruzarlas genéticamente.",
                        "Prohibir temporalmente movimientos recientes (o sus inversos) para evitar ciclar alrededor de óptimos locales ya visitados.",
                        "Eliminar soluciones que no satisfacen la desigualdad triangular.",
                        "Reemplazar la función objetivo por una distancia euclidiana.",
                    ],
                    correct_index=1,
                    explanation="La memoria a corto plazo (lista tabú) impide deshacer movimientos recientes, forzando la exploración fuera de cuencas locales.",
                ),
                Question(
                    id="2.d-q3",
                    subtopic_id="2.d",
                    question_type="Caso aplicado",
                    prompt="En una iteración de Tabu Search, un movimiento marcado como tabú conduce a una solución mejor que cualquier otra encontrada hasta ahora. ¿Qué debe hacer el algoritmo?",
                    options=[
                        "Rechazarlo obligatoriamente porque está en la lista tabú.",
                        "Aceptarlo aplicando el criterio de aspiración.",
                        "Reiniciar el algoritmo desde cero.",
                        "Duplicar la tenencia tabú inmediatamente.",
                    ],
                    correct_index=1,
                    explanation="El criterio de aspiración estándar anula la condición tabú cuando el movimiento mejora el récord global (imposible que sea un ciclo si mejora estrictamente el máximo histórico).",
                ),
                Question(
                    id="2.d-q4",
                    subtopic_id="2.d",
                    question_type="Cálculo / Traza",
                    prompt="Si un algoritmo de Hill Climbing con reinicios aleatorios tiene una probabilidad de 20% (p=0.2) de alcanzar el óptimo global en cada ejecución, ¿cuál es el número esperado de ejecuciones hasta lograrlo?",
                    options=["2", "5", "10", "20"],
                    correct_index=1,
                    explanation="Para ensayos geométricos independientes, E[R] = 1/p = 1/0.2 = 5 ejecuciones en promedio.",
                ),
                Question(
                    id="2.d-q5",
                    subtopic_id="2.d",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: Tabu Search permite seleccionar en una iteración una solución vecina con peor valor de función objetivo que la solución actual.",
                    options=["Verdadero", "Falso"],
                    correct_index=0,
                    explanation="Verdadero. Aceptar el mejor vecino no tabú aun cuando empeore f(x) es el mecanismo esencial que permite a Tabu Search escapar de óptimos locales.",
                ),
            ],
            simulator_id="metaheuristics",
        ),
        # ------------------------------------------------------------------
        # 2.e Búsqueda basada en la población (GA, ACO, PSO)
        # ------------------------------------------------------------------
        Subtopic(
            id="2.e",
            code="2.e",
            title="Búsqueda basada en la población (GA, ACO, PSO)",
            summary=(
                "Metaheurísticas bioinspiradas que evolucionan simultáneamente un conjunto de "
                "soluciones candidatas: Algoritmos Genéticos (GA), Optimización por Colonia de Hormigas (ACO) "
                "y Optimización por Enjambre de Partículas (PSO)."
            ),
            learning_objectives=[
                "Diseñar los operadores de un Algoritmo Genético (representación, selección, cruce, mutación y elitismo).",
                "Formular las reglas probabilísticas de construcción y actualización de feromonas en ACO.",
                "Analizar las ecuaciones de velocidad y posición en PSO (inercia, componente cognitiva y componente social).",
                "Equilibrar exploración (diversificación) y explotación (intensificación) en optimización estocástica.",
            ],
            theory_markdown="""
### 1. Paradigma Poblacional: Exploración vs. Explotación
A diferencia de la búsqueda basada en trayectoria única (HC, TS), las **metaheurísticas poblacionales** mantienen un conjunto paralelo de $N$ soluciones candidatas que intercambian información. Esto aporta robustez frente a funciones multimodales, no diferenciables o ruidosas, gestionando dinámicamente el compromiso entre **exploración global** y **explotación local**.

### 2. Algoritmos Genéticos (GA – Holland, 1975)
Inspirados en la evolución darwiniana, codifican cada solución como un **cromosoma** evaluado por una función de aptitud (*fitness*) $f(x)$:
- **Selección:** favorece individuos de mayor fitness (ruleta proporcional, torneo de tamaño $k$, ranking).
- **Cruce (*Crossover*):** combina material genético de dos padres (un punto, uniforme, cruce aritmético/SBX en reales, PMX/OX en permutaciones).
- **Mutación:** introduce perturbaciones aleatorias con probabilidad $p_m$ para preservar diversidad y evitar convergencia prematura.
- **Elitismo:** preserva sin alteración los $e$ mejores individuos de cada generación, garantizando monotonicidad del mejor fitness encontrado.

### 3. Optimización por Colonia de Hormigas (ACO – Dorigo, 1992)
Inspirada en el comportamiento estigmérgico de forrajeo de hormigas en grafos combinatorios (ej. TSP, ruteo de vehículos):
- Cada hormiga $k$ en el nodo $i$ elige probabilísticamente el siguiente nodo factible $j \\in \\mathcal{N}_i^k$ combinando el rastro de **feromona** $\\tau_{ij}$ y la **información heurística** $\\eta_{ij} = 1/d_{ij}$:
  $$P_{ij}^k = \\frac{[\\tau_{ij}]^{\\alpha} [\\eta_{ij}]^{\\beta}}{\\sum_{l \\in \\mathcal{N}_i^k} [\\tau_{il}]^{\\alpha} [\\eta_{il}]^{\\beta}}$$
- **Actualización y evaporación de feromonas:** la evaporación $\\rho \\in (0,1)$ evita la convergencia prematura en rutas subóptimas:
  $$\\tau_{ij}(t+1) = (1 - \\rho)\\tau_{ij}(t) + \\sum_{k=1}^{m} \\Delta \\tau_{ij}^k$$

### 4. Optimización por Enjambre de Partículas (PSO – Kennedy & Eberhart, 1995)
Diseñada principalmente para espacios continuos $\\mathbb{R}^D$. Cada partícula $i$ posee posición $\\mathbf{x}_i$, velocidad $\\mathbf{v}_i$, mejor posición personal $\\mathbf{p}_i$ (*pbest*) y conocimiento de la mejor posición global del enjambre $\\mathbf{g}$ (*gbest*):
$$\\mathbf{v}_i(t+1) = w\\,\\mathbf{v}_i(t) + c_1 r_1 (\\mathbf{p}_i - \\mathbf{x}_i(t)) + c_2 r_2 (\\mathbf{g} - \\mathbf{x}_i(t))$$
$$\\mathbf{x}_i(t+1) = \\mathbf{x}_i(t) + \\mathbf{v}_i(t+1)$$
donde $w$ es el **peso de inercia**, $c_1$ el coeficiente **cognitivo** (confianza en la experiencia propia), $c_2$ el coeficiente **social** (atracción hacia el líder) y $r_1, r_2 \\sim U(0,1)$.
""",
            key_formulas=[
                {
                    "name": "Regla de Transición en ACO",
                    "latex": r"P_{ij}^k = \frac{[\tau_{ij}]^\alpha [\eta_{ij}]^\beta}{\sum_{l \in \mathcal{N}_i^k} [\tau_{il}]^\alpha [\eta_{il}]^\beta}",
                    "description": "Balancea la memoria colectiva (feromona τ con peso α) y la visibilidad local (heurística η con peso β).",
                },
                {
                    "name": "Actualización de Velocidad en PSO",
                    "latex": r"\mathbf{v}_i(t+1) = w\mathbf{v}_i(t) + c_1 r_1 (\mathbf{p}_i - \mathbf{x}_i(t)) + c_2 r_2 (\mathbf{g} - \mathbf{x}_i(t))",
                    "description": "Combina inercia, memoria personal (pbest) e influencia social (gbest).",
                },
            ],
            pseudocode="""FUNCIÓN Algoritmo-Genético(N, G_max, p_c, p_m):
    P ← Inicializar-Población-Aleatoria(N)
    PARA gen = 1 HASTA G_max:
        Evaluar-Fitness(P)
        P_nueva ← [Mejor-Individuo(P)]  // Elitismo
        MIENTRAS |P_nueva| < N:
            p1, p2 ← Selección-Torneo(P)
            hijo ← Cruce(p1, p2, p_c)
            hijo ← Mutación(hijo, p_m)
            P_nueva.AGREGAR(hijo)
        P ← P_nueva
    RETORNAR Mejor-Individuo(P)""",
            case_study={
                "title": "Diseño Óptimo de Redes Eléctricas y Ruteo de Flotas (ACO / PSO / GA)",
                "body": (
                    "En ingeniería aplicada, la elección de la metaheurística depende de la geometría del dominio: **ACO** sobresale "
                    "en grafos discretos (rutas de distribución con ventanas de tiempo, VRPTW), **PSO** destaca en optimización "
                    "continua sin gradientes (sintonización de controladores PID, despacho económico de potencia) y **GA** ofrece "
                    "máxima versatilidad en problemas mixtos (selección de características + arquitectura de modelos)."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="2.e-sol-1",
                    title="Cálculo de probabilidades de selección en ACO",
                    category="Práctico / Algorítmico",
                    statement=(
                        "Una hormiga en el nodo A puede ir a B (distancia d=2, feromona τ=1.0) o a C (distancia d=5, "
                        "feromona τ=3.0). Con α=1 y β=2 (donde η=1/d), calcule la probabilidad de elegir B y C."
                    ),
                    steps=[
                        "1. Calcular heurística η = 1/d: η_AB = 1/2 = 0.5; η_AC = 1/5 = 0.2.",
                        "2. Numerador para B: (τ_AB)^1 · (η_AB)^2 = 1.0 × (0.5)^2 = 0.25.",
                        "3. Numerador para C: (τ_AC)^1 · (η_AC)^2 = 3.0 × (0.2)^2 = 3.0 × 0.04 = 0.12.",
                        "4. Suma total = 0.25 + 0.12 = 0.37.",
                        "5. P(A→B) = 0.25 / 0.37 ≈ 0.6757 (67.6%); P(A→C) = 0.12 / 0.37 ≈ 0.3243 (32.4%).",
                    ],
                    final_answer="P(A→B) = 67.57% y P(A→C) = 32.43%. Aunque C tiene el triple de feromona, el peso β=2 hace dominar la menor distancia de B.",
                    code="""num_B = (1.0 ** 1) * ((1 / 2) ** 2)
num_C = (3.0 ** 1) * ((1 / 5) ** 2)
total = num_B + num_C
print(f"P(B)={num_B/total:.4f}, P(C)={num_C/total:.4f}")""",
                ),
                SolvedExercise(
                    id="2.e-sol-2",
                    title="Actualización paso a paso de una partícula en PSO",
                    category="Práctico / Algorítmico",
                    statement=(
                        "Una partícula 1D está en x(t)=2.0 con v(t)=0.5, pbest=3.0, gbest=5.0. Si w=0.7, c1=1.5, c2=1.5 "
                        "y en esta iteración r1=0.4, r2=0.6, calcule v(t+1) y x(t+1)."
                    ),
                    steps=[
                        "1. Inercia: w·v(t) = 0.7 × 0.5 = 0.35.",
                        "2. Componente cognitiva: c1·r1·(pbest - x) = 1.5 × 0.4 × (3.0 - 2.0) = 0.60.",
                        "3. Componente social: c2·r2·(gbest - x) = 1.5 × 0.6 × (5.0 - 2.0) = 0.9 × 3.0 = 2.70.",
                        "4. Nueva velocidad: v(t+1) = 0.35 + 0.60 + 2.70 = 3.65.",
                        "5. Nueva posición: x(t+1) = 2.0 + 3.65 = 5.65 (sobrepasa ligeramente gbest, explorando más allá del líder).",
                    ],
                    final_answer="v(t+1) = 3.65 y x(t+1) = 5.65.",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="2.e-prop-1",
                    title="Cruce válido para permutaciones en el TSP",
                    difficulty="Intermedio",
                    statement=(
                        "Explique por qué el cruce de un punto estándar falla al codificar el Problema del Viajante (TSP) "
                        "como una permutación de ciudades, y aplique el operador Order Crossover (OX) a los padres "
                        "P1=[1,2,3,4,5,6] y P2=[3,5,6,1,2,4] con segmento central [posiciones 2..3] (índices 0-based)."
                    ),
                    hints=[
                        "El cruce estándar puede duplicar ciudades y omitir otras.",
                        "En OX, copie el segmento [3,4] de P1 y rellene las posiciones restantes en el orden cíclico de P2 omitiendo 3 y 4.",
                    ],
                    solution=(
                        "El cruce de un punto genera hijos inválidos con ciudades repetidas y faltantes. Con **Order Crossover (OX)**: "
                        "copiamos segmento P1[2:4] = [3, 4] en las posiciones 2 y 3 del hijo: `[_, _, 3, 4, _, _]`. "
                        "Recorriendo P2 desde la posición 4 en orden circular: `2, 4(omitir), 3(omitir), 5, 6, 1`. "
                        "Rellenamos desde la posición 4 circularmente: pos4=2, pos5=5, pos0=6, pos1=1 -> Hijo válido: `[6, 1, 3, 4, 2, 5]`."
                    ),
                ),
                ProposedExercise(
                    id="2.e-prop-2",
                    title="Dinámica del peso de inercia w en PSO",
                    difficulty="Básico",
                    statement=(
                        "Justifique por qué en PSO suele implementarse una disminución lineal del peso de inercia $w(t)$ "
                        "desde 0.9 hasta 0.4 a lo largo de las iteraciones en lugar de mantenerlo constante."
                    ),
                    hints=[
                        "Relacione w alto con velocidad grande (exploración global) y w bajo con convergencia fina (explotación).",
                    ],
                    solution=(
                        "Al inicio de la búsqueda, un $w$ alto (~0.9) preserva el impulso de las partículas permitiéndoles "
                        "atravesar grandes regiones del espacio (exploración global). Hacia el final, reducir $w$ (~0.4) "
                        "amortigua las oscilaciones alrededor de *gbest* y *pbest*, permitiendo una explotación precisa de la cuenca óptima."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="2.e-q1",
                    subtopic_id="2.e",
                    question_type="Selección múltiple",
                    prompt="¿Cuál es el propósito principal de la evaporación de feromonas (factor 1 - ρ) en ACO?",
                    options=[
                        "Aumentar indefinidamente el peso de la primera ruta encontrada.",
                        "Olvidar progresivamente malas rutas y evitar la convergencia prematura hacia óptimos locales.",
                        "Convertir el algoritmo en una búsqueda determinista sin probabilidades.",
                        "Eliminar la necesidad de la función heurística η.",
                    ],
                    correct_index=1,
                    explanation="Sin evaporación, las feromonas depositadas inicialmente dominarían indefinidamente, bloqueando la exploración de mejores rutas descubiertas después.",
                ),
                Question(
                    id="2.e-q2",
                    subtopic_id="2.e",
                    question_type="Selección múltiple",
                    prompt="En un Algoritmo Genético, ¿qué riesgo surge si la presión de selección es excesivamente alta y la tasa de mutación es cero?",
                    options=[
                        "Búsqueda puramente aleatoria sin convergencia.",
                        "Convergencia prematura por pérdida de diversidad genética en un óptimo local.",
                        "Garantía matemática de hallar el óptimo global en tiempo polinomial.",
                        "Aumento exponencial del tamaño del cromosoma.",
                    ],
                    correct_index=1,
                    explanation="Sin mutación y con selección muy agresiva, clones de un individuo subóptimo dominan rápidamente la población.",
                ),
                Question(
                    id="2.e-q3",
                    subtopic_id="2.e",
                    question_type="Selección múltiple",
                    prompt="En la ecuación de velocidad de PSO, ¿qué ocurre si fijamos c1 = 0 y c2 > 0?",
                    options=[
                        "El modelo se vuelve puramente cognitivo (partículas aisladas).",
                        "El modelo se vuelve puramente social (todas las partículas son atraídas únicamente por el mejor global, acelerando convergencia pero aumentando riesgo de óptimo local).",
                        "Las partículas dejan de moverse por completo.",
                        "Se convierte en un Algoritmo Genético.",
                    ],
                    correct_index=1,
                    explanation="c1 pondera la memoria personal (pbest) y c2 la atracción social (gbest). Con c1=0 desaparece la componente cognitiva.",
                ),
                Question(
                    id="2.e-q4",
                    subtopic_id="2.e",
                    question_type="Caso aplicado",
                    prompt="Para optimizar 25 parámetros reales continuos de un modelo físico costoso de evaluar y sin derivadas analíticas, ¿cuál de estas tres metaheurísticas está diseñada de forma más natural para ese espacio?",
                    options=[
                        "PSO (o GA real-codificado).",
                        "ACO clásico sobre grafos discretos.",
                        "BFS sobre una grilla discreta.",
                        "DFS con límite 5.",
                    ],
                    correct_index=0,
                    explanation="PSO opera nativamente mediante vectores de posición y velocidad en espacios continuos R^D.",
                ),
                Question(
                    id="2.e-q5",
                    subtopic_id="2.e",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: Según el teorema 'No Free Lunch' (Wolpert & Macready), ninguna metaheurística poblacional supera a todas las demás promediada sobre la totalidad de problemas de optimización posibles.",
                    options=["Verdadero", "Falso"],
                    correct_index=0,
                    explanation="Verdadero. El desempeño superior de GA, ACO o PSO depende de cuán bien se alinee su sesgo inductivo y sus operadores con la estructura del problema específico.",
                ),
            ],
            simulator_id="metaheuristics",
        ),
        # ------------------------------------------------------------------
        # 2.f Problemas de satisfacción de restricciones (CSP)
        # ------------------------------------------------------------------
        Subtopic(
            id="2.f",
            code="2.f",
            title="Problemas de satisfacción de restricciones (CSP)",
            summary=(
                "Representación factorizada de estados, backtracking sistemático, heurísticas de "
                "ordenamiento (MRV, Grado, LCV), propagación de restricciones (Forward Checking, AC-3) y estructura del grafo."
            ),
            learning_objectives=[
                "Formalizar problemas combinatorios como CSP mediante variables X, dominios D y restricciones C.",
                "Aplicar búsqueda con retroceso (Backtracking) optimizada con MRV, heurística de grado y LCV.",
                "Ejecutar manualmente el algoritmo AC-3 para lograr consistencia de arco y detectar fallos tempranos.",
                "Aprovechar la estructura del grafo de restricciones (árboles, cutsets) para resolver CSP en tiempo polinomial.",
            ],
            theory_markdown="""
### 1. Representación Factorizada y Definición Formal
A diferencia de la búsqueda clásica (estados atómicos como cajas negras), un **Problema de Satisfacción de Restricciones (CSP)** usa una **representación factorizada** formada por una tripleta $\\langle X, D, C \\rangle$:
- $X = \\{X_1, \\dots, X_n\\}$: conjunto finito de **variables**.
- $D = \\{D_1, \\dots, D_n\\}$: **dominios** de valores posibles para cada variable.
- $C = \\{C_1, \\dots, C_m\\}$: conjunto de **restricciones**, cada una formada por un alcance (*scope*) y una relación permitida.

Una **solución** es una asignación **completa** (todas las variables asignadas) y **consistente** (ninguna restricción violada).

### 2. Búsqueda con Retroceso (*Backtracking*) y Heurísticas Generales
Dado que las asignaciones en un CSP son **conmutativas** (el orden en que se asignan las variables no cambia la asignación final), basta considerar en cada nivel una sola variable no asignada. El desempeño mejora drásticamente con heurísticas independientes del dominio:
1. **MRV (*Minimum Remaining Values* / «fallar primero»):** elegir la variable con el menor número de valores legales restantes.
2. **Heurística de Grado (*Degree Heuristic*):** desempatar MRV eligiendo la variable involucrada en el mayor número de restricciones con variables aún no asignadas.
3. **LCV (*Least Constraining Value* / «triunfar primero»):** una vez elegida la variable, probar primero el valor que elimina menos opciones en los dominios de las variables vecinas.

### 3. Inferencia y Propagación de Restricciones
En lugar de esperar a detectar conflictos tarde, el agente propaga restricciones tras cada asignación:
- **Forward Checking (Comprobación hacia adelante):** al asignar $X_i = v$, elimina de los dominios de sus vecinos no asignados todo valor inconsistente con $v$. Si algún dominio queda vacío, retrocede de inmediato.
- **Consistencia de Arco (AC-3):** un arco dirigido $X_i \\to X_j$ es arco-consistente si para **todo** valor $x \\in D_i$ existe al menos un valor $y \\in D_j$ que satisface la restricción entre $X_i$ y $X_j$. El algoritmo **AC-3** (complejidad $O(c d^3)$, donde $c$ es el número de arcos y $d$ el tamaño máximo de dominio) propaga reducciones de dominio hasta alcanzar un punto fijo o detectar un dominio vacío (insatisfacibilidad).

### 4. Estructura del Grafo de Restricciones y Búsqueda Local
- Si el grafo de restricciones es un **árbol** (sin ciclos), el CSP se resuelve en tiempo lineal respecto al número de variables: $O(n d^2)$ mediante consistencia de arco direccional.
- Para CSP muy grandes (ej. 1,000,000 de reinas), la búsqueda local con heurística **Min-Conflicts** (reasignar una variable en conflicto al valor que minimiza conflictos) resuelve instancias en tiempo casi constante.
""",
            key_formulas=[
                {
                    "name": "Definición de CSP",
                    "latex": r"\text{CSP} = \langle X, D, C \rangle, \quad X = \{X_1,\dots,X_n\}",
                    "description": "Representación declarativa que habilita poda general independiente del dominio.",
                },
                {
                    "name": "Consistencia de Arco (Xi → Xj)",
                    "latex": r"\forall x \in D_i,\; \exists y \in D_j \text{ tal que } (x, y) \in R_{ij}",
                    "description": "Si algún x no tiene soporte en Dj, se elimina de Di y se reencolan los arcos entrantes (Xk, Xi).",
                },
            ],
            pseudocode="""FUNCIÓN AC-3(csp):
    cola ← todos los arcos dirigidos (Xi, Xj) de csp
    MIENTRAS NO cola.VACÍA():
        (Xi, Xj) ← cola.EXTRAER()
        SI Revisar(csp, Xi, Xj) ENTONCES:
            SI tamaño(Di) == 0 ENTONCES RETORNAR FALSO
            PARA CADA Xk EN Vecinos(Xi) - {Xj}:
                cola.INSERTAR((Xk, Xi))
    RETORNAR VERDADERO""",
            case_study={
                "title": "Coloración de Mapas, Asignación de Frecuencias 5G y Sudoku",
                "body": (
                    "La asignación de canales de radiofrecuencia en redes celulares evita interferencia entre antenas "
                    "adyacentes modelándose exactamente como un problema de coloración de grafos (CSP). Combinando "
                    "Backtracking + MRV + AC-3 (MAC – *Maintaining Arc Consistency*), instancias con cientos de nodos "
                    "que requerirían millones de pasos con fuerza bruta se resuelven en milisegundos."
                ),
            },
            solved_exercises=[
                SolvedExercise(
                    id="2.f-sol-1",
                    title="Ejecución paso a paso de AC-3 sobre un CSP aritmético",
                    category="Práctico / Algorítmico",
                    statement=(
                        "Sean X, Y, Z con dominios D_X={1,2,3}, D_Y={1,2,3}, D_Z={2,3} y restricciones: "
                        "X < Y y Y < Z. Aplique AC-3 para reducir los dominios al máximo."
                    ),
                    steps=[
                        "1. Revisar arco (X, Y) con X < Y: para x=3 no existe y ∈ {1,2,3} con 3 < y -> eliminar 3 de D_X. Queda D_X={1,2}.",
                        "2. Revisar arco (Y, X) con X < Y: para y=1 no existe x ∈ {1,2} con x < 1 -> eliminar 1 de D_Y. Queda D_Y={2,3}.",
                        "3. Revisar arco (Y, Z) con Y < Z: para y=3 no existe z ∈ {2,3} con 3 < z -> eliminar 3 de D_Y. Queda D_Y={2}.",
                        "4. Como D_Y cambió, reencolar (X, Y): para x=2 no existe y ∈ {2} con 2 < y -> eliminar 2 de D_X. Queda D_X={1}.",
                        "5. Revisar arco (Z, Y) con Y < Z: para z=2 no existe y ∈ {2} con y < 2 -> eliminar 2 de D_Z. Queda D_Z={3}.",
                    ],
                    final_answer="AC-3 resuelve el CSP sin siquiera hacer backtracking: D_X={1}, D_Y={2}, D_Z={3}.",
                    code="""# Verificación rápida del CSP X < Y < Z
sols = [(x, y, z) for x in [1,2,3] for y in [1,2,3] for z in [2,3] if x < y < z]
print("Soluciones consistentes:", sols)""",
                ),
                SolvedExercise(
                    id="2.f-sol-2",
                    title="Por qué MRV falla primero y LCV triunfa primero",
                    category="Teórico / Analítico",
                    statement="Explique la lógica aparente contradictoria entre elegir la variable más restringida (MRV) y el valor menos restrictivo (LCV).",
                    steps=[
                        "1. Todas las variables deben ser asignadas eventualmente para obtener una solución completa. Si una variable está destinada a fallar, elegirla primero (MRV) poda el árbol en la raíz ahorrando trabajo exponencial.",
                        "2. En cambio, para cada variable solo necesitamos hallar *un* valor que conduzca a una solución (no probar todos los valores).",
                        "3. Por ello, LCV intenta primero el valor que deja máxima flexibilidad a los vecinos, maximizando la probabilidad de encontrar una solución sin retroceder.",
                    ],
                    final_answer="MRV minimiza el tamaño del árbol cuando no hay solución (fail-first); LCV maximiza la probabilidad de acierto rápido en la primera rama cuando sí hay solución (succeed-first).",
                ),
            ],
            proposed_exercises=[
                ProposedExercise(
                    id="2.f-prop-1",
                    title="Detección de insatisfacibilidad con AC-3 vs. Forward Checking",
                    difficulty="Intermedio",
                    statement=(
                        "Considere un grafo triángulo (3 variables A, B, C todas distintas entre sí: A≠B, B≠C, A≠C) "
                        "con dominios iniciales D_A=D_B=D_C={Rojo, Azul}. ¿Detecta AC-3 que el problema no tiene solución "
                        "antes de iniciar backtracking? Justifique."
                    ),
                    hints=[
                        "Compruebe si para cada valor de D_A existe algún valor distinto en D_B, y análogamente para todos los arcos.",
                    ],
                    solution=(
                        "**No.** AC-3 verifica únicamente consistencia entre pares (2-consistencia). Para A=Rojo existe "
                        "B=Azul; para A=Azul existe B=Rojo; lo mismo ocurre en los 6 arcos dirigidos. Por tanto, AC-3 "
                        "termina sin eliminar ningún valor, aunque el triángulo con 2 colores es insatisfacible (requeriría "
                        "3-consistencia / path-consistency o un paso de backtracking + AC-3)."
                    ),
                ),
                ProposedExercise(
                    id="2.f-prop-2",
                    title="Resolución en tiempo polinomial de CSP en forma de árbol",
                    difficulty="Avanzado",
                    statement=(
                        "Dado un CSP cuyo grafo de restricciones es un árbol de n variables con dominio máximo d, "
                        "describa el algoritmo de dos pasadas que lo resuelve sin backtracking en O(n·d²)."
                    ),
                    hints=[
                        "Ordene topológicamente el árbol eligiendo una raíz arbitraria.",
                        "Haga consistencia de arco desde las hojas hacia la raíz y luego asigne desde la raíz hacia las hojas.",
                    ],
                    solution=(
                        "1. Elegir una raíz y obtener un orden topológico $(X_1, \\dots, X_n)$ donde cada nodo tiene exactamente un padre. "
                        "2. **Pasada hacia atrás** (para $j = n$ hasta $2$): ejecutar `Revisar(Padre(X_j), X_j)`. Si algún dominio queda vacío, no hay solución. "
                        "3. **Pasada hacia adelante** (para $j = 1$ hasta $n$): asignar a $X_j$ cualquier valor de su dominio consistente con su padre (la pasada previa garantiza que siempre existe al menos uno). Complejidad total: $O(n d^2)$."
                    ),
                ),
            ],
            questions=[
                Question(
                    id="2.f-q1",
                    subtopic_id="2.f",
                    question_type="Selección múltiple",
                    prompt="¿Qué selecciona la heurística MRV (Minimum Remaining Values) durante el backtracking en un CSP?",
                    options=[
                        "El valor que menos restringe a las variables vecinas.",
                        "La variable no asignada que posee la menor cantidad de valores legales restantes en su dominio.",
                        "La variable con el dominio más grande para maximizar exploración.",
                        "La restricción con mayor número de tuplas.",
                    ],
                    correct_index=1,
                    explanation="MRV aplica el principio 'fail-first': ataca primero la variable más crítica para detectar callejones sin salida lo antes posible.",
                ),
                Question(
                    id="2.f-q2",
                    subtopic_id="2.f",
                    question_type="Selección múltiple",
                    prompt="Cuando AC-3 elimina un valor del dominio de Xi al revisar el arco (Xi, Xj), ¿qué arcos deben reinsertarse en la cola?",
                    options=[
                        "Todos los arcos salientes (Xi, Xk).",
                        "Todos los arcos entrantes (Xk, Xi) para todo vecino Xk de Xi distinto de Xj.",
                        "Únicamente el arco (Xi, Xj).",
                        "Ninguno, porque la reducción solo afecta a Xj.",
                    ],
                    correct_index=1,
                    explanation="Al reducirse Di, algún vecino Xk que antes tenía soporte en Di podría haber perdido su único valor compatible, por lo que debe revisarse (Xk, Xi).",
                ),
                Question(
                    id="2.f-q3",
                    subtopic_id="2.f",
                    question_type="Cálculo / Traza",
                    prompt="En un CSP con grafo de restricciones en forma de árbol (sin ciclos), n variables y tamaño máximo de dominio d, ¿cuál es la complejidad temporal para resolverlo?",
                    options=["O(d^n)", "O(n · d^2)", "O(n! · d)", "O(2^n)"],
                    correct_index=1,
                    explanation="Mediante ordenamiento topológico y consistencia de arco direccional, cualquier CSP con estructura de árbol se resuelve sin retroceso en O(n d^2).",
                ),
                Question(
                    id="2.f-q4",
                    subtopic_id="2.f",
                    question_type="Caso aplicado",
                    prompt="Si un CSP es 2-consistente (arco-consistente tras ejecutar AC-3) y ningún dominio quedó vacío, ¿está garantizado que existe una solución global?",
                    options=[
                        "Sí, siempre que todos los dominios tengan tamaño ≥ 1.",
                        "No necesariamente; ciclos de 3 o más variables (como colorear un triángulo con 2 colores) pueden ser arco-consistentes e insatisfacibles.",
                        "Sí, si además se aplica LCV.",
                        "Solo si existen restricciones unarias.",
                    ],
                    correct_index=1,
                    explanation="La consistencia de arco es condición necesaria (si un dominio queda vacío no hay solución), pero no suficiente en grafos con ciclos.",
                ),
                Question(
                    id="2.f-q5",
                    subtopic_id="2.f",
                    question_type="Verdadero / Falso",
                    prompt="Verdadero o Falso: La heurística Min-Conflicts es una estrategia de búsqueda local capaz de resolver instancias de N-Reinas con N=1,000,000 en tiempo casi independiente de N.",
                    options=["Verdadero", "Falso"],
                    correct_index=0,
                    explanation="Verdadero. Min-Conflicts parte de una asignación completa y repara iterativamente variables en conflicto, logrando una eficiencia extraordinaria en N-Reinas grandes.",
                ),
            ],
        ),
    ],
)
