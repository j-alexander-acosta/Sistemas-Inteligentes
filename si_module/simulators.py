"""Motores computacionales para simuladores interactivos del curso Sistemas Inteligentes.

Incluye:
1. Búsqueda en grafos (BFS, DFS, UCS, Greedy Best-First, A*) sobre el mapa de Rumania (Russell & Norvig).
2. Metaheurísticas 1D (Hill Climbing, Tabu Search y Algoritmo Genético) sobre una función multimodal.
3. Inferencia Bayesiana Clínica integrada con `bayes_reasoning.calcular_vpp_bayes`.
4. Controlador de Lógica Difusa Mamdani con defuzzificación por centroide.
"""

from __future__ import annotations

import heapq
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from bayes_reasoning import calcular_vpp_bayes

# ---------------------------------------------------------------------------
# 1. SIMULADOR DE BÚSQUEDA EN GRAFOS (Mapa de Rumania - Russell & Norvig)
# ---------------------------------------------------------------------------

ROMANIA_GRAPH: Dict[str, Dict[str, int]] = {
    "Arad": {"Zerind": 75, "Sibiu": 140, "Timisoara": 118},
    "Zerind": {"Arad": 75, "Oradea": 71},
    "Oradea": {"Zerind": 71, "Sibiu": 151},
    "Timisoara": {"Arad": 118, "Lugoj": 111},
    "Lugoj": {"Timisoara": 111, "Mehadia": 70},
    "Mehadia": {"Lugoj": 70, "Drobeta": 75},
    "Drobeta": {"Mehadia": 75, "Craiova": 120},
    "Craiova": {"Drobeta": 120, "Rimnicu Vilcea": 146, "Pitesti": 138},
    "Sibiu": {"Arad": 140, "Oradea": 151, "Fagaras": 99, "Rimnicu Vilcea": 80},
    "Rimnicu Vilcea": {"Sibiu": 80, "Craiova": 146, "Pitesti": 97},
    "Fagaras": {"Sibiu": 99, "Bucharest": 211},
    "Pitesti": {"Rimnicu Vilcea": 97, "Craiova": 138, "Bucharest": 101},
    "Bucharest": {"Fagaras": 211, "Pitesti": 101, "Giurgiu": 90, "Urziceni": 85},
    "Giurgiu": {"Bucharest": 90},
    "Urziceni": {"Bucharest": 85, "Hirsova": 98, "Vaslui": 142},
    "Hirsova": {"Urziceni": 98, "Eforie": 86},
    "Eforie": {"Hirsova": 86},
    "Vaslui": {"Urziceni": 142, "Iasi": 92},
    "Iasi": {"Vaslui": 92, "Neamt": 87},
    "Neamt": {"Iasi": 87},
}

# Distancia en línea recta hacia Bucarest h_SLD(n) (admisible y consistente)
ROMANIA_H_BUCHAREST: Dict[str, int] = {
    "Arad": 366,
    "Bucharest": 0,
    "Craiova": 160,
    "Drobeta": 242,
    "Eforie": 161,
    "Fagaras": 176,
    "Giurgiu": 77,
    "Hirsova": 151,
    "Iasi": 226,
    "Lugoj": 244,
    "Mehadia": 241,
    "Neamt": 234,
    "Oradea": 380,
    "Pitesti": 100,
    "Rimnicu Vilcea": 193,
    "Sibiu": 253,
    "Timisoara": 329,
    "Urziceni": 80,
    "Vaslui": 199,
    "Zerind": 374,
}


def run_graph_search(
    algorithm: str,
    start: str = "Arad",
    goal: str = "Bucharest",
) -> Dict[str, Any]:
    """Ejecuta BFS, DFS, UCS, Greedy o A* sobre el mapa de Rumania."""
    if start not in ROMANIA_GRAPH or goal not in ROMANIA_GRAPH:
        raise ValueError("Ciudad de origen o destino no válida en el mapa de Rumania.")

    expanded_order: List[str] = []
    max_frontier = 1

    if algorithm == "BFS":
        frontier: deque = deque([(start, [start], 0)])
        visited = {start}
        while frontier:
            max_frontier = max(max_frontier, len(frontier))
            node, path, cost = frontier.popleft()
            expanded_order.append(node)
            if node == goal:
                return _format_search_result(algorithm, path, cost, expanded_order, max_frontier)
            for neighbor in sorted(ROMANIA_GRAPH[node]):
                if neighbor not in visited:
                    visited.add(neighbor)
                    frontier.append((neighbor, path + [neighbor], cost + ROMANIA_GRAPH[node][neighbor]))

    elif algorithm == "DFS":
        stack: List[Tuple[str, List[str], int]] = [(start, [start], 0)]
        visited = set()
        while stack:
            max_frontier = max(max_frontier, len(stack))
            node, path, cost = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            expanded_order.append(node)
            if node == goal:
                return _format_search_result(algorithm, path, cost, expanded_order, max_frontier)
            for neighbor in sorted(ROMANIA_GRAPH[node], reverse=True):
                if neighbor not in visited:
                    stack.append((neighbor, path + [neighbor], cost + ROMANIA_GRAPH[node][neighbor]))

    elif algorithm in {"UCS", "Greedy", "A*"}:
        # Heurística solo válida hacia Bucharest; si el destino es distinto, usa h=0 (equivale a UCS)
        def heuristic(city: str) -> int:
            return ROMANIA_H_BUCHAREST[city] if goal == "Bucharest" else 0

        counter = 0
        start_h = heuristic(start)
        start_priority = 0 if algorithm == "UCS" else (start_h if algorithm == "Greedy" else start_h)
        pq: List[Tuple[int, int, str, List[str], int]] = [(start_priority, counter, start, [start], 0)]
        best_g: Dict[str, int] = {start: 0}
        closed = set()

        while pq:
            max_frontier = max(max_frontier, len(pq))
            _, _, node, path, g_cost = heapq.heappop(pq)
            if algorithm in {"UCS", "A*"} and node in closed:
                continue
            if algorithm == "Greedy" and node in closed:
                continue
            closed.add(node)
            expanded_order.append(node)

            if node == goal:
                return _format_search_result(algorithm, path, g_cost, expanded_order, max_frontier)

            for neighbor, step_cost in sorted(ROMANIA_GRAPH[node].items()):
                new_g = g_cost + step_cost
                if algorithm == "Greedy":
                    if neighbor not in closed:
                        counter += 1
                        heapq.heappush(pq, (heuristic(neighbor), counter, neighbor, path + [neighbor], new_g))
                else:
                    if neighbor not in best_g or new_g < best_g[neighbor]:
                        best_g[neighbor] = new_g
                        priority = new_g if algorithm == "UCS" else new_g + heuristic(neighbor)
                        counter += 1
                        heapq.heappush(pq, (priority, counter, neighbor, path + [neighbor], new_g))
    else:
        raise ValueError(f"Algoritmo no soportado: {algorithm}")

    return _format_search_result(algorithm, [], -1, expanded_order, max_frontier)


def _format_search_result(
    algorithm: str,
    path: List[str],
    cost: int,
    expanded_order: List[str],
    max_frontier: int,
) -> Dict[str, Any]:
    return {
        "algorithm": algorithm,
        "path": path,
        "cost": cost,
        "steps": max(0, len(path) - 1),
        "nodes_expanded": len(expanded_order),
        "expanded_order": expanded_order,
        "max_frontier": max_frontier,
    }


# ---------------------------------------------------------------------------
# 2. SIMULADOR DE BÚSQUEDA LOCAL Y METAHEURÍSTICAS 1D (HC, TS, GA)
# ---------------------------------------------------------------------------

def multimodal_objective(x: np.ndarray | float) -> np.ndarray | float:
    """Función multimodal en [-4, 4] con múltiples óptimos locales y un óptimo global claro."""
    return np.sin(3.0 * x) + 0.55 * np.cos(7.0 * x) - 0.08 * (x - 1.15) ** 2 + 1.5


def run_hill_climbing(
    x0: float = -2.8,
    step_size: float = 0.12,
    max_iter: int = 80,
    bounds: Tuple[float, float] = (-4.0, 4.0),
) -> Dict[str, Any]:
    """Ascenso de colinas determinista (steepest-ascent en vecindad discreta 1D)."""
    x = float(np.clip(x0, bounds[0], bounds[1]))
    fx = float(multimodal_objective(x))
    history_x = [x]
    history_fx = [fx]

    for _ in range(max_iter):
        candidates = [
            float(np.clip(x - step_size, bounds[0], bounds[1])),
            float(np.clip(x + step_size, bounds[0], bounds[1])),
        ]
        best_cand = max(candidates, key=lambda c: float(multimodal_objective(c)))
        best_val = float(multimodal_objective(best_cand))
        if best_val > fx + 1e-9:
            x, fx = best_cand, best_val
            history_x.append(x)
            history_fx.append(fx)
        else:
            break

    return {
        "method": "Hill Climbing",
        "best_x": x,
        "best_fx": fx,
        "history_x": history_x,
        "history_fx": history_fx,
        "iterations": len(history_x) - 1,
    }


def run_tabu_search(
    x0: float = -2.8,
    step_size: float = 0.25,
    tabu_tenure: int = 8,
    max_iter: int = 80,
    bounds: Tuple[float, float] = (-4.0, 4.0),
) -> Dict[str, Any]:
    """Búsqueda Tabú 1D sobre grilla discretizada con criterio de aspiración."""
    x = float(np.clip(x0, bounds[0], bounds[1]))
    fx = float(multimodal_objective(x))
    best_x, best_fx = x, fx

    tabu_list: deque = deque(maxlen=tabu_tenure)
    tabu_list.append(round(x, 2))
    history_x = [x]
    history_fx = [fx]

    offsets = [-2 * step_size, -step_size, step_size, 2 * step_size]
    for _ in range(max_iter):
        neighbors = [float(np.clip(x + d, bounds[0], bounds[1])) for d in offsets]
        scored = [(c, float(multimodal_objective(c))) for c in neighbors]
        scored.sort(key=lambda item: item[1], reverse=True)

        chosen = None
        for cand, val in scored:
            key = round(cand, 2)
            # Criterio de aspiración: permite movimiento tabú si supera el mejor global
            if key not in tabu_list or val > best_fx + 1e-9:
                chosen = (cand, val)
                break
        if chosen is None:
            chosen = scored[0]

        x, fx = chosen
        tabu_list.append(round(x, 2))
        if fx > best_fx:
            best_x, best_fx = x, fx
        history_x.append(x)
        history_fx.append(fx)

    return {
        "method": "Tabu Search",
        "best_x": best_x,
        "best_fx": best_fx,
        "history_x": history_x,
        "history_fx": history_fx,
        "iterations": max_iter,
    }


def run_genetic_algorithm(
    pop_size: int = 24,
    generations: int = 35,
    mutation_rate: float = 0.2,
    seed: int = 42,
    bounds: Tuple[float, float] = (-4.0, 4.0),
) -> Dict[str, Any]:
    """Algoritmo Genético real-codificado con selección por torneo, cruce aritmético y elitismo."""
    rng = np.random.default_rng(seed)
    population = rng.uniform(bounds[0], bounds[1], size=pop_size)

    best_x_hist: List[float] = []
    best_fx_hist: List[float] = []
    mean_fx_hist: List[float] = []

    for _ in range(generations):
        fitness = multimodal_objective(population)
        elite_idx = int(np.argmax(fitness))
        elite_x = float(population[elite_idx])
        elite_fx = float(fitness[elite_idx])

        best_x_hist.append(elite_x)
        best_fx_hist.append(elite_fx)
        mean_fx_hist.append(float(np.mean(fitness)))

        next_pop = [elite_x]  # Elitismo de tamaño 1
        while len(next_pop) < pop_size:
            # Torneo binario
            i1, i2 = rng.integers(0, pop_size, size=2)
            p1 = population[i1] if fitness[i1] >= fitness[i2] else population[i2]
            j1, j2 = rng.integers(0, pop_size, size=2)
            p2 = population[j1] if fitness[j1] >= fitness[j2] else population[j2]

            alpha = float(rng.uniform(0.0, 1.0))
            child = alpha * p1 + (1.0 - alpha) * p2
            if rng.random() < mutation_rate:
                child += float(rng.normal(0.0, 0.35))
            child = float(np.clip(child, bounds[0], bounds[1]))
            next_pop.append(child)

        population = np.array(next_pop, dtype=float)

    final_fitness = multimodal_objective(population)
    best_idx = int(np.argmax(final_fitness))
    return {
        "method": "Genetic Algorithm",
        "best_x": float(population[best_idx]),
        "best_fx": float(final_fitness[best_idx]),
        "best_x_history": best_x_hist,
        "best_fx_history": best_fx_hist,
        "mean_fx_history": mean_fx_hist,
        "final_population": population.tolist(),
    }


# ---------------------------------------------------------------------------
# 3. SIMULADOR BAYESIANO (Integración directa con bayes_reasoning.py)
# ---------------------------------------------------------------------------

BAYES_PRESETS: Dict[str, Dict[str, Any]] = {
    "Infección 2% (Caso Contexto 2)": {
        "prevalencia": 0.02,
        "sensibilidad": 0.95,
        "especificidad": 0.90,
        "poblacion": 100_000,
        "descripcion": "Prevalencia 2%, Sensibilidad 95%, Tasa de Falsos Positivos 10% (Especificidad 90%).",
    },
    "Tamizaje Masivo - Enfermedad Rara (0.1%)": {
        "prevalencia": 0.001,
        "sensibilidad": 0.99,
        "especificidad": 0.95,
        "poblacion": 100_000,
        "descripcion": "Demuestra la falacia de la tasa base: alta sensibilidad y especificidad pero VPP ≈ 1.94%.",
    },
    "Unidad de Alto Riesgo (15%)": {
        "prevalencia": 0.15,
        "sensibilidad": 0.99,
        "especificidad": 0.95,
        "poblacion": 100_000,
        "descripcion": "Misma prueba diagnóstica aplicada sobre pacientes sintomáticos de alto riesgo (VPP ≈ 77.75%).",
    },
}


def run_bayes_simulation(
    prevalencia: float,
    sensibilidad: float,
    especificidad: float,
    poblacion_total: int = 100_000,
) -> Dict[str, Any]:
    """Wrapper limpio sobre `bayes_reasoning.calcular_vpp_bayes`."""
    return calcular_vpp_bayes(
        prevalencia=prevalencia,
        sensibilidad=sensibilidad,
        especificidad=especificidad,
        poblacion_total=poblacion_total,
    )


def bayes_sensitivity_curve(
    sensibilidad: float,
    especificidad: float,
    points: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula la curva VPP en función de la prevalencia P(C) en [0.001, 0.50]."""
    prevalences = np.linspace(0.001, 0.50, points)
    vpps = np.array([
        calcular_vpp_bayes(float(p), sensibilidad, especificidad)["vpp"]
        for p in prevalences
    ])
    return prevalences, vpps


# ---------------------------------------------------------------------------
# 4. SIMULADOR DE LÓGICA DIFUSA MAMDANI (Control Térmico Inteligente)
# ---------------------------------------------------------------------------

def trimf(x: np.ndarray | float, a: float, b: float, c: float) -> np.ndarray | float:
    """Función de pertenencia triangular."""
    x_arr = np.asarray(x, dtype=float)
    left = (x_arr - a) / (b - a) if b > a else np.ones_like(x_arr)
    right = (c - x_arr) / (c - b) if c > b else np.ones_like(x_arr)
    res = np.maximum(0.0, np.minimum(left, right))
    return float(res) if np.ndim(x) == 0 else res


def trapmf(x: np.ndarray | float, a: float, b: float, c: float, d: float) -> np.ndarray | float:
    """Función de pertenencia trapezoidal."""
    x_arr = np.asarray(x, dtype=float)
    left = (x_arr - a) / (b - a) if b > a else np.ones_like(x_arr)
    right = (d - x_arr) / (d - c) if d > c else np.ones_like(x_arr)
    res = np.maximum(0.0, np.minimum(np.minimum(left, 1.0), right))
    return float(res) if np.ndim(x) == 0 else res


def run_mamdani_thermal_controller(
    temperature_c: float,
    humidity_pct: float,
) -> Dict[str, Any]:
    """Sistema difuso Mamdani: (Temperatura [°C], Humedad [%]) -> Potencia Ventilador [%].

    Reglas:
      R1: SI Temp es Fría Y Humedad es Baja -> Potencia Baja
      R2: SI Temp es Fría Y Humedad es Alta -> Potencia Media
      R3: SI Temp es Templada -> Potencia Media
      R4: SI Temp es Calurosa O Humedad es Alta -> Potencia Alta
    """
    t = float(np.clip(temperature_c, 0.0, 45.0))
    h = float(np.clip(humidity_pct, 0.0, 100.0))

    # 1. Fuzzificación de entradas
    mu_t_cold = float(trapmf(t, 0.0, 0.0, 14.0, 22.0))
    mu_t_warm = float(trimf(t, 16.0, 24.0, 32.0))
    mu_t_hot = float(trapmf(t, 26.0, 34.0, 45.0, 45.0))

    mu_h_low = float(trapmf(h, 0.0, 0.0, 35.0, 60.0))
    mu_h_high = float(trapmf(h, 45.0, 70.0, 100.0, 100.0))

    # 2. Evaluación de reglas (T-norma MIN para AND, S-norma MAX para OR)
    r1 = min(mu_t_cold, mu_h_low)          # -> Baja
    r2 = min(mu_t_cold, mu_h_high)         # -> Media
    r3 = mu_t_warm                         # -> Media
    r4 = max(mu_t_hot, mu_h_high)          # -> Alta

    # 3. Agregación en universo de salida [0, 100]%
    u_power = np.linspace(0.0, 100.0, 501)
    mf_low = trapmf(u_power, 0.0, 0.0, 25.0, 45.0)
    mf_med = trimf(u_power, 30.0, 55.0, 80.0)
    mf_high = trapmf(u_power, 60.0, 80.0, 100.0, 100.0)

    act_low = np.minimum(r1, mf_low)
    act_med = np.minimum(max(r2, r3), mf_med)
    act_high = np.minimum(r4, mf_high)
    aggregated = np.maximum(act_low, np.maximum(act_med, act_high))

    # 4. Defuzzificación por Centroide (Centro de Gravedad)
    area = float(np.trapezoid(aggregated, u_power)) if hasattr(np, "trapezoid") else float(np.trapz(aggregated, u_power))
    if area <= 1e-12:
        centroid = 50.0
    else:
        num = float(np.trapezoid(u_power * aggregated, u_power)) if hasattr(np, "trapezoid") else float(np.trapz(u_power * aggregated, u_power))
        centroid = num / area

    return {
        "temperature_c": t,
        "humidity_pct": h,
        "fuzzification": {
            "Temp_Fría": round(mu_t_cold, 4),
            "Temp_Templada": round(mu_t_warm, 4),
            "Temp_Calurosa": round(mu_t_hot, 4),
            "Humedad_Baja": round(mu_h_low, 4),
            "Humedad_Alta": round(mu_h_high, 4),
        },
        "rules": {
            "R1 (Fría ∧ Baja → Potencia Baja)": round(r1, 4),
            "R2 (Fría ∧ Alta → Potencia Media)": round(r2, 4),
            "R3 (Templada → Potencia Media)": round(r3, 4),
            "R4 (Calurosa ∨ Alta → Potencia Alta)": round(r4, 4),
        },
        "u_power": u_power,
        "mf_low": mf_low,
        "mf_med": mf_med,
        "mf_high": mf_high,
        "aggregated": aggregated,
        "crisp_power_pct": round(centroid, 2),
    }
