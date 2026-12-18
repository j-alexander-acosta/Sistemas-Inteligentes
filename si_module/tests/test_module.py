"""Suite de pruebas unitarias para el módulo de Sistemas Inteligentes."""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from si_module.content import (
    UNITS,
    get_all_questions,
    get_all_subtopics,
    get_module_stats,
    get_subtopic_by_id,
    search_subtopics,
)
from si_module.simulators import (
    bayes_sensitivity_curve,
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


EXPECTED_SUBTOPIC_IDS = [
    "1.a", "1.b",
    "2.a", "2.b", "2.c", "2.d", "2.e", "2.f",
    "3.a", "3.b", "3.c", "3.d", "3.e", "3.f",
    "4.a", "4.b", "4.c", "4.d", "4.e",
    "5.a",
]


class TestContentIntegrity(unittest.TestCase):
    """Verifica que las 5 unidades y 20 subtemas de la página 2 estén completos y bien formados."""

    def test_exact_page2_structure(self) -> None:
        self.assertEqual(len(UNITS), 5)
        actual_ids = [sub.id for _, sub in get_all_subtopics()]
        self.assertEqual(actual_ids, EXPECTED_SUBTOPIC_IDS)

    def test_every_subtopic_has_theory_exercises_and_quiz(self) -> None:
        seen_q_ids = set()
        for _, sub in get_all_subtopics():
            self.assertGreater(len(sub.theory_markdown.strip()), 300, f"Teoría insuficiente en {sub.id}")
            self.assertGreaterEqual(len(sub.learning_objectives), 3, f"Objetivos insuficientes en {sub.id}")
            self.assertGreaterEqual(len(sub.solved_exercises), 2, f"Faltan ejercicios resueltos en {sub.id}")
            self.assertGreaterEqual(len(sub.proposed_exercises), 2, f"Faltan ejercicios propuestos en {sub.id}")
            self.assertGreaterEqual(len(sub.questions), 5, f"Faltan preguntas de test en {sub.id}")

            for pex in sub.proposed_exercises:
                self.assertGreaterEqual(len(pex.hints), 1, f"Sin pistas en {pex.id}")
                self.assertTrue(pex.solution.strip(), f"Sin solución en {pex.id}")

            for q in sub.questions:
                self.assertNotIn(q.id, seen_q_ids, f"ID de pregunta duplicado: {q.id}")
                seen_q_ids.add(q.id)
                self.assertEqual(q.subtopic_id, sub.id)
                self.assertGreaterEqual(len(q.options), 2)
                self.assertTrue(0 <= q.correct_index < len(q.options), f"Índice fuera de rango en {q.id}")
                self.assertTrue(q.explanation.strip(), f"Sin explicación en {q.id}")

    def test_stats_and_search(self) -> None:
        stats = get_module_stats()
        self.assertEqual(stats["units"], 5)
        self.assertEqual(stats["subtopics"], 20)
        self.assertEqual(stats["solved_exercises"], 40)
        self.assertEqual(stats["proposed_exercises"], 40)
        self.assertEqual(stats["questions"], 100)
        self.assertEqual(len(get_all_questions()), 100)

        hits = search_subtopics("Mamdani")
        self.assertTrue(any(s.id == "4.e" for _, s, _ in hits))
        self.assertIsNotNone(get_subtopic_by_id("4.d"))

    def test_every_subtopic_and_lab_has_verified_youtube_video(self) -> None:
        from si_module.videos import REGRESSION_LAB_VIDEOS

        yt_pattern = re.compile(r"^https://www\.youtube\.com/watch\?v=[A-Za-z0-9_-]{11}$")
        seen_urls = set()
        for _, sub in get_all_subtopics():
            self.assertIsNotNone(sub.video, f"Falta video de YouTube en {sub.id}")
            assert sub.video is not None
            self.assertRegex(sub.video.url, yt_pattern, f"URL inválida en {sub.id}: {sub.video.url}")
            self.assertTrue(sub.video.title.strip(), f"Título vacío en {sub.id}")
            self.assertTrue(sub.video.channel.strip(), f"Canal vacío en {sub.id}")
            self.assertNotIn(sub.video.url, seen_urls, f"Video duplicado en {sub.id}")
            seen_urls.add(sub.video.url)

        self.assertGreaterEqual(len(REGRESSION_LAB_VIDEOS), 3)
        for v in REGRESSION_LAB_VIDEOS:
            self.assertRegex(v.url, yt_pattern)
            self.assertEqual(v.channel, "Andres Farall")
            self.assertTrue(v.from_recommended_channel)


class TestSimulators(unittest.TestCase):
    """Valida exactitud matemática y algorítmica de los 4 simuladores."""

    def test_romania_graph_search_optimality(self) -> None:
        res_astar = run_graph_search("A*", "Arad", "Bucharest")
        res_ucs = run_graph_search("UCS", "Arad", "Bucharest")
        res_bfs = run_graph_search("BFS", "Arad", "Bucharest")
        res_greedy = run_graph_search("Greedy", "Arad", "Bucharest")
        res_dfs = run_graph_search("DFS", "Arad", "Bucharest")

        self.assertEqual(res_astar["cost"], 418)
        self.assertEqual(res_ucs["cost"], 418)
        self.assertEqual(res_astar["path"], ["Arad", "Sibiu", "Rimnicu Vilcea", "Pitesti", "Bucharest"])
        self.assertLessEqual(res_astar["nodes_expanded"], res_ucs["nodes_expanded"])
        self.assertEqual(res_bfs["cost"], 450)
        self.assertEqual(res_greedy["cost"], 450)
        self.assertGreater(res_dfs["cost"], 0)

    def test_metaheuristics(self) -> None:
        hc = run_hill_climbing(x0=-2.8)
        ts = run_tabu_search(x0=-2.8, tabu_tenure=8)
        ga = run_genetic_algorithm(pop_size=24, generations=35, seed=42)

        self.assertGreaterEqual(ts["best_fx"], hc["best_fx"])
        self.assertGreater(ga["best_fx"], 2.5)

    def test_bayes_integration_with_existing_module(self) -> None:
        res = run_bayes_simulation(prevalencia=0.02, sensibilidad=0.95, especificidad=0.90, poblacion_total=100_000)
        self.assertAlmostEqual(res["vpp"], 0.019 / 0.117, places=6)
        self.assertAlmostEqual(res["evidencia_positiva"], 0.117, places=6)
        prevals, vpps = bayes_sensitivity_curve(0.95, 0.90, points=20)
        self.assertEqual(len(prevals), 20)
        self.assertTrue(all(vpps[i] <= vpps[i + 1] + 1e-9 for i in range(len(vpps) - 1)))

    def test_fuzzy_mamdani_monotonicity(self) -> None:
        cool_dry = run_mamdani_thermal_controller(temperature_c=10.0, humidity_pct=20.0)
        hot_humid = run_mamdani_thermal_controller(temperature_c=38.0, humidity_pct=85.0)
        self.assertLess(cool_dry["crisp_power_pct"], 35.0)
        self.assertGreater(hot_humid["crisp_power_pct"], 70.0)


class TestProgressStorage(unittest.TestCase):
    """Valida lectura, escritura, notas y reinicio en almacenamiento JSON."""

    def test_storage_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "progreso_test.json"
            init = load_progress(p)
            self.assertEqual(init["completed_subtopics"], [])

            set_subtopic_completed("2.c", True, p)
            set_exercise_completed("2.c-prop-1", True, p)
            record_quiz_attempt("2.c", correct=4, total=5, path=p)

            loaded = load_progress(p)
            self.assertIn("2.c", loaded["completed_subtopics"])
            self.assertIn("2.c-prop-1", loaded["completed_exercises"])
            self.assertEqual(loaded["quiz_results"]["2.c"]["best_pct"], 80.0)
            self.assertEqual(loaded["quiz_results"]["2.c"]["best_grade"], 5.5)

            reset_progress(p)
            after_reset = load_progress(p)
            self.assertEqual(after_reset["completed_subtopics"], [])
            self.assertEqual(after_reset["quiz_results"], {})


if __name__ == "__main__":
    unittest.main()
