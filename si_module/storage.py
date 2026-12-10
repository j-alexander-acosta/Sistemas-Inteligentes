"""Persistencia local del progreso académico del estudiante en formato JSON."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_PROGRESS_PATH = Path(__file__).resolve().parent.parent / "progreso_usuario.json"


def _empty_progress() -> Dict[str, Any]:
    return {
        "completed_subtopics": [],
        "completed_exercises": [],
        "quiz_results": {},
        "updated_at": None,
    }


def load_progress(path: Path = DEFAULT_PROGRESS_PATH) -> Dict[str, Any]:
    """Carga el archivo de progreso del estudiante o inicializa uno vacío."""
    if not path.exists():
        return _empty_progress()
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        base = _empty_progress()
        base["completed_subtopics"] = list(data.get("completed_subtopics", []))
        base["completed_exercises"] = list(data.get("completed_exercises", []))
        base["quiz_results"] = dict(data.get("quiz_results", {}))
        base["updated_at"] = data.get("updated_at")
        return base
    except (OSError, json.JSONDecodeError, TypeError):
        return _empty_progress()


def save_progress(progress: Dict[str, Any], path: Path = DEFAULT_PROGRESS_PATH) -> None:
    """Guarda el progreso del estudiante en disco."""
    progress["updated_at"] = datetime.now().isoformat(timespec="seconds")
    with path.open("w", encoding="utf-8") as fh:
        json.dump(progress, fh, ensure_ascii=False, indent=2)


def set_subtopic_completed(
    subtopic_id: str,
    completed: bool,
    path: Path = DEFAULT_PROGRESS_PATH,
) -> Dict[str, Any]:
    """Marca o desmarca un subtema como estudiado."""
    progress = load_progress(path)
    items: List[str] = progress["completed_subtopics"]
    if completed and subtopic_id not in items:
        items.append(subtopic_id)
    elif not completed and subtopic_id in items:
        items.remove(subtopic_id)
    save_progress(progress, path)
    return progress


def set_exercise_completed(
    exercise_id: str,
    completed: bool,
    path: Path = DEFAULT_PROGRESS_PATH,
) -> Dict[str, Any]:
    """Marca o desmarca un ejercicio propuesto como resuelto."""
    progress = load_progress(path)
    items: List[str] = progress["completed_exercises"]
    if completed and exercise_id not in items:
        items.append(exercise_id)
    elif not completed and exercise_id in items:
        items.remove(exercise_id)
    save_progress(progress, path)
    return progress


def record_quiz_attempt(
    scope_id: str,
    correct: int,
    total: int,
    path: Path = DEFAULT_PROGRESS_PATH,
) -> Dict[str, Any]:
    """Registra el intento de un test (por subtema o unidad) conservando el mejor puntaje."""
    progress = load_progress(path)
    pct = round((correct / total) * 100.0, 1) if total > 0 else 0.0
    # Escala chilena de posgrado (1.0 a 7.0 con exigencia 60% -> nota 4.0)
    if pct >= 60.0:
        grade = round(4.0 + 3.0 * ((pct - 60.0) / 40.0), 2)
    else:
        grade = round(1.0 + 3.0 * (pct / 60.0), 2)

    prev = progress["quiz_results"].get(scope_id, {})
    best_pct = max(float(prev.get("best_pct", 0.0)), pct)
    best_grade = max(float(prev.get("best_grade", 1.0)), grade)
    attempts = int(prev.get("attempts", 0)) + 1

    progress["quiz_results"][scope_id] = {
        "last_correct": correct,
        "last_total": total,
        "last_pct": pct,
        "last_grade": grade,
        "best_pct": best_pct,
        "best_grade": best_grade,
        "attempts": attempts,
        "last_attempt_at": datetime.now().isoformat(timespec="seconds"),
    }
    save_progress(progress, path)
    return progress


def reset_progress(path: Path = DEFAULT_PROGRESS_PATH) -> Dict[str, Any]:
    """Reinicia por completo el progreso guardado."""
    progress = _empty_progress()
    save_progress(progress, path)
    return progress
