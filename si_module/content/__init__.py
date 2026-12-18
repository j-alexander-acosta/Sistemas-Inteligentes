"""Registro unificado de unidades, subtemas y utilidades de búsqueda del temario."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Tuple

from ..models import Question, Subtopic, Unit
from ..videos import SUBTOPIC_VIDEOS
from .unit1_ia import UNIT_1
from .unit2_search import UNIT_2
from .unit3_knowledge import UNIT_3
from .unit4_reasoning import UNIT_4
from .unit5_expert import UNIT_5


def _attach_videos(unit: Unit) -> Unit:
    """Asocia a cada subtema su video educativo verificado en YouTube."""
    enriched = [
        replace(sub, video=SUBTOPIC_VIDEOS.get(sub.id, sub.video))
        for sub in unit.subtopics
    ]
    return replace(unit, subtopics=enriched)


UNITS: List[Unit] = [_attach_videos(u) for u in (UNIT_1, UNIT_2, UNIT_3, UNIT_4, UNIT_5)]


def get_all_subtopics() -> List[Tuple[Unit, Subtopic]]:
    """Retorna la lista ordenada de tuplas (Unidad, Subtema) de todo el módulo."""
    result: List[Tuple[Unit, Subtopic]] = []
    for unit in UNITS:
        for subtopic in unit.subtopics:
            result.append((unit, subtopic))
    return result


def get_unit_by_id(unit_id: str) -> Optional[Unit]:
    """Busca una unidad por su identificador (ej. 'U1')."""
    for unit in UNITS:
        if unit.id == unit_id:
            return unit
    return None


def get_subtopic_by_id(subtopic_id: str) -> Optional[Tuple[Unit, Subtopic]]:
    """Busca un subtema por su identificador (ej. '2.c')."""
    for unit in UNITS:
        for subtopic in unit.subtopics:
            if subtopic.id == subtopic_id:
                return unit, subtopic
    return None


def get_unit_questions(unit_id: str) -> List[Question]:
    """Retorna todas las preguntas de evaluación asociadas a una unidad."""
    unit = get_unit_by_id(unit_id)
    if unit is None:
        return []
    questions: List[Question] = []
    for sub in unit.subtopics:
        questions.extend(sub.questions)
    return questions


def get_all_questions() -> List[Question]:
    """Retorna el banco completo de preguntas de todo el módulo."""
    questions: List[Question] = []
    for unit in UNITS:
        for sub in unit.subtopics:
            questions.extend(sub.questions)
    return questions


def search_subtopics(query: str) -> List[Tuple[Unit, Subtopic, str]]:
    """Busca conceptos clave en títulos, resúmenes, teoría y casos de estudio."""
    q = query.strip().lower()
    if not q:
        return []
    matches: List[Tuple[Unit, Subtopic, str]] = []
    for unit, sub in get_all_subtopics():
        haystack = " ".join(
            [
                sub.code,
                sub.title,
                sub.summary,
                sub.theory_markdown,
                sub.case_study["title"] if sub.case_study else "",
                sub.case_study["body"] if sub.case_study else "",
            ]
        ).lower()
        if q in haystack:
            snippet = sub.summary
            matches.append((unit, sub, snippet))
    return matches


def get_module_stats() -> Dict[str, int]:
    """Retorna métricas agregadas del contenido del módulo."""
    total_subtopics = sum(len(u.subtopics) for u in UNITS)
    total_solved = sum(len(s.solved_exercises) for _, s in get_all_subtopics())
    total_proposed = sum(len(s.proposed_exercises) for _, s in get_all_subtopics())
    total_questions = sum(len(s.questions) for _, s in get_all_subtopics())
    return {
        "units": len(UNITS),
        "subtopics": total_subtopics,
        "solved_exercises": total_solved,
        "proposed_exercises": total_proposed,
        "questions": total_questions,
    }
