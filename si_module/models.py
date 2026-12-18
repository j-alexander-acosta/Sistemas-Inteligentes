"""Modelos de datos tipados para el módulo educativo de Sistemas Inteligentes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class SolvedExercise:
    """Ejercicio resuelto paso a paso (analítico o algorítmico)."""

    id: str
    title: str
    category: str  # "Teórico / Analítico" o "Práctico / Algorítmico"
    statement: str
    steps: List[str]
    final_answer: str
    code: Optional[str] = None


@dataclass(frozen=True)
class ProposedExercise:
    """Ejercicio propuesto para el estudiante con pistas progresivas y solución."""

    id: str
    title: str
    difficulty: str  # "Básico", "Intermedio", "Avanzado"
    statement: str
    hints: List[str]
    solution: str
    code_solution: Optional[str] = None


@dataclass(frozen=True)
class Question:
    """Pregunta de evaluación con retroalimentación detallada."""

    id: str
    subtopic_id: str
    question_type: str  # "Selección múltiple", "Caso aplicado", "Cálculo / Traza", "Verdadero / Falso"
    prompt: str
    options: List[str]
    correct_index: int
    explanation: str


@dataclass(frozen=True)
class VideoResource:
    """Video educativo de YouTube asociado a un subtema o laboratorio."""

    title: str
    channel: str
    url: str
    duration: str = ""
    summary: str = ""
    from_recommended_channel: bool = False


@dataclass(frozen=True)
class Subtopic:
    """Subtema completo de una unidad temática del programa."""

    id: str
    code: str
    title: str
    summary: str
    learning_objectives: List[str]
    theory_markdown: str
    key_formulas: List[Dict[str, str]] = field(default_factory=list)
    pseudocode: Optional[str] = None
    case_study: Optional[Dict[str, str]] = None
    solved_exercises: List[SolvedExercise] = field(default_factory=list)
    proposed_exercises: List[ProposedExercise] = field(default_factory=list)
    questions: List[Question] = field(default_factory=list)
    simulator_id: Optional[str] = None
    video: Optional[VideoResource] = None


@dataclass(frozen=True)
class Unit:
    """Unidad temática principal del programa de Sistemas Inteligentes."""

    id: str
    number: int
    title: str
    description: str
    subtopics: List[Subtopic] = field(default_factory=list)
