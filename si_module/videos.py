"""Catálogo verificado de videos educativos en YouTube para cada subtema y laboratorio.

Incluye videos seleccionados del canal recomendado del Dr. Andrés Farall (UBA)
en probabilidad, inferencia bayesiana, regresión lineal, Random Forest y XGBoost,
complementados con clases académicas en español para todos los subtemas de Sistemas Inteligentes.
"""

from __future__ import annotations

from typing import Dict, List

from .models import VideoResource

RECOMMENDED_CHANNEL_URL = "https://www.youtube.com/channel/UC5Rup8Tq90zOekekkNlSdRQ/videos"

SUBTOPIC_VIDEOS: Dict[str, VideoResource] = {
    "1.a": VideoResource(
        title="EP. 01 — Agentes inteligentes ante el caos real: percepción, decisión y racionalidad",
        channel="Alejandro Franco",
        url="https://www.youtube.com/watch?v=IfReiEM5jTE",
        duration="20 min",
        summary="Introduce el ciclo percepción-acción, racionalidad, arquitectura PEAS y tipos de entornos en agentes inteligentes.",
    ),
    "1.b": VideoResource(
        title="Ética y Sesgos Algorítmicos en IA | Uso Responsable de la Inteligencia Artificial",
        channel="DAS Conocimiento",
        url="https://www.youtube.com/watch?v=ZQv-E04rnWs",
        duration="5:44",
        summary="Analiza los sesgos algorítmicos, la transparencia, la responsabilidad y los principios éticos en sistemas inteligentes.",
    ),
    "2.a": VideoResource(
        title="EP. 03 — Cómo la IA formula problemas de búsqueda: estados, acciones y soluciones",
        channel="Alejandro Franco",
        url="https://www.youtube.com/watch?v=G9w2VK40u1c",
        duration="14:55",
        summary="Explica cómo un agente formaliza espacio de estados, estado inicial, modelo de transición, prueba de meta y costo de camino.",
    ),
    "2.b": VideoResource(
        title="Algoritmos de búsqueda no informada, DFS y BFS",
        channel="Ernesto Ulises Hernández Martínez",
        url="https://www.youtube.com/watch?v=vGyu8gE9HTs",
        duration="9:01",
        summary="Compara búsqueda en anchura (BFS) y profundidad (DFS), fronteras FIFO/LIFO, completitud y optimalidad.",
    ),
    "2.c": VideoResource(
        title="A* search | Búsqueda A star",
        channel="Pepe Cantoral, Ph.D.",
        url="https://www.youtube.com/watch?v=yxN6yR_7yJM",
        duration="15 min",
        summary="Detalla la función de evaluación f(n) = g(n) + h(n), heurísticas admisibles y trazado paso a paso del algoritmo A*.",
    ),
    "2.d": VideoResource(
        title="Métodos de optimización en AI | Hill Climbing, Simulated Annealing y Tabu Search",
        channel="Chris",
        url="https://www.youtube.com/watch?v=VnrhradgL3k",
        duration="12:05",
        summary="Explica búsqueda local y estocástica, óptimos locales, lista tabú y recocido simulado para escapar de estancamientos.",
    ),
    "2.e": VideoResource(
        title="Introducción a la optimización por colonia de hormigas | 4/17 | UPV",
        channel="Universitat Politècnica de València - UPV",
        url="https://www.youtube.com/watch?v=O05SYvNzKiM",
        duration="9:56",
        summary="Presenta la inteligencia de enjambre y los algoritmos basados en población mediante feromonas, exploración y explotación.",
    ),
    "2.f": VideoResource(
        title="Problemas de satisfacción de restricciones CSP | 16/17 | UPV",
        channel="Universitat Politècnica de València - UPV",
        url="https://www.youtube.com/watch?v=RBDOzf1Inqs",
        duration="10:02",
        summary="Formaliza variables, dominios y restricciones, junto con backtracking y propagación de restricciones en CSP.",
    ),
    "3.a": VideoResource(
        title="SE 1 06 Piramide DIKW Dato Informacion Conocimiento y Sabiduria",
        channel="Liskov Project",
        url="https://www.youtube.com/watch?v=WhQSj5zhOvA",
        duration="5:05",
        summary="Distingue datos, información, conocimiento y sabiduría dentro de la pirámide DIKW aplicada a ingeniería del conocimiento.",
    ),
    "3.b": VideoResource(
        title="Inteligencia Artificial Episodio 8 - Sistemas Basados en Conocimiento",
        channel="Alejandro Javier Garcia",
        url="https://www.youtube.com/watch?v=RL1n-eI0jwY",
        duration="26 min",
        summary="Clase universitaria sobre la arquitectura de sistemas basados en conocimiento: base de conocimiento y motor de inferencia.",
    ),
    "3.c": VideoResource(
        title="Razonamiento Basado en Casos",
        channel="IIIA-CSIC",
        url="https://www.youtube.com/watch?v=TbjlmAy9viY",
        duration="6:34",
        summary="Explica el ciclo CBR (recuperar, reutilizar, revisar y retener) como paradigma clave de sistemas basados en conocimiento.",
    ),
    "3.d": VideoResource(
        title="Ingeniería del Conocimiento",
        channel="Fredy Espitia",
        url="https://www.youtube.com/watch?v=ysv4vfc6O0I",
        duration="17 min",
        summary="Recorre el proceso de elicitación, adquisición, modelado y validación del conocimiento experto.",
    ),
    "3.e": VideoResource(
        title="Técnicas de Representación del Conocimiento en Inteligencia Artificial",
        channel="Andres Gongora",
        url="https://www.youtube.com/watch?v=BX2mMrbhI1M",
        duration="10:43",
        summary="Panorama de formalismos de representación del conocimiento, su expresividad y eficiencia inferencial.",
    ),
    "3.f": VideoResource(
        title="3.2 Representación Conocimiento mediante Redes Semánticas, Marcos, Ontologías",
        channel="Samuel Viñas",
        url="https://www.youtube.com/watch?v=DP1mx8x6vvM",
        duration="6:29",
        summary="Compara redes semánticas, herencia en marcos (frames), reglas de producción y ontologías formales.",
    ),
    "4.a": VideoResource(
        title="Cómo Aprende a Razonar una IA: Lógica Proposicional y de Primer Orden",
        channel="Laboratorio de Códigos",
        url="https://www.youtube.com/watch?v=eywtAm6f2jw",
        duration="12:35",
        summary="Explica cómo los agentes lógicos representan hechos en una base de conocimiento y deducen consecuencias válidas.",
    ),
    "4.b": VideoResource(
        title="IA: lógica de predicados de primer orden - La resolución",
        channel="Sergio Rafael Coria Olguin",
        url="https://www.youtube.com/watch?v=8L00NOXGaPE",
        duration="22 min",
        summary="Demuestra el método de resolución, unificación y refutación en lógica de primer orden.",
    ),
    "4.c": VideoResource(
        title="Espacios de Probabilidad 1",
        channel="Andres Farall",
        url="https://www.youtube.com/watch?v=XdXLNglMUrU",
        duration="15 min",
        summary="Fundamentos formales de espacios de probabilidad, axiomas de Kolmogórov y cuantificación matemática de la incertidumbre.",
        from_recommended_channel=True,
    ),
    "4.d": VideoResource(
        title="Inferencia Bayesiana 1",
        channel="Andres Farall",
        url="https://www.youtube.com/watch?v=-yNpPlE2rIc",
        duration="4:35",
        summary="Introducción clara al teorema de Bayes, probabilidades a priori/a posteriori y actualización probabilística de creencias.",
        from_recommended_channel=True,
    ),
    "4.e": VideoResource(
        title="¿Qué es la Lógica Difusa? Funciones de membresía, reglas y control difuso | Parte 1",
        channel="Estudiando Ingeniería",
        url="https://www.youtube.com/watch?v=4uyTQtU_JEY",
        duration="19 min",
        summary="Desarrolla conjuntos difusos, funciones de pertenencia, inferencia Mamdani y defuzzificación.",
    ),
    "5.a": VideoResource(
        title="Sistemas Expertos, Clase 1 - Parte 1",
        channel="Reynaldo Zeballos",
        url="https://www.youtube.com/watch?v=NzBTBFWyGGI",
        duration="23 min",
        summary="Introduce la arquitectura clásica de un sistema experto, módulos de explicación, base de reglas y casos históricos.",
    ),
}

REGRESSION_LAB_VIDEOS: List[VideoResource] = [
    VideoResource(
        title="Video Modelo Lineal Simple 1",
        channel="Andres Farall",
        url="https://www.youtube.com/watch?v=AsU0AWgxba8",
        duration="5:20",
        summary="Fundamentos del modelo lineal simple (Y = mx + c), interpretación de pendiente e intercepto y ajuste por mínimos cuadrados.",
        from_recommended_channel=True,
    ),
    VideoResource(
        title="Random Forest en Clasificación. Análisis de Calibración de Predicciones.",
        channel="Andres Farall",
        url="https://www.youtube.com/watch?v=9O5cwoOzqSU",
        duration="22 min",
        summary="Explica Random Forest, agregación de árboles, desempeño fuera de muestra y calibración de predicciones.",
        from_recommended_channel=True,
    ),
    VideoResource(
        title="Clasificación por XGBoost, Pipeline Completo de Entrenamiento, Validación y Calibración",
        channel="Andres Farall",
        url="https://www.youtube.com/watch?v=3XSonU50hg4",
        duration="14:43",
        summary="Muestra el flujo completo de Gradient Boosting (XGBoost), validación cruzada e interpretabilidad de modelos basados en árboles.",
        from_recommended_channel=True,
    ),
]
