# Contexto 3: Módulo Interactivo en Python (Streamlit) — Áreas Temáticas Página 2
**Fecha de registro:** 2026-12-10

## 1. Instrucciones
* Integrar en el proyecto de Sistemas Inteligentes una aplicación interactiva en Python (Streamlit) que cubra exactamente las áreas temáticas de la página 2 del programa de la asignatura (Doctorado en Inteligencia Artificial):
  - Unidad 1: Inteligencia Artificial (`1.a` Agentes inteligentes, `1.b` Implicancias éticas).
  - Unidad 2: Resolución de Problemas por Búsquedas (`2.a` Agentes de resolución, `2.b` Búsquedas no informadas, `2.c` Heurísticas e informadas, `2.d` Búsqueda estocástica HC/TS, `2.e` Búsqueda basada en población GA/ACO/PSO, `2.f` CSP).
  - Unidad 3: Ingeniería del Conocimiento (`3.a` Datos/Información/Conocimiento, `3.b` Sistemas basados en conocimiento, `3.c` Tipos de KBS, `3.d` Adquisición, `3.e` Representación, `3.f` Reglas, redes semánticas y marcos).
  - Unidad 4: Razonamiento Artificial (`4.a` Agentes lógicos, `4.b` Razonamiento lógico, `4.c` Cuantificación de la incertidumbre, `4.d` Razonamiento probabilístico, `4.e` Lógica difusa y razonamiento aproximado).
  - Unidad 5: Sistemas Expertos (`5.a` Introducción a los sistemas expertos).
* Dotar a cada subtema de teoría formal de posgrado (con fórmulas LaTeX, pseudocódigo y casos de estudio), ejercicios resueltos paso a paso, ejercicios propuestos con pistas/solución y tests autocorregibles con retroalimentación detallada y escala de notas 1.0–7.0.
* Integrar directamente el motor existente `bayes_reasoning.py` dentro del laboratorio interactivo de la Unidad 4, complementado con laboratorios de búsqueda en grafos (Mapa de Rumania), metaheurísticas (HC/TS/GA) y lógica difusa (Mamdani).
* Guardar el progreso del estudiante de forma persistente en `progreso_usuario.json` (ignorado en git) y validar el módulo mediante pruebas unitarias y renderizado headless de Streamlit.

## 2. Plan de Trabajo (Resumen)
* **Objetivo:** Proveer una plataforma educativa modular en Python/Streamlit para estudiar, practicar, simular y autoevaluar todas las áreas temáticas de la página 2 del programa de Sistemas Inteligentes.
* **Fases/Hitos principales:**
  1. Verificación del entorno Python (`streamlit`, `numpy`, `matplotlib`) y diseño de arquitectura modular (`si_module/`).
  2. Creación de modelos tipados (`models.py`), persistencia local (`storage.py`) y cuatro motores de simulación interactiva (`simulators.py`).
  3. Redacción exhaustiva de las 5 unidades y 20 subtemas (40 ejercicios resueltos, 40 propuestos, 100 preguntas de test).
  4. Construcción de la aplicación `app.py` con panel de progreso, estudio por subtema, evaluaciones integradoras/simulacro de cátedra y hub de laboratorios.
  5. Validación automatizada con `unittest` y `streamlit.testing.v1.AppTest`.
* **Entregables:**
  - `app.py`: Aplicación principal ejecutable con `streamlit run app.py`.
  - `si_module/`: Paquete modular con `models.py`, `storage.py`, `simulators.py`, `content/unit1_ia.py` .. `unit5_expert.py` y `tests/test_module.py`.
  - `requirements.txt` y actualización de `.gitignore`.

## 3. Referencias
* **Path del plan original:** `app.py`
