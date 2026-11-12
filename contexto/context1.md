# Contexto 1: Teorema de Bayes y Razonamiento Probabilístico
**Fecha de registro:** 2026-11-12

## 1. Instrucciones
* Desarrollar la sección pedagógica y técnica sobre "Teorema de Bayes y Razonamiento Probabilístico" para la plataforma y aplicación de Sistemas Inteligentes.
* Formular la ecuación fundamental de Bayes \(P(A \mid B) = \frac{P(B \mid A) P(A)}{P(B)}\) y desglosar rigurosamente sus cuatro componentes: probabilidad a priori, verosimilitud (likelihood), evidencia marginal y probabilidad a posteriori.
* Elaborar un caso de estudio clínico exhaustivo centrado en el problema del falso positivo en tamizajes médicos masivos (demostrando la falacia de la tasa base o *base rate fallacy*).
* Desarrollar una función modular, tipada y testeada en Python para automatizar el cálculo del Valor Predictivo Positivo (VPP / posterior) y métricas asociadas a partir de prevalencia, sensibilidad y especificidad.
* Diseñar la arquitectura y especificación de requerimientos de un dashboard interactivo de simulación bayesiana con controles deslizantes (sliders), gráficos dinámicos y comparación lado a lado de escenarios clínicos (bajo riesgo vs. alto riesgo).
* Proveer una implementación interactiva y ejecutable lista para la aplicación web de Sistemas Inteligentes.

## 2. Plan de Trabajo (Resumen)
* **Objetivo:** Establecer la base teórica, algorítmica y visual del razonamiento bayesiano para agentes inteligentes que operan bajo condiciones de incertidumbre.
* **Fases/Hitos principales:**
  1. Fundamentación matemática y formalización del razonamiento bajo incertidumbre en agentes de IA.
  2. Modelado analítico y numérico del caso de estudio clínico (falsos positivos y frecuencia natural).
  3. Implementación del motor de inferencia bayesiana en Python con validación defensiva de rangos probabilísticos.
  4. Diseño e implementación del dashboard interactivo con sliders de parámetros y visualizaciones comparativas en tiempo real.
* **Entregables:**
  - `teorema_bayes_razonamiento_probabilistico.md`: Documento maestro de contenido didáctico y formal.
  - `bayes_reasoning.py`: Módulo en Python con la función analítica, simulación de poblaciones y tests.
  - `dashboard_bayes.html`: Interfaz interactiva completa (HTML5 + TailwindCSS + Chart.js) para experimentación visual de escenarios.

## 3. Referencias
* **Path del plan original:** `teorema_bayes_razonamiento_probabilistico.md`
