# Contexto 2: Incorporación de Banco de Ejercicios y Registro de Casos Clínicos
**Fecha de registro:** 2026-11-12

## 1. Instrucciones
* Implementar una sección dentro del dashboard `dashboard_bayes.html` que permita registrar y gestionar ejercicios clínicos personalizados mediante enunciados textuales y parámetros numéricos.
* Incorporar el caso de estudio clínico propuesto por el usuario:
  - *Prevalencia:* 2% ($P(C) = 0.02$).
  - *Sensibilidad:* 95% ($P(+ \mid C) = 0.95$).
  - *Tasa de falsos positivos:* 10% ($P(+ \mid \neg C) = 0.10 \implies$ Especificidad = 90%).
* Dotar al formulario de sincronización automática entre tasa de falsos positivos y especificidad, almacenamiento en `localStorage` y botones para cargar casos instantáneamente en el Escenario 1 o Escenario 2.
* Actualizar el script analítico `bayes_reasoning.py` y el documento maestro `teorema_bayes_razonamiento_probabilistico.md` con la resolución formal del ejercicio.

## 2. Plan de Trabajo (Resumen)
* **Objetivo:** Facilitar la experimentación y el registro continuo de problemas bayesianos directamente en la interfaz gráfica del usuario.
* **Fases/Hitos principales:**
  1. Integración de la sección "Banco y Registro de Ejemplos / Problemas Clínicos" en el encabezado del dashboard interactivo.
  2. Implementación del formulario colapsable con validaciones y persistencia en navegador (`localStorage`).
  3. Preconfiguración del caso de infección al 2% como caso predeterminado activo.
  4. Documentación matemática y analítica en Markdown y Python.
* **Entregables:**
  - `dashboard_bayes.html`: Interfaz actualizada con formulario y tarjetas de casos interactivos.
  - `bayes_reasoning.py`: Ejecución de consola actualizada con el nuevo ejercicio.
  - `teorema_bayes_razonamiento_probabilistico.md`: Sección 3.5 con el desglose matemático formal.

## 3. Referencias
* **Path del plan original:** `teorema_bayes_razonamiento_probabilistico.md`
