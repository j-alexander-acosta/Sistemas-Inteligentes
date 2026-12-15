# Contexto 6: Adición de Random Forest (Gini Global y Regresión) a la Comparación SLR / GOR2 / GOR1 / SHAP
**Fecha de registro:** 2026-12-15

## 1. Instrucciones
* Extender la comparación del dataset clínico `risk_factors_cervical_cancer.csv` incorporando el modelo **Random Forest (`RF`)** tanto a nivel global (clasificación hacia `Biopsy` con Reducción Media de Impureza de Gini, lado a lado con TreeSHAP en log-odds al estilo de la Figura 8) como a nivel bivariado sobre las 2 preguntas seleccionadas (`Age` vs `Num of pregnancies`, $n=802$).
* Comparar los **5 modelos (`SLR`, `GOR2`, `GOR1`, `SHAP (GBRT)` y `RF`)** con idénticas métricas en muestra, validación cruzada 5-fold, atribución TreeSHAP/LinearSHAP exacta, sensibilidad a $\eta \in \{0.5, 1.0, 2.0\}$ e IC 95% bootstrap.
* Actualizar las figuras a 300 DPI, las tablas CSV/LaTeX, la interfaz bilingüe de `app.py`, la suite `pytest` y enviar los cambios a GitHub.

## 2. Plan de Trabajo (Resumen)
* **Objetivo:** Integrar Random Forest (Gini y Regresión con TreeSHAP exacto) en el módulo `cervical_stats`, el experimento reproducible y el laboratorio interactivo de Streamlit.
* **Fases/Hitos principales:**
  1. Implementación en `cervical_stats/shap_comparison.py` de `_build_gini_classification_tree`, `RFRegressorResult` y `fit_rf_regressor` con TreeSHAP exacto.
  2. Actualización de `cervical_stats/plotting.py` para los 5 modelos y la Figura 8 doble (TreeSHAP vs Gini).
  3. Ejecución de `experiments/run_cervical_shap_comparison.py` y verificación visual de figuras 300 DPI.
  4. Actualización de `app.py`, `si_module/i18n.py` y `cervical_stats/tests/test_shap_comparison.py`.
  5. Validación completa con `pytest` y envío de cambios a GitHub (`origin/main`).
* **Entregables:** `cervical_stats/shap_comparison.py`, `cervical_stats/plotting.py`, `experiments/run_cervical_shap_comparison.py`, `results/cervical_shap_comparison/*`, `app.py`, `si_module/i18n.py`, `cervical_stats/tests/test_shap_comparison.py`, `contexto/context6.md`.

## 3. Referencias
* **Path del plan original:** `cervical_stats/shap_comparison.py`
