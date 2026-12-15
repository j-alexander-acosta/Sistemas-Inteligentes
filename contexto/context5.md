# Contexto 5: Comparación SLR, GOR2, GOR1 vs. Modelo SHAP en Dataset Clínico UCI
**Fecha de registro:** 2026-12-15

## 1. Instrucciones
* Incorporar el archivo clínico real `risk_factors_cervical_cancer.csv` (858 pacientes, 36 columnas, UCI ML Repository) en `data/real/risk_factors_cervical_cancer.csv`.
* Seleccionar 2 preguntas del cuestionario clínico guiándose por la atribución global SHAP (Figura 8 del informe CaCu): se eligen **`Age` ($X$)** y **`Num of pregnancies` ($Y$)** (ambas dentro del Top-5 global en TreeSHAP y Gini, y el par con mayor correlación lineal $r = 0.5489$, $n = 802$ tras eliminación por pares de 56 valores `?`).
* Implementar una comparación rigurosa de los 4 modelos (`SLR`, `GOR2`, `GOR1` y `SHAP (GBRT)` con algoritmo exacto TreeSHAP en log-odds y regresión, más LinearSHAP analítico para los modelos lineales) replicando la estructura del estudio sintético (tabla comparativa, sensibilidad a $\eta \in \{0.5, 1.0, 2.0\}$, IC 95% bootstrap, validación cruzada 5-fold y figuras a 300 DPI).
* Integrar la fuente `UCI Cervical Cancer (SHAP)` directamente en el Laboratorio de Regresión con Error de Medición de `app.py` (con soporte bilingüe en `si_module/i18n.py`) preservando la compatibilidad total con las pruebas existentes.

## 2. Plan de Trabajo (Resumen)
* **Objetivo:** Contrastar los modelos lineales con error de medición (`SLR`, `GOR2`, `GOR1`) frente a un modelo no lineal explicado mediante `TreeSHAP` exacto sobre datos clínicos reales de cáncer cervicouterino.
* **Fases/Hitos principales:**
  1. Análisis exploratorio de `risk_factors_cervical_cancer.csv`, manejo riguroso de valores `?` y evaluación de correlaciones entre los Top-5 predictores de SHAP.
  2. Implementación de `cervical_stats/shap_comparison.py` (GBDT regularizado de 2.º orden, algoritmo exacto TreeSHAP verificado a precisión de máquina $2.66 \times 10^{-15}$, LinearSHAP, CV 5-fold y bootstrap).
  3. Visualizaciones a 300 DPI en `cervical_stats/plotting.py` (ajuste 4 modelos + perfil de atribución $\phi_X(x)$, ranking global TreeSHAP y sensibilidad a $\eta$).
  4. Ejecución de `experiments/run_cervical_shap_comparison.py` con exportación CSV, LaTeX y PNG en `results/cervical_shap_comparison/`.
  5. Integración interactiva en `app.py` e `si_module/i18n.py`, validación con `pytest` y `AppTest`.
* **Entregables:** `data/real/risk_factors_cervical_cancer.csv`, `cervical_stats/shap_comparison.py`, `cervical_stats/plotting.py`, `experiments/run_cervical_shap_comparison.py`, `results/cervical_shap_comparison/*`, `app.py`, `si_module/i18n.py`, `cervical_stats/tests/test_shap_comparison.py`.

## 3. Referencias
* **Path del plan original:** `cervical_stats/shap_comparison.py`
