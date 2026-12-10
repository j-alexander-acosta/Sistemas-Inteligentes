# Contexto 4: Módulo de Regresión con Error de Medición (SLR, GOR2, GOR1)
**Fecha de registro:** 2026-12-10

## 1. Instrucciones
* Implementar un módulo reutilizable y tipado que compare SLR, GOR2 (Deming) y GOR1 (Das et al., 2018, *BSSA*) sobre pares de variables continuas con error en ambos ejes, parametrizado por `eta = sigma_y^2 / sigma_x^2` (por defecto 1.0).
* GOR1: proyectar X sobre la recta GOR2 (`x_i = X_i + b1 (Y_i - b1 X_i - b0)/(eta + b1^2)`), ajustar SLR `x_i = a X_i + b` y devolver `b1·a`, `b1·b + b0`.
* Generador sintético `generate_synthetic_cervical_data` (área nuclear manual vs. segmentada, 40–200 µm², ruido gaussiano independiente) con CSV en `data/synthetic/`.
* Desacoplar la entrada de datos (`load_paired_csv`) para conectar el CSV clínico real sin tocar la lógica estadística.
* Métricas: pendiente, intercepto, RMSE, MAE, R_xy (+ R² y métricas frente a la verdad en datos sintéticos), exportables a CSV y LaTeX.
* Figuras a 300 DPI; demo con sensibilidad a eta en [0.5, 1.0, 2.0]; pruebas pytest.

## 2. Plan de Trabajo (Resumen)
* **Objetivo:** Disponer de un pipeline estadístico validado para comparar SLR/GOR2/GOR1 en datos de morfología cervical.
* **Fases/Hitos principales:**
  1. Exploración del repositorio y creación de `.venv` (Python 3.9) con `pandas`, `jinja2`, `pytest`.
  2. Paquete `cervical_stats/` (`orthogonal_regression.py`, `metrics.py`, `synthetic_data.py`, `data_io.py`, `plotting.py`).
  3. Script `experiments/run_demo.py` (sintético por defecto; `--csv/--x-col/--y-col` para datos reales).
  4. Pruebas `cervical_stats/tests/test_orthogonal_regression.py` (convergencia sin ruido, fórmulas, Monte Carlo).
  5. Ejecución de pytest y del demo; salidas en `results/orthogonal_regression/`.
* **Entregables:** `cervical_stats/`, `experiments/run_demo.py`, `data/synthetic/cervical_nuclear_area_synthetic.csv`, `results/orthogonal_regression/*`, `pytest.ini`, `requirements.txt` actualizado.

## 3. Referencias
* **Path del plan original:** `cervical_stats/orthogonal_regression.py`
