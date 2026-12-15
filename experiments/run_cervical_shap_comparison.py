"""Experimento reproducible: SLR vs GOR2 vs GOR1 vs SHAP sobre `risk_factors_cervical_cancer.csv`.

Selección de 2 preguntas guiada por la atribución global TreeSHAP (Figura 8):
  - X = Age (Top-5 en TreeSHAP y Gini)
  - Y = Num of pregnancies (#1 en TreeSHAP y Gini; mayor correlación r ≈ 0.55 entre Top-5)

Uso:
    .venv/bin/python experiments/run_cervical_shap_comparison.py
    .venv/bin/python experiments/run_cervical_shap_comparison.py --x-col Age --y-col "First sexual intercourse"

Salidas (en ``results/cervical_shap_comparison/``):
    * global_shap_ranking.png / .csv / .tex  – atribución global TreeSHAP (log-odds hacia Biopsy)
    * comparison_eta_<eta>.png               – ajuste 4 modelos + perfil de atribución SHAP (300 DPI)
    * eta_sensitivity_shap.png               – sensibilidad de pendiente, RMSE y CV-RMSE a eta
    * comparison_table_shap.csv / .tex       – tabla comparativa principal (4 modelos)
    * eta_sensitivity_shap.csv / .tex        – sensibilidad completa a eta
    * bootstrap_ci_shap.csv                  – IC 95 % bootstrap para pendiente, RMSE y mean|SHAP|
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from cervical_stats import (  # noqa: E402
    DEFAULT_UCI_CSV,
    bootstrap_comparison_with_shap,
    compare_with_shap,
    compute_global_shap_ranking,
    eta_sensitivity_with_shap,
    export_table,
    load_uci_cervical_dataset,
    load_uci_pair,
)
from cervical_stats.plotting import (  # noqa: E402
    plot_eta_sensitivity_with_shap,
    plot_global_shap_attribution,
    plot_regression_with_shap,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=DEFAULT_UCI_CSV, help="Ruta a risk_factors_cervical_cancer.csv.")
    p.add_argument("--x-col", default="Age", help="Primera pregunta del cuestionario (eje X).")
    p.add_argument("--y-col", default="Num of pregnancies", help="Segunda pregunta del cuestionario (eje Y).")
    p.add_argument("--target", default="Biopsy", help="Objetivo clínico para el ranking global TreeSHAP.")
    p.add_argument("--eta", type=float, default=1.0, help="Razón principal eta = sigma_y^2 / sigma_x^2.")
    p.add_argument("--etas", type=float, nargs="+", default=[0.5, 1.0, 2.0], help="Valores de eta para sensibilidad.")
    p.add_argument("--cv-folds", type=int, default=5, help="Número de pliegues de validación cruzada.")
    p.add_argument("--n-boot", type=int, default=300, help="Réplicas bootstrap (0 para omitir).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "cervical_shap_comparison")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> pd.DataFrame:
    args = parse_args(argv)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")

    # 1) Carga completa y atribución global TreeSHAP (log-odds hacia Biopsy)
    df_uci = load_uci_cervical_dataset(args.csv)
    global_report = compute_global_shap_ranking(df_uci, target_col=args.target, seed=args.seed)
    export_table(
        global_report.ranking.set_index("rank"),
        out / "global_shap_ranking.csv",
        out / "global_shap_ranking.tex",
        caption=f"Atribución global TreeSHAP (log-odds) en UCI hacia {args.target}.",
        label="tab:global_shap_uci",
    )
    fig_g = plot_global_shap_attribution(
        global_report.ranking,
        selected_pair=(args.x_col, args.y_col),
        save_path=out / "global_shap_ranking.png",
    )
    plt.close(fig_g)

    print(
        f"[global SHAP + RF] target={global_report.target_col} | train={global_report.n_train} "
        f"| test={global_report.n_test} | ROC-AUC GBDT={global_report.roc_auc_test:.4f} "
        f"| ROC-AUC RF={global_report.rf_roc_auc_test:.4f} "
        f"| max_efficiency_error={global_report.max_efficiency_error:.2e}"
    )
    print("\n=== Top 8 Atribución Global: TreeSHAP (GBDT) vs Gini (Random Forest) ===")
    print(global_report.ranking.head(8).to_string(index=False))

    # 2) Carga limpia del par de 2 preguntas seleccionadas (eliminación por pares sin imputar error)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pair = load_uci_pair(x_col=args.x_col, y_col=args.y_col, path=args.csv)
    for w in caught:
        print(f"[aviso] {w.message}")
    x, y = pair.x, pair.y
    print(f"\n[par seleccionado] X='{pair.x_name}' vs Y='{pair.y_name}' (n={x.size}, descartadas={pair.n_dropped})")

    # 3) Comparación SLR vs GOR2 vs GOR1 vs SHAP vs RF para cada eta + figuras 300 DPI
    etas = sorted(set(args.etas) | {args.eta})
    main_table: Optional[pd.DataFrame] = None
    for eta in etas:
        table_e, lin_fits, shap_fit, rf_fit = compare_with_shap(
            x, y, eta=eta, cv_folds=args.cv_folds, seed=args.seed
        )
        fig = plot_regression_with_shap(
            x,
            y,
            lin_fits,
            shap_fit,
            rf_result=rf_fit,
            x_label=f"{pair.x_name} (X)",
            y_label=f"{pair.y_name} (Y)",
            save_path=out / f"comparison_eta_{eta:g}.png",
        )
        plt.close(fig)
        if abs(eta - args.eta) < 1e-12:
            main_table = table_e

    assert main_table is not None
    export_table(
        main_table,
        out / "comparison_table_shap.csv",
        out / "comparison_table_shap.tex",
        caption=f"Comparación SLR, GOR2, GOR1, SHAP y Random Forest ({pair.x_name} vs {pair.y_name}, $\\eta={args.eta:g}$).",
        label="tab:gor_vs_shap_rf",
    )
    print(f"\n=== Tabla comparativa SLR vs GOR2 vs GOR1 vs SHAP vs RF (eta = {args.eta:g}) ===")
    print(main_table)

    # 4) Análisis de sensibilidad a eta
    sens = eta_sensitivity_with_shap(x, y, etas=args.etas, cv_folds=args.cv_folds, seed=args.seed)
    export_table(
        sens,
        out / "eta_sensitivity_shap.csv",
        out / "eta_sensitivity_shap.tex",
        caption=f"Sensibilidad a $\\eta$: SLR, GOR2, GOR1, SHAP y Random Forest ({pair.x_name} vs {pair.y_name}).",
        label="tab:eta_sensitivity_shap_rf",
    )
    fig_s = plot_eta_sensitivity_with_shap(sens, save_path=out / "eta_sensitivity_shap.png")
    plt.close(fig_s)
    print(f"\n=== Sensibilidad a eta ({args.etas}) ===")
    print(sens[["slope", "intercept", "RMSE", "MAE", "R2", "CV_RMSE", "CV_R2", "mean_abs_SHAP"]])

    # 5) Bootstrap 95 %
    if args.n_boot > 0:
        boot = bootstrap_comparison_with_shap(x, y, eta=args.eta, n_boot=args.n_boot, seed=args.seed)
        export_table(boot, out / "bootstrap_ci_shap.csv")
        print(f"\n=== IC 95 % bootstrap (eta = {args.eta:g}, B = {args.n_boot}) ===")
        print(boot)

    print(f"\n[salidas] Archivos guardados en {out}")
    return main_table


if __name__ == "__main__":
    main()
