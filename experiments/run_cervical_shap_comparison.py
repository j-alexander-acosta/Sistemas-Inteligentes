"""Experimento reproducible: SLR vs GOR2 vs GOR1 vs SHAP (o Random Forest) en UCI Cervical Cancer.

Uso:
    # Comparación con SHAP (GBRT) -> results/cervical_shap_comparison/
    .venv/bin/python experiments/run_cervical_shap_comparison.py --model shap

    # Comparación con Random Forest -> results/cervical_rf_comparison/
    .venv/bin/python experiments/run_cervical_shap_comparison.py --model rf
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
    bootstrap_comparison_with_rf,
    bootstrap_comparison_with_shap,
    compare_with_rf,
    compare_with_shap,
    compute_global_shap_ranking,
    eta_sensitivity_with_rf,
    eta_sensitivity_with_shap,
    export_table,
    load_uci_cervical_dataset,
    load_uci_pair,
)
from cervical_stats.plotting import (  # noqa: E402
    plot_eta_sensitivity_with_shap,
    plot_global_rf_importance,
    plot_global_shap_attribution,
    plot_regression_with_rf,
    plot_regression_with_shap,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["shap", "rf"], default="shap", help="Modelo ML a comparar contra SLR/GOR2/GOR1.")
    p.add_argument("--csv", type=Path, default=DEFAULT_UCI_CSV, help="Ruta a risk_factors_cervical_cancer.csv.")
    p.add_argument("--x-col", default="Age", help="Primera pregunta del cuestionario (eje X).")
    p.add_argument("--y-col", default="Num of pregnancies", help="Segunda pregunta del cuestionario (eje Y).")
    p.add_argument("--target", default="Biopsy", help="Objetivo clínico para el ranking global.")
    p.add_argument("--eta", type=float, default=1.0, help="Razón principal eta = sigma_y^2 / sigma_x^2.")
    p.add_argument("--etas", type=float, nargs="+", default=[0.5, 1.0, 2.0], help="Valores de eta para sensibilidad.")
    p.add_argument("--cv-folds", type=int, default=5, help="Número de pliegues de validación cruzada.")
    p.add_argument("--n-boot", type=int, default=200, help="Réplicas bootstrap (0 para omitir).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> pd.DataFrame:
    args = parse_args(argv)
    is_rf = args.model == "rf"
    tag = "rf" if is_rf else "shap"
    out: Path = args.out or (ROOT / "results" / f"cervical_{tag}_comparison")
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")

    # 1) Carga completa y ranking global (TreeSHAP o Gini RF)
    df_uci = load_uci_cervical_dataset(args.csv)
    global_report = compute_global_shap_ranking(df_uci, target_col=args.target, seed=args.seed)

    if is_rf:
        rf_rank = global_report.ranking[["rf_rank", "feature", "rf_gini_importance", "missing_pct"]].sort_values(
            "rf_gini_importance", ascending=False
        )
        export_table(
            rf_rank.set_index("rf_rank"),
            out / "global_rf_ranking.csv",
            out / "global_rf_ranking.tex",
            caption=f"Importancia global Random Forest (Gini) en UCI hacia {args.target}.",
            label="tab:global_rf_uci",
        )
        fig_g = plot_global_rf_importance(
            global_report.ranking, selected_pair=(args.x_col, args.y_col), save_path=out / "global_rf_ranking.png"
        )
        plt.close(fig_g)
        print(f"[global RF] target={args.target} | ROC-AUC(test)={global_report.rf_roc_auc_test:.4f}")
    else:
        shap_rank = global_report.ranking[["rank", "feature", "mean_abs_shap", "share_pct", "missing_pct"]]
        export_table(
            shap_rank.set_index("rank"),
            out / "global_shap_ranking.csv",
            out / "global_shap_ranking.tex",
            caption=f"Atribución global TreeSHAP (log-odds) en UCI hacia {args.target}.",
            label="tab:global_shap_uci",
        )
        fig_g = plot_global_shap_attribution(
            global_report.ranking, selected_pair=(args.x_col, args.y_col), save_path=out / "global_shap_ranking.png"
        )
        plt.close(fig_g)
        print(
            f"[global SHAP] target={args.target} | ROC-AUC(test)={global_report.roc_auc_test:.4f} "
            f"| max_efficiency_error={global_report.max_efficiency_error:.2e}"
        )

    # 2) Carga limpia del par de 2 preguntas seleccionadas
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pair = load_uci_pair(x_col=args.x_col, y_col=args.y_col, path=args.csv)
    for w in caught:
        print(f"[aviso] {w.message}")
    x, y = pair.x, pair.y

    # 3) Comparación SLR vs GOR2 vs GOR1 vs modelo seleccionado
    etas = sorted(set(args.etas) | {args.eta})
    main_table: Optional[pd.DataFrame] = None
    for eta in etas:
        if is_rf:
            table_e, lin_fits, ml_fit = compare_with_rf(x, y, eta=eta, cv_folds=args.cv_folds, seed=args.seed)
            fig = plot_regression_with_rf(
                x, y, lin_fits, ml_fit, x_label=f"{pair.x_name} (X)", y_label=f"{pair.y_name} (Y)",
                save_path=out / f"comparison_eta_{eta:g}.png",
            )
        else:
            table_e, lin_fits, ml_fit = compare_with_shap(x, y, eta=eta, cv_folds=args.cv_folds, seed=args.seed)
            fig = plot_regression_with_shap(
                x, y, lin_fits, ml_fit, x_label=f"{pair.x_name} (X)", y_label=f"{pair.y_name} (Y)",
                save_path=out / f"comparison_eta_{eta:g}.png",
            )
        plt.close(fig)
        if abs(eta - args.eta) < 1e-12:
            main_table = table_e

    assert main_table is not None
    ml_label = "Random Forest" if is_rf else "SHAP"
    export_table(
        main_table,
        out / f"comparison_table_{tag}.csv",
        out / f"comparison_table_{tag}.tex",
        caption=f"Comparación SLR, GOR2, GOR1 y {ml_label} ({pair.x_name} vs {pair.y_name}, $\\eta={args.eta:g}$).",
        label=f"tab:gor_vs_{tag}",
    )
    print(f"\n=== Tabla comparativa SLR vs GOR2 vs GOR1 vs {ml_label} (eta = {args.eta:g}) ===")
    print(main_table)

    # 4) Análisis de sensibilidad a eta
    sens = (
        eta_sensitivity_with_rf(x, y, etas=args.etas, cv_folds=args.cv_folds, seed=args.seed)
        if is_rf
        else eta_sensitivity_with_shap(x, y, etas=args.etas, cv_folds=args.cv_folds, seed=args.seed)
    )
    export_table(
        sens,
        out / f"eta_sensitivity_{tag}.csv",
        out / f"eta_sensitivity_{tag}.tex",
        caption=f"Sensibilidad a $\\eta$: SLR, GOR2, GOR1 y {ml_label} ({pair.x_name} vs {pair.y_name}).",
        label=f"tab:eta_sensitivity_{tag}",
    )
    fig_s = plot_eta_sensitivity_with_shap(sens, save_path=out / f"eta_sensitivity_{tag}.png")
    plt.close(fig_s)

    # 5) Bootstrap 95 %
    if args.n_boot > 0:
        boot = (
            bootstrap_comparison_with_rf(x, y, eta=args.eta, n_boot=args.n_boot, seed=args.seed)
            if is_rf
            else bootstrap_comparison_with_shap(x, y, eta=args.eta, n_boot=args.n_boot, seed=args.seed)
        )
        export_table(boot, out / f"bootstrap_ci_{tag}.csv")

    print(f"\n[salidas] Archivos guardados en {out}")
    return main_table


if __name__ == "__main__":
    main()
