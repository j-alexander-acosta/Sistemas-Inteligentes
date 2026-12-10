"""Demostración: SLR vs GOR2 vs GOR1 sobre áreas nucleares cervicales.

Uso:
    # Datos sintéticos (por defecto)
    .venv/bin/python experiments/run_demo.py

    # Datos clínicos reales (sin modificar la lógica estadística)
    .venv/bin/python experiments/run_demo.py --csv data/real/areas.csv \
        --x-col area_manual_um2 --y-col area_auto_um2 --eta 1.0

Salidas (en ``results/orthogonal_regression/`` por defecto):
    * comparison_eta_<eta>.png         – figuras de 300 DPI por cada eta
    * eta_sensitivity.png              – pendiente y RMSE vs eta
    * comparison_table.csv / .tex      – tabla comparativa para eta principal
    * eta_sensitivity.csv / .tex       – tabla completa del análisis de sensibilidad
    * bootstrap_ci.csv                 – IC 95 % bootstrap de pendiente e intercepto
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from cervical_stats import (  # noqa: E402
    bootstrap_parameters,
    compare_methods,
    eta_sensitivity,
    export_table,
    fit_all,
    generate_synthetic_cervical_data,
    load_paired_csv,
    save_synthetic_csv,
)
from cervical_stats.plotting import plot_eta_sensitivity, plot_regression_comparison  # noqa: E402
from cervical_stats.synthetic_data import DEFAULT_SYNTHETIC_CSV, X_COL, X_TRUE_COL, Y_COL  # noqa: E402


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=None, help="CSV con datos reales. Si se omite, se usan datos sintéticos.")
    p.add_argument("--x-col", default=X_COL, help="Columna de X observado.")
    p.add_argument("--y-col", default=Y_COL, help="Columna de Y observado.")
    p.add_argument("--eta", type=float, default=1.0, help="eta principal = sigma_y^2 / sigma_x^2.")
    p.add_argument("--etas", type=float, nargs="+", default=[0.5, 1.0, 2.0], help="Valores de eta para sensibilidad.")
    p.add_argument("--n", type=int, default=100, help="Tamaño muestral sintético.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-boot", type=int, default=1000, help="Réplicas bootstrap (0 para omitir).")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "orthogonal_regression")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> pd.DataFrame:
    args = parse_args(argv)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")

    truth = {}
    if args.csv is None:
        df = generate_synthetic_cervical_data(n=args.n, seed=args.seed)
        csv_path = save_synthetic_csv(df, DEFAULT_SYNTHETIC_CSV)
        print(f"[datos] Sintéticos guardados en {csv_path.relative_to(ROOT)}")
        print(f"[datos] Parámetros: {df.attrs}")
        data = load_paired_csv(csv_path, X_COL, Y_COL, x_true_col=X_TRUE_COL)
        truth = {"true_slope": df.attrs["true_slope"], "true_intercept": df.attrs["true_intercept"], "x_true": data.x_true}
    else:
        data = load_paired_csv(args.csv, args.x_col, args.y_col)
        print(f"[datos] CSV real: {args.csv} (n={data.x.size}, filas descartadas={data.n_dropped})")
    x, y = data.x, data.y
    plot_truth = {k: truth[k] for k in ("true_slope", "true_intercept")} if truth else {}

    # 1) Comparación para cada eta + figuras
    etas = sorted(set(args.etas) | {args.eta})
    for eta in etas:
        fits = fit_all(x, y, eta)
        fig = plot_regression_comparison(
            x, y, fits, x_label=f"{data.x_name} (X)", y_label=f"{data.y_name} (Y)",
            save_path=out / f"comparison_eta_{eta:g}.png", **plot_truth,
        )
        plt.close(fig)

    # 2) Tabla principal
    table = compare_methods(x, y, eta=args.eta, **truth)
    export_table(table, out / "comparison_table.csv", out / "comparison_table.tex",
                 caption=f"Comparación de SLR, GOR2 y GOR1 ($\\eta={args.eta:g}$).")
    print(f"\n=== Tabla comparativa (eta = {args.eta:g}) ===")
    print(table)

    # 3) Sensibilidad a eta
    sens = eta_sensitivity(x, y, etas=args.etas, **truth)
    export_table(sens, out / "eta_sensitivity.csv", out / "eta_sensitivity.tex",
                 caption="Sensibilidad de SLR, GOR2 y GOR1 a $\\eta$.", label="tab:eta_sensitivity")
    fig = plot_eta_sensitivity(sens, true_slope=truth.get("true_slope"), save_path=out / "eta_sensitivity.png")
    plt.close(fig)
    cols = ["slope", "intercept", "RMSE", "MAE", "R_xy", "R2"] + (["slope_bias", "RMSE_true_line"] if truth else [])
    print(f"\n=== Análisis de sensibilidad (eta en {args.etas}) ===")
    print(sens[cols])

    # 4) IC bootstrap
    if args.n_boot > 0:
        boot = bootstrap_parameters(x, y, eta=args.eta, n_boot=args.n_boot, seed=args.seed)
        export_table(boot, out / "bootstrap_ci.csv")
        print(f"\n=== IC 95 % bootstrap (eta = {args.eta:g}, B = {args.n_boot}) ===")
        print(boot)

    print(f"\n[salidas] Archivos guardados en {out}")
    return table


if __name__ == "__main__":
    main()
