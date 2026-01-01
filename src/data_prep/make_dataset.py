# src/data_prep/make_dataset.py

from __future__ import annotations
import argparse
import json
from pathlib import Path

import pandas as pd
import kagglehub
from kagglehub import KaggleDatasetAdapter

from .cleaning import (
    standardize_columns, filter_cancelled_diverted, drop_duplicates,
    coerce_numeric, clean_hhmm_column, basic_validity_filters,
    clip_outliers_quantile, group_rare_categories, drop_leakage_columns,
    downcast_dtypes
)
from .features import add_time_blocks, add_route, add_weekend_flag, create_target_delay15
from .quality import quality_report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare and clean flight dataset (noise reduction)")

    p.add_argument("--kaggle-dataset", default="threnjen/2019-airline-delays-and-cancellations")
    p.add_argument("--file-path", required=True, help="Nombre del archivo dentro del dataset (ej: 2019.csv)")
    p.add_argument("--out", default="data/processed/flights_clean.csv", help="Salida CSV (por defecto)")

    p.add_argument("--delay-threshold", type=int, default=15)
    p.add_argument("--keep-diverted", action="store_true")
    p.add_argument("--min-count-rare", type=int, default=500)
    p.add_argument("--report", default="data/processed/quality_report.json")

    return p.parse_args()


def main():
    args = parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) Cargar dataset
    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        args.kaggle_dataset,
        args.file_path,
    )

    # 2) Limpieza base
    df = standardize_columns(df)
    df = drop_duplicates(df)
    df = filter_cancelled_diverted(df, keep_diverted=args.keep_diverted)

    # 3) Tipos numéricos clave (ajusta según tus columnas reales)
    numeric_candidates = ["DEP_DELAY", "DISTANCE", "MONTH", "DAY_OF_WEEK", "DAY_OF_MONTH", "CRS_DEP_TIME"]
    df = coerce_numeric(df, [c for c in numeric_candidates if c in df.columns])

    # 4) Hora programada HHMM -> minutos
    df = clean_hhmm_column(df, col="CRS_DEP_TIME", out_col="CRS_DEP_MIN")

    # 5) Features (antes del despegue)
    df = add_time_blocks(df, minutes_col="CRS_DEP_MIN")
    df = add_route(df)
    df = add_weekend_flag(df)

    # 6) Target
    df = create_target_delay15(df, delay_col="DEP_DELAY", threshold=args.delay_threshold)

    # 7) Filtros de validez (ruido)
    df = basic_validity_filters(df)

    # 8) Reducción de ruido por outliers (winsorizing)
    # Retrasos extremos distorsionan (aunque sea clasificación, ayuda)
    if "DEP_DELAY" in df.columns:
        df = clip_outliers_quantile(df, "DEP_DELAY", q_low=0.01, q_high=0.99)

    # 9) Reducir categorías raras (menor ruido + OneHot más pequeño)
    for col in ["ORIGIN", "DEST", "ROUTE", "OP_CARRIER", "CARRIER", "AIRLINE"]:
        if col in df.columns:
            df = group_rare_categories(df, col, min_count=args.min_count_rare)

    # 10) Eliminar leakage (columnas posteriores/causales)
    df = drop_leakage_columns(df)

    # 11) Optimizar tipos
    df = downcast_dtypes(df)

    # 12) Guardar
    df.to_csv(out_path, index=False)

    # 13) Reporte de calidad para tu informe
    rep = quality_report(df, target_col="DELAY15")
    report_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"✅ Dataset limpio guardado en: {out_path}")
    print(f"📄 Reporte de calidad guardado en: {report_path}")
    print("Resumen:", rep)


if __name__ == "__main__":
    main()
