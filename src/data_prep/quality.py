# src/data_prep/quality.py

from __future__ import annotations
import pandas as pd


def quality_report(df: pd.DataFrame, target_col: str | None = None) -> dict:
    """
    Retorna un mini reporte para documentar limpieza:
    - filas/cols
    - % nulos por columna (top)
    - si hay target: distribución
    """
    report = {
        "shape": df.shape,
        "nulls_top10": df.isna().mean().sort_values(ascending=False).head(10).to_dict(),
    }

    if target_col and target_col in df.columns:
        report["target_distribution"] = df[target_col].value_counts(normalize=True).to_dict()

    return report
