# src/data_prep/features.py

from __future__ import annotations
import numpy as np
import pandas as pd


def add_time_blocks(df: pd.DataFrame, minutes_col: str = "CRS_DEP_MIN") -> pd.DataFrame:
    """Crea bloque horario para captar patrones de congestión por franja."""
    out = df.copy()
    if minutes_col not in out.columns:
        return out

    out["DEP_BLOCK"] = pd.cut(
        out[minutes_col],
        bins=[-1, 360, 720, 1080, 1440],
        labels=["NOCHE_MADRUGADA", "MANANA", "TARDE", "NOCHE"]
    ).astype("object")
    return out


def add_route(df: pd.DataFrame) -> pd.DataFrame:
    """Crea la ruta ORIGIN_DEST (reduce ruido de interacciones ORIGIN x DEST)."""
    out = df.copy()
    if "ORIGIN" in out.columns and "DEST" in out.columns:
        out["ROUTE"] = out["ORIGIN"].astype(str) + "_" + out["DEST"].astype(str)
    return out


def add_weekend_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Crea bandera de fin de semana si existe DAY_OF_WEEK (1-7)."""
    out = df.copy()
    if "DAY_OF_WEEK" in out.columns:
        out["IS_WEEKEND"] = out["DAY_OF_WEEK"].isin([6, 7]).astype(int)
    return out


def create_target_delay15(df: pd.DataFrame, delay_col: str = "DEP_DELAY", threshold: int = 15) -> pd.DataFrame:
    """
    Target binario:
    - 1 si DEP_DELAY >= threshold
    - 0 si DEP_DELAY < threshold
    """
    out = df.copy()
    if delay_col not in out.columns:
        raise ValueError(f"No existe la columna objetivo {delay_col}")

    out = out.dropna(subset=[delay_col]).copy()
    out["DELAY15"] = (out[delay_col] >= threshold).astype(int)
    return out
