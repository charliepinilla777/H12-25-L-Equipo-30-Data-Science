# src/data_prep/cleaning.py

from __future__ import annotations
import numpy as np
import pandas as pd


# Columnas que suelen ser "leakage" o ruido si tu objetivo es predecir ANTES de despegar.
# (Se eliminan si existen en el dataset)
DEFAULT_LEAKAGE_COLS = [
    "ARR_DELAY", "ARR_DELAY_NEW", "ARR_TIME",
    "WHEELS_ON", "WHEELS_OFF", "TAXI_IN", "TAXI_OUT",
    "CARRIER_DELAY", "WEATHER_DELAY", "NAS_DELAY", "SECURITY_DELAY", "LATE_AIRCRAFT_DELAY",
    "DIVERTED", "CANCELLED",  # estas dos se usan para filtrar y luego pueden eliminarse
]


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte nombres de columnas a UPPER y quita espacios."""
    out = df.copy()
    out.columns = [str(c).strip().upper() for c in out.columns]
    return out


def filter_cancelled_diverted(df: pd.DataFrame, keep_diverted: bool = False) -> pd.DataFrame:
    """Reduce ruido: elimina cancelados y opcionalmente desviados."""
    out = df.copy()
    if "CANCELLED" in out.columns:
        out = out[out["CANCELLED"] == 0].copy()
    if (not keep_diverted) and ("DIVERTED" in out.columns):
        out = out[out["DIVERTED"] == 0].copy()
    return out


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Elimina duplicados exactos. Si tienes una key tipo FL_DATE + FL_NUM + ORIGIN + DEST,
    se podría deduplicar por subset, pero aquí hacemos lo más seguro: duplicado total.
    """
    return df.drop_duplicates().copy()


def hhmm_to_minutes(x) -> float:
    """Convierte HHMM (ej 930) a minutos del día (570). Devuelve NaN si es inválido."""
    if pd.isna(x):
        return np.nan
    try:
        x = int(x)
    except Exception:
        return np.nan

    hh = x // 100
    mm = x % 100
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return np.nan
    return float(hh * 60 + mm)


def clean_hhmm_column(df: pd.DataFrame, col: str, out_col: str) -> pd.DataFrame:
    """Crea una nueva columna en minutos del día a partir de HHMM."""
    out = df.copy()
    if col in out.columns:
        out[out_col] = out[col].apply(hhmm_to_minutes)
    return out


def coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Fuerza columnas numéricas, convirtiendo errores a NaN."""
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def clip_outliers_iqr(df: pd.DataFrame, col: str, k: float = 3.0) -> pd.DataFrame:
    """
    Reducción de ruido: recorte de outliers con IQR (robusto).
    k=3 suele ser conservador (menos agresivo).
    """
    out = df.copy()
    if col not in out.columns:
        return out

    s = out[col].dropna()
    if s.empty:
        return out

    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return out

    lo = q1 - k * iqr
    hi = q3 + k * iqr
    out[col] = out[col].clip(lo, hi)
    return out


def clip_outliers_quantile(df: pd.DataFrame, col: str, q_low: float = 0.01, q_high: float = 0.99) -> pd.DataFrame:
    """Winsorizing por percentiles (muy útil en delays)."""
    out = df.copy()
    if col not in out.columns:
        return out

    s = out[col].dropna()
    if s.empty:
        return out

    lo, hi = s.quantile(q_low), s.quantile(q_high)
    out[col] = out[col].clip(lo, hi)
    return out


def group_rare_categories(df: pd.DataFrame, col: str, min_count: int = 500, other_label: str = "OTHER") -> pd.DataFrame:
    """
    Reduce ruido + reduce dimensionalidad de OneHot:
    valores raros -> OTHER.
    """
    out = df.copy()
    if col not in out.columns:
        return out

    vc = out[col].astype("object").value_counts(dropna=False)
    rare_values = set(vc[vc < min_count].index)

    out[col] = out[col].astype("object").apply(lambda v: other_label if v in rare_values else v)
    out[col] = out[col].fillna("UNKNOWN")
    return out


def drop_leakage_columns(df: pd.DataFrame, extra_cols: list[str] | None = None) -> pd.DataFrame:
    """Elimina columnas que pueden generar 'fuga de información' o ruido."""
    out = df.copy()
    cols = set(DEFAULT_LEAKAGE_COLS)
    if extra_cols:
        cols.update([c.upper() for c in extra_cols])

    drop_cols = [c for c in out.columns if c in cols]
    return out.drop(columns=drop_cols, errors="ignore").copy()


def basic_validity_filters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filtros de validez (reduce ruido):
    - distancia > 0 (si existe)
    - ORIGIN/DEST no nulos
    - CRS_DEP_MIN válido si lo usamos
    """
    out = df.copy()

    if "DISTANCE" in out.columns:
        out = out[(out["DISTANCE"].isna()) | (out["DISTANCE"] > 0)].copy()

    for c in ["ORIGIN", "DEST"]:
        if c in out.columns:
            out = out[out[c].notna()].copy()

    if "CRS_DEP_MIN" in out.columns:
        out = out[(out["CRS_DEP_MIN"].isna()) | ((out["CRS_DEP_MIN"] >= 0) & (out["CRS_DEP_MIN"] <= 1439))].copy()

    return out


def downcast_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Optimiza memoria (eficaz en datasets grandes):
    - numéricas a tipos más pequeños
    - categóricas a category cuando tiene sentido
    """
    out = df.copy()

    # downcast numéricos
    for c in out.select_dtypes(include=["int64", "float64"]).columns:
        out[c] = pd.to_numeric(out[c], downcast="integer" if "INT" in str(out[c].dtype).upper() else "float")

    # categoricals típicas si existen
    for c in ["OP_CARRIER", "CARRIER", "AIRLINE", "ORIGIN", "DEST", "ROUTE", "DEP_BLOCK"]:
        if c in out.columns:
            out[c] = out[c].astype("category")

    return out
