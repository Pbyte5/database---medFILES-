import unicodedata
import pandas as pd

from med.config import SILVER_DIR

DATE_COLS = [
    "fechaexpedicion",
    "fechavencimiento",
    "fechaactivo",
    "fechainactivo",
]


def _clean_text_series(series: pd.Series) -> pd.Series:
    """Collapse newlines and repeated whitespace while preserving missing values."""
    return (
        series.astype("string")
        .str.replace(r"[\r\n]+", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def _normalize_key(value: object) -> object:
    """Normalize text to uppercase ASCII without extra spaces for reliable joins."""
    if pd.isna(value):
        return pd.NA
    text = unicodedata.normalize("NFKD", str(value))
    ascii_text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(ascii_text.upper().split())


def transform_invima(df_invima: pd.DataFrame) -> pd.DataFrame:
    """Clean strings, convert numeric/boolean/date types, and deduplicate INVIMA records."""
    df = df_invima.copy()

    for col in df.columns:
        df[col] = _clean_text_series(df[col])

    df["cantidad"] = pd.to_numeric(
        df["cantidad"].str.replace(",", ".", regex=False),
        errors="coerce",
    )
    df["muestramedica"] = df["muestramedica"].map({"Si": True, "No": False})
    df["sin_vencimiento"] = df["fechavencimiento"].str.contains("3000", na=False)

    for col in DATE_COLS:
        df[col] = pd.to_datetime(df[col], format="mixed", errors="coerce")

    df["principioactivo_norm"] = df["principioactivo"].map(_normalize_key)
    return df.drop_duplicates().reset_index(drop=True)


def transform_venta_libre(df_venta_libre: pd.DataFrame) -> pd.DataFrame:
    """Clean multiline OTC records and add normalized active-ingredient join key."""
    df = df_venta_libre.copy()
    for col in df.columns:
        df[col] = _clean_text_series(df[col])

    df["principioactivo_norm"] = df["principioactivo"].map(_normalize_key)
    return df.drop_duplicates().reset_index(drop=True)


def run_silver(
    df_invima: pd.DataFrame,
    df_venta_libre: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Silver transformations and persist Parquet tables to SILVER_DIR."""
    SILVER_DIR.mkdir(parents=True, exist_ok=True)

    invima_clean = transform_invima(df_invima)
    venta_libre_clean = transform_venta_libre(df_venta_libre)

    invima_clean.to_parquet(SILVER_DIR / "invima_medicamentos.parquet", index=False)
    venta_libre_clean.to_parquet(SILVER_DIR / "venta_libre.parquet", index=False)

    return invima_clean, venta_libre_clean
