import pandas as pd

from med.config import GOLD_DIR, SILVER_DIR


def build_medicamentos_maestro(
    df_invima: pd.DataFrame,
    df_venta_libre: pd.DataFrame,
) -> pd.DataFrame:
    """Build a presentation-level master table enriched with OTC (venta_libre) flag."""
    otc_keys = set(df_venta_libre["principioactivo_norm"].dropna())

    maestro = df_invima.drop_duplicates(
        subset=["expedientecum", "consecutivocum", "registrosanitario", "estadoregistro"]
    ).copy()
    maestro["es_venta_libre"] = maestro["principioactivo_norm"].isin(otc_keys)
    return maestro.reset_index(drop=True)


def build_resumen_atc(maestro: pd.DataFrame) -> pd.DataFrame:
    """Aggregate medication counts by ATC code and registration status."""
    return (
        maestro.groupby(["atc", "descripcionatc", "estadoregistro"], dropna=False, as_index=False)
        .size()
        .rename(columns={"size": "total_registros"})
        .sort_values("total_registros", ascending=False)
        .reset_index(drop=True)
    )


def build_resumen_estados(maestro: pd.DataFrame) -> pd.DataFrame:
    """Aggregate medication counts by registration status and OTC flag."""
    return (
        maestro.groupby(["estadoregistro", "es_venta_libre"], dropna=False, as_index=False)
        .size()
        .rename(columns={"size": "total_registros"})
        .sort_values("total_registros", ascending=False)
        .reset_index(drop=True)
    )


def run_gold(
    df_invima: pd.DataFrame | None = None,
    df_venta_libre: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Generate Gold tables from Silver DataFrames (or cached Silver Parquet files)."""
    GOLD_DIR.mkdir(parents=True, exist_ok=True)

    if df_invima is None:
        df_invima = pd.read_parquet(SILVER_DIR / "invima_medicamentos.parquet")
    if df_venta_libre is None:
        df_venta_libre = pd.read_parquet(SILVER_DIR / "venta_libre.parquet")

    maestro = build_medicamentos_maestro(df_invima, df_venta_libre)
    resumen_atc = build_resumen_atc(maestro)
    resumen_estados = build_resumen_estados(maestro)

    outputs = {
        "medicamentos_maestro": maestro,
        "resumen_atc": resumen_atc,
        "resumen_estados": resumen_estados,
    }
    for name, table in outputs.items():
        table.to_parquet(GOLD_DIR / f"{name}.parquet", index=False)

    return outputs
