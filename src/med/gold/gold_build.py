import unicodedata

import pandas as pd

from med.config import GOLD_DIR, SILVER_DIR
from med.gold.clinical_build import (
    _build_invima_atc_summary,
    build_atc_ficha_clinica,
    build_cima_gold_tables,
    enrich_maestro_clinical,
)

PRESENTATION_KEYS = [
    "expedientecum",
    "consecutivocum",
    "registrosanitario",
    "estadoregistro",
]

COMPOSITION_KEYS = [
    *PRESENTATION_KEYS,
    "principioactivo_norm",
    "cantidad",
    "unidadmedida",
    "unidadreferencia",
]

COMPOSITION_COLS = [
    "expediente",
    *PRESENTATION_KEYS,
    "estadocum",
    "ium",
    "producto",
    "atc",
    "descripcionatc",
    "viaadministracion",
    "formafarmaceutica",
    "concentracion",
    "principioactivo",
    "principioactivo_norm",
    "cantidad",
    "unidadmedida",
    "unidadreferencia",
]


def _format_quantity(value: object) -> str | None:
    """Format a numeric quantity without scientific notation or trailing zeros."""
    if pd.isna(value):
        return None
    formatted = f"{float(value):.10f}".rstrip("0").rstrip(".")
    return "0" if formatted in {"", "-0"} else formatted


def _format_composition_item(
    principio: object,
    cantidad: object,
    unidadmedida: object,
    unidadreferencia: object,
) -> str:
    """Build a paired 'ingredient dose unit (ref)' description string."""
    name = "" if pd.isna(principio) else str(principio)
    qty = _format_quantity(cantidad)
    unit = None if pd.isna(unidadmedida) else str(unidadmedida)
    ref = None if pd.isna(unidadreferencia) else str(unidadreferencia)

    dose = " ".join(part for part in (qty, unit) if part)
    text = " ".join(part for part in (name, dose) if part)
    if ref:
        text = f"{text} ({ref})" if text else f"({ref})"
    return text


def _format_role_item(tiporol: object, nombrerol: object) -> object:
    """Format a paired 'TIPOROL: NOMBREROL' string, preserving missing pairs as NA."""
    tipo = None if pd.isna(tiporol) else str(tiporol).strip()
    nombre = None if pd.isna(nombrerol) else str(nombrerol).strip()
    if tipo and nombre:
        return f"{tipo}: {nombre}"
    return nombre or tipo or pd.NA


def _route_bucket(form_or_via: object) -> str:
    """Classify a pharmaceutical form or route into a coarse compatibility bucket."""
    if pd.isna(form_or_via):
        return "OTRA"
    text = unicodedata.normalize("NFKD", str(form_or_via))
    s = "".join(ch for ch in text if not unicodedata.combining(ch)).upper()
    if any(k in s for k in ("OFTALM", "OPTIC", "COLIRIO", "OCULAR")):
        return "OFTALMICA"
    if any(k in s for k in ("OTIC", "AURICULAR")):
        return "OTICA"
    if "NASAL" in s:
        return "NASAL"
    if any(k in s for k in ("VAGIN", "OVULO")):
        return "VAGINAL"
    if any(k in s for k in ("RECTAL", "SUPOSITORIO", "ENEMA")):
        return "RECTAL"
    if any(k in s for k in ("INHAL", "AEROSOL", "NEBULIZ")):
        return "INHALATORIA"
    if any(k in s for k in ("INYECT", "INTRAVEN", "INTRAMUSC", "SUBCUTAN", "PARENTERAL", "PERFUS", "INFUS")):
        return "PARENTERAL"
    if "EMULSION ORAL" in s:
        return "ORAL_LIQUIDO"
    if any(k in s for k in ("TOPIC", "CREMA", "UNGUENTO", "POMADA", "LOCION", "GEL", "CHAMPU", "EMULSION", "CUTANE", "DERM", "PARCHE", "ESMALTE", "JABON", "SPRAY")):
        return "TOPICA"
    if any(k in s for k in ("JARABE", "SUSPENSION", "GOTAS", "SOLUCION ORAL", "ELIXIR", "POLVO PARA RECONSTITUIR")):
        return "ORAL_LIQUIDO"
    if any(k in s for k in ("TABLETA", "COMPRIMID", "CAPSULA", "GRANULADO", "GRAGEA", "MASTICABLE")):
        return "ORAL_SOLIDO"
    if "ORAL" in s:
        return "ORAL"
    return "OTRA"


def _build_otc_sets(df_venta_libre: pd.DataFrame) -> set[tuple[frozenset[str], str]]:
    """Parse OTC active-ingredient combinations paired with route bucket."""
    otc_sets: set[tuple[frozenset[str], str]] = set()
    has_form = "formafarmaceutica" in df_venta_libre.columns
    for idx, raw in df_venta_libre["principioactivo_norm"].items():
        if pd.isna(raw):
            continue
        parts = frozenset(part.strip() for part in str(raw).split("+") if part.strip())
        if not parts:
            continue
        bucket = _route_bucket(df_venta_libre.loc[idx, "formafarmaceutica"]) if has_form else "OTRA"
        otc_sets.add((parts, bucket))
    return otc_sets


def _aggregate_text_column(
    df: pd.DataFrame,
    key_cols: list[str],
    value_col: str,
    sep: str = " | ",
) -> pd.Series:
    """Collect unique non-missing values of value_col per key_cols into a string Series."""
    subset = df[[*key_cols, value_col]].dropna(subset=[value_col]).drop_duplicates()
    if subset.empty:
        return pd.Series(dtype="string")

    subset = subset.sort_values([*key_cols, value_col])
    grouped: dict[tuple, list[str]] = {}
    col_arrays = [subset[c].tolist() for c in key_cols]
    val_array = subset[value_col].tolist()
    for row in zip(*col_arrays, val_array):
        grouped.setdefault(row[:-1], []).append(str(row[-1]))

    idx = pd.MultiIndex.from_tuples(grouped.keys(), names=key_cols)
    return pd.Series([sep.join(vals) for vals in grouped.values()], index=idx, dtype="string")


def _summarize_composition(
    composicion: pd.DataFrame,
    otc_sets: set[tuple[frozenset[str], str]],
) -> pd.DataFrame:
    """Summarize ingredient-level composition rows back to presentation grain."""
    grouped: dict[tuple, dict[str, object]] = {}
    cols = [
        *PRESENTATION_KEYS,
        "principioactivo",
        "principioactivo_norm",
        "cantidad",
        "unidadmedida",
        "unidadreferencia",
        "formafarmaceutica",
        "viaadministracion",
    ]
    for row in zip(*(composicion[c].tolist() for c in cols)):
        key = row[:4]
        principio, principio_norm, cantidad, unidad, ref, forma, via = row[4:]
        entry = grouped.get(key)
        if entry is None:
            entry = {
                "principios_by_norm": {},
                "detalles": [],
                "cantidades": [],
                "unidades": {},
                "refs": {},
                "route_bucket": _route_bucket(forma if pd.notna(forma) else via),
            }
            grouped[key] = entry
        if entry["route_bucket"] == "OTRA":
            entry["route_bucket"] = _route_bucket(via)

        if pd.notna(principio_norm):
            norm_str = str(principio_norm)
            raw_str = norm_str if pd.isna(principio) else str(principio)
            entry["principios_by_norm"].setdefault(norm_str, raw_str)

        item_text = _format_composition_item(principio, cantidad, unidad, ref)
        if item_text:
            entry["detalles"].append(item_text)

        entry["cantidades"].append(cantidad)
        if pd.notna(unidad):
            entry["unidades"].setdefault(str(unidad), None)
        if pd.notna(ref):
            entry["refs"].setdefault(str(ref), None)

    records = []
    keys = []
    for key, entry in grouped.items():
        principios_by_norm: dict[str, str] = entry["principios_by_norm"]
        cantidades: list[object] = entry["cantidades"]
        # Keep scalar cantidad only when the presentation has a single composition row.
        scalar_cantidad = cantidades[0] if len(cantidades) == 1 else pd.NA
        ing_set = frozenset(principios_by_norm.keys())
        bucket = str(entry["route_bucket"])
        is_otc = bool(ing_set) and ((ing_set, bucket) in otc_sets)

        keys.append(key)
        records.append(
            {
                "principioactivo": " + ".join(principios_by_norm.values()) or pd.NA,
                "principioactivo_norm": " + ".join(principios_by_norm.keys()) or pd.NA,
                "composicion_detalle": " | ".join(entry["detalles"]) or pd.NA,
                "num_principios_activos": len(principios_by_norm),
                "cantidad": scalar_cantidad,
                "unidadmedida": " | ".join(entry["unidades"]) or pd.NA,
                "unidadreferencia": " | ".join(entry["refs"]) or pd.NA,
                "es_venta_libre": is_otc,
            }
        )

    summary = pd.DataFrame(records, index=pd.MultiIndex.from_tuples(keys, names=PRESENTATION_KEYS))
    for col in (
        "principioactivo",
        "principioactivo_norm",
        "composicion_detalle",
        "unidadmedida",
        "unidadreferencia",
    ):
        summary[col] = summary[col].astype("string")
    summary["num_principios_activos"] = summary["num_principios_activos"].astype("Int64")
    summary["cantidad"] = summary["cantidad"].astype("Float64")
    summary["es_venta_libre"] = summary["es_venta_libre"].astype(bool)
    return summary


def build_medicamentos_composicion(df_invima: pd.DataFrame) -> pd.DataFrame:
    """Build an active-ingredient + dose child table without role/ATC multiplication."""
    sort_cols = [*COMPOSITION_KEYS, "atc", "viaadministracion"]
    comp = (
        df_invima.sort_values(sort_cols, na_position="last")
        .drop_duplicates(subset=COMPOSITION_KEYS)[COMPOSITION_COLS]
        .reset_index(drop=True)
    )
    return comp


def build_medicamentos_maestro(
    df_invima: pd.DataFrame,
    df_venta_libre: pd.DataFrame,
    composicion: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build a presentation-level master table preserving all ingredients, doses, and roles."""
    if composicion is None:
        composicion = build_medicamentos_composicion(df_invima)

    otc_sets = _build_otc_sets(df_venta_libre)

    # Sort deterministically by ATC before taking base presentation attributes.
    maestro = (
        df_invima.sort_values([*PRESENTATION_KEYS, "atc"], na_position="last")
        .drop_duplicates(subset=PRESENTATION_KEYS)
        .set_index(PRESENTATION_KEYS)
    )

    comp_summary = _summarize_composition(composicion, otc_sets).reindex(maestro.index)
    for col in comp_summary.columns:
        maestro[col] = comp_summary[col]

    roles_df = df_invima[[*PRESENTATION_KEYS, "tiporol", "nombrerol"]].drop_duplicates().copy()
    roles_df["roles_detalle"] = [
        _format_role_item(t, n) for t, n in zip(roles_df["tiporol"], roles_df["nombrerol"])
    ]

    maestro["titular"] = _aggregate_text_column(df_invima, PRESENTATION_KEYS, "titular").reindex(
        maestro.index
    )
    maestro["viaadministracion"] = _aggregate_text_column(
        df_invima, PRESENTATION_KEYS, "viaadministracion"
    ).reindex(maestro.index)
    maestro["atcs"] = _aggregate_text_column(df_invima, PRESENTATION_KEYS, "atc").reindex(
        maestro.index
    )
    maestro["descripciones_atc"] = _aggregate_text_column(
        df_invima, PRESENTATION_KEYS, "descripcionatc"
    ).reindex(maestro.index)
    maestro["tiporol"] = _aggregate_text_column(roles_df, PRESENTATION_KEYS, "tiporol").reindex(
        maestro.index
    )
    maestro["nombrerol"] = _aggregate_text_column(
        roles_df, PRESENTATION_KEYS, "nombrerol"
    ).reindex(maestro.index)
    maestro["roles_detalle"] = _aggregate_text_column(
        roles_df, PRESENTATION_KEYS, "roles_detalle"
    ).reindex(maestro.index)

    return maestro.reset_index()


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

    composicion = build_medicamentos_composicion(df_invima)
    maestro_base = build_medicamentos_maestro(df_invima, df_venta_libre, composicion=composicion)

    invima_atcs = set(_build_invima_atc_summary(maestro_base)["atc"].dropna().tolist())
    atc_interacciones, atc_duplicidades, atc_geriatria = build_cima_gold_tables(invima_atcs)
    atc_ficha_clinica = build_atc_ficha_clinica(
        maestro_base,
        atc_interacciones,
        atc_duplicidades,
        atc_geriatria,
    )
    maestro = enrich_maestro_clinical(maestro_base, atc_ficha_clinica)

    resumen_atc = build_resumen_atc(maestro)
    resumen_estados = build_resumen_estados(maestro)

    outputs = {
        "medicamentos_maestro": maestro,
        "medicamentos_composicion": composicion,
        "atc_ficha_clinica": atc_ficha_clinica,
        "atc_interacciones": atc_interacciones,
        "atc_duplicidades": atc_duplicidades,
        "atc_geriatria": atc_geriatria,
        "resumen_atc": resumen_atc,
        "resumen_estados": resumen_estados,
    }
    for name, table in outputs.items():
        table.to_parquet(GOLD_DIR / f"{name}.parquet", index=False)

    return outputs
