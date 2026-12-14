import re
import unicodedata
import pandas as pd

from med.config import SILVER_DIR

DATE_COLS = [
    "fechaexpedicion",
    "fechavencimiento",
    "fechaactivo",
    "fechainactivo",
]

# Curated corrections for verified wrong ATC assignments in INVIMA source data (by plain expedientecum)
ATC_EXPEDIENTE_CORRECTIONS: dict[str, str] = {
    "20270094": "N06AX27",  # SPRAVATO (Esketamina nasal) — estaba como L01EK (oncología)
    "20174435": "L04AC19",  # ENSPRYNG (Satralizumab SC) — estaba como D11AX57 (colágeno)
    "20111919": "J02AC02",  # ITRAISDIN (Itraconazol) — estaba como J02AC01 (fluconazol)
    "20001979": "S01XA20",  # SPLASH TEARS (lágrimas artificiales) — estaba como M01AX25
}

# Obsolete WHO ATC codes still present in INVIMA -> current WHO ATC codes
ATC_OMS_HOMOLOGATION: dict[str, str] = {
    "N03AX16": "N02BF02",  # Pregabalina
    "J01DA09": "J01DB05",  # Cefadroxilo
}

# Topical NSAIDs incorrectly assigned systemic M01 ATCs
TOPICAL_NSAID_ATC_MAP: dict[str, str] = {
    "M01AB05": "M02AA15",  # Diclofenaco tópico
    "M01AC01": "M02AA07",  # Piroxicam tópico
}

LEADING_DOSE_RE = re.compile(
    r"^\s*\d+(?:[.,]\d+)?\s*(?:MG|G|MCG|ML|UI|%|MEQ)\s*(?:DE\s+)?",
    re.I,
)
SUSPECT_MG_DRUG_RE = re.compile(
    r"ACETAMINOFEN|PARACETAMOL|IBUPROFENO|LOSARTAN|ENALAPRIL|METFORMINA|WARFARINA|"
    r"LEVOTIROXINA|DIGOXINA|OMEPRAZOL|MORFINA|HIDROMORFONA|FENTANILO|AMOXICILINA|"
    r"VANCOMICINA|CAPTOPRIL|AMLODIPINO|ATORVASTATINA|FUROSEMIDA"
)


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


def _clean_ingredient_norm(value: object) -> object:
    """Strip leading asterisks, bullets, and stray dose prefixes from normalized ingredient keys."""
    norm = _normalize_key(value)
    if pd.isna(norm):
        return pd.NA
    text = str(norm).lstrip("*•·- ").strip()
    text = LEADING_DOSE_RE.sub("", text).strip()
    text = text.lstrip("*•·- ").strip()
    return text or norm


def _normalize_unidad_referencia(value: object) -> object:
    """Collapse phrasing variants of unidadreferencia into canonical tokens."""
    norm = _normalize_key(value)
    if pd.isna(norm):
        return pd.NA
    s = str(norm)
    if re.search(r"\b100\s*ML\b", s):
        return "100 ML"
    if re.search(r"\b5\s*ML\b", s):
        return "5 ML"
    if re.search(r"\b1\s*ML\b|\bCADA\s*ML\b", s) or s == "ML":
        return "ML"
    if "TABLETA" in s or "COMPRIMIDO" in s:
        return "TABLETA"
    if "CAPSULA" in s:
        return "CAPSULA"
    if "AMPOLLA" in s:
        return "AMPOLLA"
    if "FRASCO" in s:
        return "FRASCO"
    if "SOBRE" in s:
        return "SOBRE"
    if "DOSIS" in s:
        return "DOSIS"
    if "100 G" in s:
        return "100 G"
    return s


def _normalize_expediente(value: object) -> str:
    """Strip dots and whitespace from an expedientecum token."""
    if pd.isna(value):
        return ""
    return str(value).replace(".", "").strip()


def _apply_atc_corrections(df: pd.DataFrame) -> pd.DataFrame:
    """Preserve original INVIMA ATC and apply verified corrections / WHO homologations."""
    df["atc_invima_original"] = df["atc"]
    exp_plain = df["expedientecum"].map(_normalize_expediente)
    via_norm = df["viaadministracion"].map(lambda v: "" if pd.isna(v) else str(_normalize_key(v)))

    new_atcs = []
    for raw_atc, exp_s, via_s in zip(df["atc"], exp_plain, via_norm):
        atc_s = "" if pd.isna(raw_atc) else str(raw_atc).strip().upper()
        if exp_s in ATC_EXPEDIENTE_CORRECTIONS:
            new_atcs.append(ATC_EXPEDIENTE_CORRECTIONS[exp_s])
        elif atc_s in TOPICAL_NSAID_ATC_MAP and "TOPICA" in via_s:
            new_atcs.append(TOPICAL_NSAID_ATC_MAP[atc_s])
        elif atc_s in ATC_OMS_HOMOLOGATION:
            new_atcs.append(ATC_OMS_HOMOLOGATION[atc_s])
        else:
            new_atcs.append(raw_atc)

    df["atc"] = pd.Series(new_atcs, index=df.index, dtype="string")
    return df


def _flag_suspicious_quantities(df: pd.DataFrame) -> pd.Series:
    """Flag zero/negative/null quantities or likely 1000x unit typos (e.g. '250 g / 5 mL')."""
    qty = df["cantidad"]
    unit = df["unidadmedida"].fillna("").astype(str).str.strip().str.lower()
    ing = df["principioactivo_norm"].fillna("").astype(str)
    suspect_zero_or_neg = qty.notna() & (qty <= 0)
    suspect_g_typo = (
        unit.isin({"g", "gr", "gm"})
        & (qty >= 20)
        & ing.str.contains(SUSPECT_MG_DRUG_RE, regex=True)
    )
    return (suspect_zero_or_neg | suspect_g_typo).astype(bool)


def transform_invima(df_invima: pd.DataFrame) -> pd.DataFrame:
    """Clean strings, convert numeric/boolean/date types, normalize keys, and fix known ATCs."""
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

    df["fechavencimiento_indeterminada"] = (
        (df["estadoregistro"] == "Vigente")
        & df["fechavencimiento"].isna()
        & (~df["sin_vencimiento"].fillna(False))
    ).astype(bool)

    df["principioactivo_norm"] = df["principioactivo"].map(_clean_ingredient_norm).astype("string")
    df["unidadreferencia_norm"] = df["unidadreferencia"].map(_normalize_unidad_referencia).astype("string")
    df["cum_norm"] = (
        df["expedientecum"].map(_normalize_expediente)
        + "-"
        + df["consecutivocum"].fillna("").astype(str).str.replace(".", "", regex=False).str.strip()
    ).astype("string")
    df["cantidad_sospechosa"] = _flag_suspicious_quantities(df)

    df = _apply_atc_corrections(df)
    return df.drop_duplicates().reset_index(drop=True)


def transform_venta_libre(df_venta_libre: pd.DataFrame) -> pd.DataFrame:
    """Clean multiline OTC records and add normalized active-ingredient join key."""
    df = df_venta_libre.copy()
    for col in df.columns:
        df[col] = _clean_text_series(df[col])

    df["principioactivo_norm"] = df["principioactivo"].map(_clean_ingredient_norm).astype("string")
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
