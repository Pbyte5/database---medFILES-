from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from med.config import SILVER_DIR

FDA_BATCH_COLS = [
    "set_id",
    "unii",
    "substance_name",
    "generic_name",
    "route",
    "drug_interactions",
    "contraindications",
    "indications_and_usage",
    "dosage_and_administration",
    "warnings",
    "boxed_warning",
    "adverse_reactions",
]

FDA_DETAIL_COLS = [
    "set_id",
    "substance_name",
    "generic_name",
    "pharm_class_epc",
    "pharm_class_moa",
    "indications_and_usage",
    "dosage_and_administration",
    "contraindications",
    "boxed_warning",
    "warnings",
    "drug_interactions",
    "adverse_reactions",
    "pregnancy",
]

FDA_OPTIONAL_DETAIL_COLS = [
    "nursing_mothers",
    "geriatric_use",
    "pediatric_use",
    "overdosage",
    "use_in_specific_populations",
]


def _expected_route_family(atc: str) -> str | None:
    """Return coarse expected route family for an ATC code to avoid cross-route FDA leakage."""
    if not atc:
        return None
    # Oral systemic drugs inside ATC group D (retinoids/finasteride) must not be treated as topical.
    if atc.startswith(("D10B", "D11AX10")):
        return "SYSTEMIC"
    if atc.startswith("D10AD04"):
        return None
    if atc.startswith(("D", "M02", "C05B")):
        return "TOPICAL"
    if atc.startswith("S01"):
        return "OPHTHALMIC"
    if atc.startswith("S02"):
        return "OTIC"
    if atc.startswith("R01"):
        return "NASAL"
    if atc.startswith(("B01", "J01", "J02", "J05", "H02", "N02", "N03", "N05", "N06", "C07", "C09", "A10")):
        return "SYSTEMIC"
    return None


def _fda_route_matches(atc: str, routes: list[str] | None) -> int:
    """Score route compatibility between an ATC class and an openFDA label's routes."""
    expected = _expected_route_family(atc)
    if not expected or not routes:
        return 0
    r_upper = " ".join(str(x).upper() for x in routes if x)
    if expected == "TOPICAL":
        if any(k in r_upper for k in ("TOPICAL", "CUTANEOUS", "TRANSDERMAL")):
            return 250
        if any(k in r_upper for k in ("ORAL", "INTRAVENOUS", "INTRAMUSCULAR", "SUBCUTANEOUS")):
            return -600
    elif expected == "OPHTHALMIC":
        return 250 if "OPHTHALMIC" in r_upper else -600
    elif expected == "OTIC":
        return 250 if ("OTIC" in r_upper or "AURICULAR" in r_upper) else -600
    elif expected == "NASAL":
        return 250 if "NASAL" in r_upper else -600
    elif expected == "SYSTEMIC":
        if any(k in r_upper for k in ("ORAL", "INTRAVENOUS", "INTRAMUSCULAR", "SUBCUTANEOUS", "INTRAVASCULAR", "PARENTERAL", "NASAL")):
            return 200
        if any(k in r_upper for k in ("TOPICAL", "OPHTHALMIC", "OTIC")):
            return -600
    return 0

FDA_RICHNESS_WEIGHTS = {
    "drug_interactions": 40,
    "contraindications": 20,
    "indications_and_usage": 15,
    "dosage_and_administration": 15,
    "warnings": 10,
    "adverse_reactions": 5,
    "boxed_warning": 5,
}


def _join_list_col(value: object) -> object:
    """Join a Parquet list/array value into a clean ' | '-separated string."""
    if value is None:
        return pd.NA
    items = [str(x).strip() for x in value if x is not None and str(x).strip()]
    return " | ".join(dict.fromkeys(items)) if items else pd.NA


def _str_or_na(value: object) -> object:
    """Return stripped text or pd.NA safely without evaluating NA truthiness."""
    if value is None or pd.isna(value):
        return pd.NA
    text = str(value).strip()
    return text or pd.NA


def _build_invima_atc_summary(maestro: pd.DataFrame) -> pd.DataFrame:
    """Collect unique INVIMA ATC codes (including secondary ATCs) with metadata."""
    rows = []
    for atcs_str, primary_atc, desc, estado in zip(
        maestro["atcs"],
        maestro["atc"],
        maestro["descripcionatc"],
        maestro["estadoregistro"],
    ):
        is_vig = estado == "Vigente"
        if pd.notna(atcs_str):
            for code in str(atcs_str).split(" | "):
                code = code.strip()
                if code:
                    rows.append((code, desc if code == primary_atc else pd.NA, is_vig))
        elif pd.notna(primary_atc):
            rows.append((str(primary_atc).strip(), desc, is_vig))

    df = pd.DataFrame(rows, columns=["atc", "descripcionatc_invima", "en_vigentes_invima"])
    agg = (
        df.sort_values(["atc", "descripcionatc_invima"], na_position="last")
        .groupby("atc", as_index=False)
        .agg(
            descripcionatc_invima=("descripcionatc_invima", "first"),
            en_vigentes_invima=("en_vigentes_invima", "any"),
        )
    )
    agg["atc"] = agg["atc"].astype("string")
    agg["descripcionatc_invima"] = agg["descripcionatc_invima"].astype("string")
    agg["en_vigentes_invima"] = agg["en_vigentes_invima"].astype(bool)
    return agg


def _prefix_in_set(prefix: object, targets: set[str]) -> bool:
    """Return True if any ATC code in targets starts with the given ATC prefix."""
    if pd.isna(prefix):
        return False
    p = str(prefix).strip()
    return any(code.startswith(p) for code in targets)


def build_cima_gold_tables(
    invima_atcs: set[str],
    silver_dir: Path = SILVER_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Filter CIMA Silver interactions, duplicities, and geriatric alerts to INVIMA ATCs."""
    inter_path = silver_dir / "cima_interacciones.parquet"
    dup_path = silver_dir / "cima_duplicidades.parquet"
    ger_path = silver_dir / "cima_geriatria.parquet"

    if inter_path.exists():
        inter = pd.read_parquet(inter_path).rename(columns={"cod_atc": "atc"})
        inter = inter[inter["atc"].isin(invima_atcs)].copy()
        inter["atc_interaccion_en_invima"] = [
            _prefix_in_set(code, invima_atcs) for code in inter["atc_interaccion"]
        ]
        inter["es_autoreferencia_clase"] = [
            str(a).startswith(str(b)) or str(b).startswith(str(a))
            for a, b in zip(inter["atc"], inter["atc_interaccion"])
        ]
        inter = inter.reset_index(drop=True)
    else:
        inter = pd.DataFrame(
            columns=[
                "atc",
                "atc_interaccion",
                "descripcion_atc_interaccion",
                "efecto_interaccion",
                "recomendacion_interaccion",
                "atc_interaccion_en_invima",
            ]
        )

    if dup_path.exists():
        dup = pd.read_parquet(dup_path).rename(columns={"cod_atc": "atc"})
        dup = dup[dup["atc"].isin(invima_atcs)].reset_index(drop=True)
    else:
        dup = pd.DataFrame(
            columns=[
                "atc",
                "atc_duplicidad",
                "descripcion_atc_duplicidad",
                "efecto_duplicidad",
                "recomendacion_duplicidad",
            ]
        )

    if ger_path.exists():
        ger = pd.read_parquet(ger_path).rename(columns={"cod_atc": "atc"})
        ger = ger[ger["atc"].isin(invima_atcs)].copy()
        ger["alerta_geriatria"] = ger["alerta_geriatria"].fillna(ger["riesgo_geriatria"]).fillna(
            "Precaución en adulto mayor"
        )
        ger = ger.reset_index(drop=True)
    else:
        ger = pd.DataFrame(
            columns=["atc", "alerta_geriatria", "riesgo_geriatria", "recomendacion_geriatria"]
        )

    return inter, dup, ger


def _match_openfda_by_rxnav(
    rxnav_map: pd.DataFrame,
    openfda_path: Path,
) -> pd.DataFrame:
    """Stream openFDA labels and pick the highest-scoring representative label per ATC."""
    empty_cols = [
        "atc",
        "fda_set_id",
        "fda_match_type",
        "fda_substance_name",
        "fda_generic_name",
        "fda_pharm_class_epc",
        "fda_pharm_class_moa",
        "fda_indications_and_usage",
        "fda_dosage_and_administration",
        "fda_contraindications",
        "fda_boxed_warning",
        "fda_warnings",
        "fda_drug_interactions",
        "fda_adverse_reactions",
        "fda_pregnancy",
    ]
    if rxnav_map.empty or not openfda_path.exists():
        return pd.DataFrame(columns=empty_cols)

    unii_to_atcs: dict[str, list[str]] = {}
    name_to_atcs: dict[str, list[str]] = {}
    combo_atcs: list[tuple[str, tuple[str, ...]]] = []
    atc_is_combo: dict[str, bool] = {}

    for row in rxnav_map.itertuples(index=False):
        if pd.isna(row.rxcui):
            continue
        atc = str(row.atc)
        rname = "" if pd.isna(row.rxnorm_name) else str(row.rxnorm_name).strip().upper()
        is_combo = (row.rxnorm_tty == "MIN") or (" / " in rname)
        atc_is_combo[atc] = is_combo

        if pd.notna(row.unii):
            unii_to_atcs.setdefault(str(row.unii).strip().upper(), []).append(atc)
        if rname and not is_combo:
            name_to_atcs.setdefault(rname, []).append(atc)
        elif rname and is_combo:
            parts = tuple(p.strip() for p in rname.split("/") if p.strip())
            if len(parts) >= 2:
                combo_atcs.append((atc, parts))

    best_by_atc: dict[str, tuple[int, str, str]] = {}
    pf = pq.ParquetFile(openfda_path)
    richness_cols = list(FDA_RICHNESS_WEIGHTS.keys())

    for batch in pf.iter_batches(batch_size=25_000, columns=FDA_BATCH_COLS):
        data = batch.to_pydict()
        n_rows = len(data["set_id"])
        for i in range(n_rows):
            set_id = data["set_id"][i]
            if not set_id:
                continue

            u_list = data["unii"][i] or []
            s_list = data["substance_name"][i] or []
            g_list = data["generic_name"][i] or []

            u_upper = {str(x).strip().upper() for x in u_list if x}
            s_upper = {str(x).strip().upper() for x in s_list if x}
            g_upper = {str(x).strip().upper() for x in g_list if x}

            candidates: dict[str, tuple[int, str]] = {}
            for u in u_upper:
                for atc in unii_to_atcs.get(u, ()):
                    candidates[atc] = (300, "unii")
            for s in s_upper:
                for atc in name_to_atcs.get(s, ()):
                    if atc not in candidates:
                        candidates[atc] = (200, "substance_name")
            for g in g_upper:
                for atc in name_to_atcs.get(g, ()):
                    if atc not in candidates:
                        candidates[atc] = (100, "generic_name")

            if combo_atcs and (s_upper or g_upper):
                combined_text = " ".join(s_upper | g_upper)
                for atc, parts in combo_atcs:
                    if atc not in candidates and all(part in combined_text for part in parts):
                        candidates[atc] = (150, "combo_name")

            if not candidates:
                continue

            richness = sum(
                weight for col, weight in zip(richness_cols, FDA_RICHNESS_WEIGHTS.values()) if data[col][i] is not None
            )
            n_subs = len(s_upper) if s_upper else len(u_upper)
            r_list = data["route"][i] or []

            for atc, (base_score, match_type) in candidates.items():
                # Prevent fixed combinations (e.g. DEFENCATH = taurolidine + heparin)
                # from contaminating monotherapy ATCs (e.g. B01AB01 heparin).
                if not atc_is_combo.get(atc, False) and n_subs > 1:
                    continue
                route_bonus = _fda_route_matches(atc, r_list)
                if route_bonus <= -600:
                    continue
                score = base_score + richness + route_bonus
                if not atc_is_combo.get(atc, False) and n_subs == 1:
                    score += 500
                prev = best_by_atc.get(atc)
                if prev is None or score > prev[0]:
                    best_by_atc[atc] = (score, set_id, match_type)

    if not best_by_atc:
        return pd.DataFrame(columns=empty_cols)

    available_cols = set(pf.schema_arrow.names)
    extra_cols = [c for c in FDA_OPTIONAL_DETAIL_COLS if c in available_cols]
    winning_ids = sorted({val[1] for val in best_by_atc.values()})
    fda_selected = pq.read_table(
        openfda_path,
        columns=[*FDA_DETAIL_COLS, *extra_cols],
        filters=[("set_id", "in", winning_ids)],
    ).to_pandas()
    fda_by_id = fda_selected.set_index("set_id")

    rows = []
    for atc, (_, set_id, match_type) in sorted(best_by_atc.items()):
        rec = fda_by_id.loc[set_id]
        row_dict = {
            "atc": atc,
            "fda_set_id": set_id,
            "fda_match_type": match_type,
            "fda_substance_name": _join_list_col(rec["substance_name"]),
            "fda_generic_name": _join_list_col(rec["generic_name"]),
            "fda_pharm_class_epc": _join_list_col(rec["pharm_class_epc"]),
            "fda_pharm_class_moa": _join_list_col(rec["pharm_class_moa"]),
            "fda_indications_and_usage": _str_or_na(rec["indications_and_usage"]),
            "fda_dosage_and_administration": _str_or_na(rec["dosage_and_administration"]),
            "fda_contraindications": _str_or_na(rec["contraindications"]),
            "fda_boxed_warning": _str_or_na(rec["boxed_warning"]),
            "fda_warnings": _str_or_na(rec["warnings"]),
            "fda_drug_interactions": _str_or_na(rec["drug_interactions"]),
            "fda_adverse_reactions": _str_or_na(rec["adverse_reactions"]),
            "fda_pregnancy": _str_or_na(rec["pregnancy"]),
        }
        for col in extra_cols:
            row_dict[f"fda_{col}"] = _str_or_na(rec[col])
        rows.append(row_dict)

    df = pd.DataFrame(rows)
    return df.astype("string")


def build_atc_ficha_clinica(
    maestro: pd.DataFrame,
    atc_interacciones: pd.DataFrame,
    atc_duplicidades: pd.DataFrame,
    atc_geriatria: pd.DataFrame,
    silver_dir: Path = SILVER_DIR,
) -> pd.DataFrame:
    """Combine INVIMA ATCs with CIMA Spanish profiles, RxNav IDs, and openFDA labels."""
    base = _build_invima_atc_summary(maestro)

    rxnav_path = silver_dir / "rxnav_atc_map.parquet"
    if rxnav_path.exists():
        rxnav = pd.read_parquet(rxnav_path).drop_duplicates(subset=["atc"])
        base = base.merge(rxnav[["atc", "rxcui", "rxnorm_name", "unii"]], on="atc", how="left")
    else:
        for col in ("rxcui", "rxnorm_name", "unii"):
            base[col] = pd.Series(pd.NA, index=base.index, dtype="string")
        rxnav = pd.DataFrame(columns=["atc", "rxcui", "rxnorm_name", "rxnorm_tty", "unii"])

    cima_path = silver_dir / "cima_atc_perfil.parquet"
    if cima_path.exists():
        cima = pd.read_parquet(cima_path).rename(
            columns={
                "cod_atc": "atc",
                "teratogenia": "teratogenia_cima",
                "alerta_conduccion": "alerta_conduccion_cima",
                "triangulo_negro": "triangulo_negro_cima",
                "psicotropo": "psicotropo_cima",
                "estupefaciente": "estupefaciente_cima",
                "biomarcadores": "biomarcadores_cima",
                "url_fictec": "url_fictec_cima",
                "url_prosp": "url_prosp_cima",
            }
        )
        cima["en_cima"] = True
        cima = cima.drop(columns=["des_nomco_ejemplo"], errors="ignore")
        base = base.merge(cima, on="atc", how="left")
    else:
        base["en_cima"] = False
        for col in ("teratogenia_cima", "biomarcadores_cima", "url_fictec_cima", "url_prosp_cima"):
            base[col] = pd.Series(pd.NA, index=base.index, dtype="string")
        for col in (
            "alerta_conduccion_cima",
            "triangulo_negro_cima",
            "psicotropo_cima",
            "estupefaciente_cima",
        ):
            base[col] = False

    base["en_cima"] = base["en_cima"].fillna(False).astype(bool)
    for col in (
        "alerta_conduccion_cima",
        "triangulo_negro_cima",
        "psicotropo_cima",
        "estupefaciente_cima",
    ):
        base[col] = base[col].fillna(False).astype(bool)

    for df_counts, col_name in (
        (atc_interacciones, "num_interacciones_cima"),
        (atc_duplicidades, "num_duplicidades_cima"),
        (atc_geriatria, "num_alertas_geriatria_cima"),
    ):
        counts = df_counts["atc"].value_counts() if not df_counts.empty else pd.Series(dtype="int64")
        base[col_name] = base["atc"].map(counts).fillna(0).astype("Int64")

    fda_df = _match_openfda_by_rxnav(rxnav, silver_dir / "openfda_drug_label.parquet")
    base = base.merge(fda_df, on="atc", how="left")
    base["en_fda"] = base["fda_set_id"].notna()

    def _source_label(has_cima: bool, has_fda: bool) -> object:
        if has_cima and has_fda:
            return "CIMA + openFDA"
        if has_cima:
            return "CIMA"
        if has_fda:
            return "openFDA"
        return pd.NA

    base["fuente_clinica"] = pd.Series(
        [_source_label(c, f) for c, f in zip(base["en_cima"], base["en_fda"])],
        dtype="string",
    )

    # Keep only ATCs that have clinical coverage from at least one external source.
    ficha = base[base["en_cima"] | base["en_fda"]].reset_index(drop=True)
    return ficha


def enrich_maestro_clinical(maestro: pd.DataFrame, ficha: pd.DataFrame) -> pd.DataFrame:
    """Attach lightweight clinical flags from atc_ficha_clinica onto medicamentos_maestro."""
    flag_cols = [
        "atc",
        "en_cima",
        "en_fda",
        "num_interacciones_cima",
        "num_duplicidades_cima",
        "num_alertas_geriatria_cima",
        "teratogenia_cima",
        "alerta_conduccion_cima",
        "psicotropo_cima",
        "estupefaciente_cima",
    ]
    flags = ficha[flag_cols].copy()
    flags["boxed_warning_fda"] = ficha["fda_boxed_warning"].notna()
    flags = flags.rename(columns={"en_cima": "tiene_cima", "en_fda": "tiene_fda"})

    enriched = maestro.merge(flags, on="atc", how="left")
    for bool_col in (
        "tiene_cima",
        "tiene_fda",
        "alerta_conduccion_cima",
        "psicotropo_cima",
        "estupefaciente_cima",
        "boxed_warning_fda",
    ):
        enriched[bool_col] = enriched[bool_col].fillna(False).astype(bool)

    for count_col in (
        "num_interacciones_cima",
        "num_duplicidades_cima",
        "num_alertas_geriatria_cima",
    ):
        enriched[count_col] = enriched[count_col].fillna(0).astype("Int64")

    enriched["tiene_interacciones_cima"] = enriched["num_interacciones_cima"] > 0
    enriched["tiene_duplicidades_cima"] = enriched["num_duplicidades_cima"] > 0
    enriched["tiene_alerta_geriatria"] = enriched["num_alertas_geriatria_cima"] > 0
    return enriched
