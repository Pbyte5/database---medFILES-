import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from med.config import BRONZE_DIR, SILVER_DIR


def _find_prescripcion_xml(bronze_dir: Path = BRONZE_DIR) -> Path:
    """Locate CIMA Prescripcion.xml under bronze/cima."""
    cima_dir = bronze_dir / "cima"
    matches = sorted(cima_dir.rglob("Prescripcion.xml"))
    if not matches:
        raise FileNotFoundError(f"No se encontró Prescripcion.xml en {cima_dir}")
    return matches[0]


def _clean_text(value: str | None) -> str | None:
    """Normalize whitespace in XML text values."""
    if not value:
        return None
    cleaned = " ".join(value.split())
    return cleaned or None


def _valid_url(value: str | None) -> str | None:
    """Return an HTTP(S) URL or None for placeholders like 'No Disponible'."""
    cleaned = _clean_text(value)
    if cleaned and cleaned.startswith(("https://", "http://")):
        return cleaned
    return None


def _flag(elem: ET.Element, tag_name: str) -> bool:
    """Read a '0'/'1' boolean flag element from a CIMA prescription node."""
    val = elem.findtext(f"{{*}}{tag_name}")
    return (val or "").strip() == "1"


def _extract_biomarcadores(elem: ET.Element) -> str | None:
    """Format pharmacogenomic biomarker entries on a prescription node."""
    items: list[str] = []
    for bm in elem.findall(".//{*}biomarcadores"):
        marker = _clean_text(bm.findtext("{*}biomarcador"))
        geno = _clean_text(bm.findtext("{*}genotipo_fenotipo"))
        notas = _clean_text(bm.findtext("{*}notas"))
        desc = _clean_text(bm.findtext("{*}descripcion"))
        head = f"{marker} ({geno})" if marker and geno else (marker or geno or "")
        detail = notas or (None if desc == "Ver NOTAS para ampliar información" else desc)
        if head and detail:
            items.append(f"{head}: {detail}")
        elif head:
            items.append(head)
    return " | ".join(dict.fromkeys(items)) if items else None


def _to_sorted_string_df(
    rows: set[tuple[str | None, ...]],
    columns: list[str],
) -> pd.DataFrame:
    """Build a deterministically sorted string DataFrame from a set of tuples."""
    ordered = sorted(rows, key=lambda r: tuple("" if v is None else v for v in r))
    return pd.DataFrame(ordered, columns=columns).astype("string").reset_index(drop=True)


def parse_cima_prescripcion(xml_path: Path | None = None) -> dict[str, pd.DataFrame]:
    """Stream-parse CIMA Prescripcion.xml into ATC-level Silver DataFrames."""
    path = xml_path or _find_prescripcion_xml()

    perfiles: dict[str, dict[str, object]] = {}
    interacciones: set[tuple[str, str, str | None, str | None, str | None]] = set()
    duplicidades: set[tuple[str, str, str | None, str | None, str | None]] = set()
    geriatria: set[tuple[str, str | None, str | None, str | None]] = set()

    for _, elem in ET.iterparse(path, events=("end",)):
        if elem.tag.split("}")[-1] != "prescription":
            continue

        cod_atc = _clean_text(elem.findtext(".//{*}cod_atc"))
        if not cod_atc:
            elem.clear()
            continue

        perfil = perfiles.get(cod_atc)
        if perfil is None:
            perfil = {
                "cod_atc": cod_atc,
                "teratogenia": None,
                "alerta_conduccion": False,
                "triangulo_negro": False,
                "psicotropo": False,
                "estupefaciente": False,
                "biomarcadores_set": {},
                "url_fictec": None,
                "url_prosp": None,
                "_url_fictec_rank": 0,
                "_url_prosp_rank": 0,
                "des_nomco_ejemplo": None,
                "_nomco_rank": 0,
            }
            perfiles[cod_atc] = perfil

        perfil["alerta_conduccion"] = bool(perfil["alerta_conduccion"]) or _flag(
            elem, "sw_afecta_conduccion"
        )
        perfil["triangulo_negro"] = bool(perfil["triangulo_negro"]) or _flag(
            elem, "sw_triangulo_negro"
        )
        perfil["psicotropo"] = bool(perfil["psicotropo"]) or _flag(elem, "sw_psicotropo")
        perfil["estupefaciente"] = bool(perfil["estupefaciente"]) or _flag(
            elem, "sw_estupefaciente"
        )

        sit_reg = _clean_text(elem.findtext("{*}cod_sitreg"))
        sw_com = _flag(elem, "sw_comercializado")
        url_rank = 2 if (sit_reg == "1" and sw_com) else (1 if sit_reg == "1" else 0)

        if perfil["teratogenia"] is None:
            perfil["teratogenia"] = _clean_text(elem.findtext(".//{*}teratogenia"))
        if url_rank > 0:
            ft_url = _valid_url(elem.findtext("{*}url_fictec"))
            pr_url = _valid_url(elem.findtext("{*}url_prosp"))
            nomco = _clean_text(elem.findtext("{*}des_nomco"))
            if ft_url and url_rank > int(perfil["_url_fictec_rank"]):  # type: ignore[arg-type]
                perfil["url_fictec"] = ft_url
                perfil["_url_fictec_rank"] = url_rank
            if pr_url and url_rank > int(perfil["_url_prosp_rank"]):  # type: ignore[arg-type]
                perfil["url_prosp"] = pr_url
                perfil["_url_prosp_rank"] = url_rank
            if nomco and url_rank > int(perfil["_nomco_rank"]):  # type: ignore[arg-type]
                perfil["des_nomco_ejemplo"] = nomco
                perfil["_nomco_rank"] = url_rank
        if perfil["des_nomco_ejemplo"] is None:
            perfil["des_nomco_ejemplo"] = _clean_text(elem.findtext("{*}des_nomco"))

        bm_text = _extract_biomarcadores(elem)
        if bm_text:
            bm_dict: dict[str, None] = perfil["biomarcadores_set"]  # type: ignore[assignment]
            for part in bm_text.split(" | "):
                bm_dict.setdefault(part, None)

        for it in elem.findall(".//{*}interacciones_atc"):
            a2 = _clean_text(it.findtext("{*}atc_interaccion"))
            if a2:
                interacciones.add(
                    (
                        cod_atc,
                        a2,
                        _clean_text(it.findtext("{*}descripcion_atc_interaccion")),
                        _clean_text(it.findtext("{*}efecto_interaccion")),
                        _clean_text(it.findtext("{*}recomendacion_interaccion")),
                    )
                )

        for dp in elem.findall(".//{*}duplicidades"):
            a2 = _clean_text(dp.findtext("{*}atc_duplicidad"))
            if a2:
                duplicidades.add(
                    (
                        cod_atc,
                        a2,
                        _clean_text(dp.findtext("{*}descripcion_atc_duplicidad")),
                        _clean_text(dp.findtext("{*}efecto_duplicidad")),
                        _clean_text(dp.findtext("{*}recomendacion_duplicidad")),
                    )
                )

        for ger in elem.findall(".//{*}desaconsejados_geriatria"):
            alerta = _clean_text(ger.findtext("{*}alerta_geriatria"))
            riesgo = _clean_text(ger.findtext("{*}riesgo_pacience_geriatria"))
            recom = _clean_text(ger.findtext("{*}recomendacion_geriatria"))
            if alerta or riesgo or recom:
                geriatria.add((cod_atc, alerta, riesgo, recom))

        elem.clear()

    perfil_rows = []
    for entry in perfiles.values():
        entry.pop("_url_fictec_rank", None)
        entry.pop("_url_prosp_rank", None)
        entry.pop("_nomco_rank", None)
        bm_dict = entry.pop("biomarcadores_set")  # type: ignore[assignment]
        entry["biomarcadores"] = " | ".join(bm_dict) if bm_dict else pd.NA
        perfil_rows.append(entry)

    df_perfil = pd.DataFrame(perfil_rows).sort_values("cod_atc").reset_index(drop=True)
    for col in ("cod_atc", "teratogenia", "biomarcadores", "url_fictec", "url_prosp", "des_nomco_ejemplo"):
        df_perfil[col] = df_perfil[col].astype("string")

    df_inter = _to_sorted_string_df(
        interacciones,
        [
            "cod_atc",
            "atc_interaccion",
            "descripcion_atc_interaccion",
            "efecto_interaccion",
            "recomendacion_interaccion",
        ],
    )
    df_dup = _to_sorted_string_df(
        duplicidades,
        [
            "cod_atc",
            "atc_duplicidad",
            "descripcion_atc_duplicidad",
            "efecto_duplicidad",
            "recomendacion_duplicidad",
        ],
    )
    df_ger = _to_sorted_string_df(
        geriatria,
        [
            "cod_atc",
            "alerta_geriatria",
            "riesgo_geriatria",
            "recomendacion_geriatria",
        ],
    )

    return {
        "cima_atc_perfil": df_perfil,
        "cima_interacciones": df_inter,
        "cima_duplicidades": df_dup,
        "cima_geriatria": df_ger,
    }


def run_cima_silver(xml_path: Path | None = None) -> dict[str, pd.DataFrame]:
    """Parse CIMA Prescripcion.xml and persist Silver Parquet tables."""
    SILVER_DIR.mkdir(parents=True, exist_ok=True)
    tables = parse_cima_prescripcion(xml_path=xml_path)
    for name, table in tables.items():
        table.to_parquet(SILVER_DIR / f"{name}.parquet", index=False)
    return tables


if __name__ == "__main__":
    out = run_cima_silver()
    for name, table in out.items():
        print(f"Silver {name}: {table.shape}")
