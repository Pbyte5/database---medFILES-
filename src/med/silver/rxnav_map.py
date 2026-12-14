import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from med.config import SILVER_DIR

RXNAV_BASE = "https://rxnav.nlm.nih.gov/REST"
VALID_ATC_RE = re.compile(r"^[A-Za-z0-9]{1,7}$")


def _get_json(url: str, retries: int = 3) -> dict:
    """Fetch JSON from RxNav REST API with simple exponential backoff."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return {}
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(0.5 * (2**attempt))
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt < retries - 1:
                time.sleep(0.5 * (2**attempt))
                continue
            raise
    return {}


def _fetch_rxcuis_for_atc(atc: str) -> tuple[str, list[str]]:
    """Query RxNav for RxCUI identifiers associated with an ATC code."""
    if not VALID_ATC_RE.match(atc):
        return atc, []
    encoded = urllib.parse.quote(atc, safe="")
    payload = _get_json(f"{RXNAV_BASE}/rxcui.json?idtype=ATC&id={encoded}")
    ids = payload.get("idGroup", {}).get("rxnormId") or []
    return atc, [str(x) for x in ids]


def _fetch_rxcui_metadata(rxcui: str) -> tuple[str, dict[str, str | None]]:
    """Fetch RxNorm ingredient name, term type, and UNII code for a single RxCUI."""
    props_payload = _get_json(f"{RXNAV_BASE}/rxcui/{rxcui}/properties.json")
    props = props_payload.get("properties") or {}

    unii_payload = _get_json(f"{RXNAV_BASE}/rxcui/{rxcui}/property.json?propName=UNII_CODE")
    concepts = unii_payload.get("propConceptGroup", {}).get("propConcept") or []
    unii = concepts[0].get("propValue") if concepts else None

    return rxcui, {
        "rxnorm_name": props.get("name"),
        "rxnorm_tty": props.get("tty"),
        "unii": unii,
    }


def fetch_rxnav_map(
    atcs: list[str],
    output_path: Path = SILVER_DIR / "rxnav_atc_map.parquet",
    max_workers: int = 8,
) -> pd.DataFrame:
    """Fetch and cache ATC -> RxCUI / RxNorm name / UNII mappings from NIH RxNav."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    unique_atcs = sorted({str(a).strip() for a in atcs if a and pd.notna(a)})

    cached_df = pd.DataFrame(
        columns=["atc", "rxcui", "rxnorm_name", "rxnorm_tty", "unii"]
    ).astype("string")
    cached_atcs: set[str] = set()
    if output_path.exists():
        cached_df = pd.read_parquet(output_path)
        cached_atcs = set(cached_df["atc"].dropna().unique())

    missing_atcs = [a for a in unique_atcs if a not in cached_atcs]
    if not missing_atcs:
        return cached_df

    print(f"Consultando RxNav para {len(missing_atcs)} códigos ATC...")
    atc_to_rxcuis: dict[str, list[str]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_fetch_rxcuis_for_atc, atc): atc for atc in missing_atcs}
        for done_idx, future in enumerate(as_completed(futures), start=1):
            atc, rxcuis = future.result()
            atc_to_rxcuis[atc] = rxcuis
            if done_idx % 500 == 0 or done_idx == len(missing_atcs):
                print(f"  ATC -> RxCUI: {done_idx}/{len(missing_atcs)}")

    unique_rxcuis = sorted({r for ids in atc_to_rxcuis.values() for r in ids})
    print(f"Consultando metadatos RxNorm/UNII para {len(unique_rxcuis)} RxCUI únicos...")
    rxcui_meta: dict[str, dict[str, str | None]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_fetch_rxcui_metadata, r): r for r in unique_rxcuis}
        for done_idx, future in enumerate(as_completed(futures), start=1):
            rxcui, meta = future.result()
            rxcui_meta[rxcui] = meta
            if done_idx % 500 == 0 or done_idx == len(unique_rxcuis):
                print(f"  RxCUI metadata: {done_idx}/{len(unique_rxcuis)}")

    new_rows = []
    for atc in missing_atcs:
        ids = atc_to_rxcuis.get(atc) or []
        if not ids:
            new_rows.append(
                {
                    "atc": atc,
                    "rxcui": pd.NA,
                    "rxnorm_name": pd.NA,
                    "rxnorm_tty": pd.NA,
                    "unii": pd.NA,
                }
            )
            continue
        for rxcui in ids:
            meta = rxcui_meta.get(rxcui, {})
            new_rows.append(
                {
                    "atc": atc,
                    "rxcui": rxcui,
                    "rxnorm_name": meta.get("rxnorm_name") or pd.NA,
                    "rxnorm_tty": meta.get("rxnorm_tty") or pd.NA,
                    "unii": meta.get("unii") or pd.NA,
                }
            )

    new_df = pd.DataFrame(new_rows).astype("string")
    combined = (
        pd.concat([cached_df, new_df], ignore_index=True)
        .drop_duplicates()
        .sort_values(["atc", "rxcui"], na_position="last")
        .reset_index(drop=True)
    )
    combined.to_parquet(output_path, index=False)
    return combined


def load_rxnav_map(output_path: Path = SILVER_DIR / "rxnav_atc_map.parquet") -> pd.DataFrame:
    """Load cached RxNav ATC mapping from Silver, or return an empty DataFrame."""
    if not output_path.exists():
        return pd.DataFrame(
            columns=["atc", "rxcui", "rxnorm_name", "rxnorm_tty", "unii"]
        ).astype("string")
    return pd.read_parquet(output_path)


if __name__ == "__main__":
    invima = pd.read_parquet(SILVER_DIR / "invima_medicamentos.parquet", columns=["atc"])
    df = fetch_rxnav_map(invima["atc"].dropna().unique().tolist())
    mapped = df["rxcui"].notna().sum()
    print(f"RxNav cache guardado: {df.shape}, filas con RxCUI: {mapped}")
