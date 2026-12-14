import gc
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from med.config import BRONZE_DIR, SILVER_DIR

OPENFDA_LIST_FIELDS = [
    "rxcui",
    "unii",
    "substance_name",
    "generic_name",
    "brand_name",
    "route",
    "pharm_class_epc",
    "pharm_class_moa",
    "product_ndc",
    "application_number",
]

LABEL_TEXT_FIELDS = [
    "active_ingredient",
    "indications_and_usage",
    "dosage_and_administration",
    "contraindications",
    "warnings",
    "boxed_warning",
    "drug_interactions",
    "adverse_reactions",
    "pregnancy",
    "nursing_mothers",
    "geriatric_use",
    "pediatric_use",
    "overdosage",
    "use_in_specific_populations",
]

SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("set_id", pa.string()),
        ("effective_time", pa.string()),
        *[(field, pa.list_(pa.string())) for field in OPENFDA_LIST_FIELDS],
        *[(field, pa.string()) for field in LABEL_TEXT_FIELDS],
    ]
)


def _join_text(value: object) -> str | None:
    if not value:
        return None
    if isinstance(value, list):
        cleaned = [str(item).strip() for item in value if item]
        return "\n".join(cleaned) if cleaned else None
    return str(value).strip() or None


def _extract_batch(records: list[dict]) -> pa.Table:
    columns: dict[str, list] = {name: [] for name in SCHEMA.names}

    for rec in records:
        columns["id"].append(rec.get("id"))
        columns["set_id"].append(rec.get("set_id"))
        columns["effective_time"].append(rec.get("effective_time"))

        openfda = rec.get("openfda") or {}
        for field in OPENFDA_LIST_FIELDS:
            val = openfda.get(field)
            columns[field].append([str(x) for x in val] if val else None)

        for field in LABEL_TEXT_FIELDS:
            columns[field].append(_join_text(rec.get(field)))

    return pa.table(columns, schema=SCHEMA)


def convert_openfda_to_parquet(
    bronze_dir: Path = BRONZE_DIR,
    output_path: Path = SILVER_DIR / "openfda_drug_label.parquet",
) -> Path:
    """Stream all openFDA drug-label JSON partitions into a single ZSTD Parquet file."""
    json_files = sorted(bronze_dir.glob("drug-label-*.json"))
    if not json_files:
        raise FileNotFoundError(f"No se encontraron archivos drug-label-*.json en {bronze_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_rows = 0

    with pq.ParquetWriter(output_path, SCHEMA, compression="zstd") as writer:
        for idx, path in enumerate(json_files, start=1):
            with path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)

            results = payload.get("results", [])
            table = _extract_batch(results)
            writer.write_table(table)
            total_rows += len(results)
            print(f"[{idx}/{len(json_files)}] {path.name}: {len(results)} registros")

            del payload, results, table
            gc.collect()

    print(f"Completado: {total_rows} registros guardados en {output_path}")
    return output_path


if __name__ == "__main__":
    convert_openfda_to_parquet()
