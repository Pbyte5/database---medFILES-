# Contexto del proyecto `med`

## 1. Objetivo
Pipeline ETL en arquitectura **Medallion (`Bronze → Silver → Gold`)** sobre el catálogo de medicamentos del **INVIMA (Datos Abiertos Colombia)**, enriquecido con **openFDA (`drug-label`)** y **CIMA (AEMPS)** como respaldo en español.
El objetivo final incluye:
1. Integración simulada con **Dinámica Gerencial Hospitalaria (DGH)** usando `CUM` (`expedientecum` + `consecutivocum`) e `IUM`.
2. Interfaz de usuario + **MedGemma** (RAG sobre capa Gold) para explicar tratamientos a pacientes, detectar duplicidades/interacciones y apoyar auditoría en farmacia.

## 2. Entorno y restricciones técnicas
- **Python / Gestor:** Python `>=3.12` con `uv` (`pyproject.toml`, `pandas>=3.1.2`, `pyarrow>=26.0.1`).
- **Hardware local:** 15 GiB RAM, sin GPU NVIDIA. Para pruebas locales con Ollama usar modelos `<=4B` (`gemma3:1b`, `gemma3:4b`, `medgemma:4b`); modelos `27B` solo en nube.
- **Git:** Rama `main` conectada a `origin/main` (commit inicial `f6085a5`).
- **`.gitignore`:** Ignora `data/bronze/` (~8.5 GB crudos) y `data/silver/openfda_drug_label.parquet` (418 MB). Los Parquet del INVIMA en `silver` (30 MB) y `gold` (14 MB) sí están en el repositorio.

## 3. Estado actual implementado
- `src/med/config.py`: define `BASE_DIR`, `BRONZE_DIR`, `SILVER_DIR`, `GOLD_DIR`.
- `src/med/bronze/bronze_ingest.py`: `load_bronze()` lee `renovacion.csv`, `vencidos.csv`, `vigentes.csv`, `otros_estados.csv` con `dtype=str`, normaliza encabezados (`IUM` → `ium`), añade `fuente_archivo` y lee `venta_libre.csv` (3 columnas, multilínea).
- `src/med/silver/silver_transform.py`: `run_silver()` limpia textos/saltos de línea, convierte `cantidad` (`,` → `.` a `float`), `muestramedica` (`bool`), fechas mixtas + `sin_vencimiento` (año `3000`), crea `principioactivo_norm` y guarda:
  - `data/silver/invima_medicamentos.parquet` (`427,645` filas × `32` cols)
  - `data/silver/venta_libre.parquet` (`995` filas × `4` cols)
- `src/med/silver/openfda_transform.py`: `convert_openfda_to_parquet()` convierte los 14 JSON de openFDA (`8.3 GB`) a `data/silver/openfda_drug_label.parquet` (`265,535` filas, ZSTD, `418 MB`; `84,916` tienen `substance_name` y `63,994` tienen `rxcui`; **no** trae `atc` directo).
- `src/med/silver/cima_transform.py`: `run_cima_silver()` parsea `Prescripcion.xml` de CIMA (`195 MB`) a `data/silver/cima_atc_perfil.parquet` (`2,308` × `10`), `cima_interacciones.parquet` (`2,863` × `5`), `cima_duplicidades.parquet` (`1,697` × `5`) y `cima_geriatria.parquet` (`1,024` × `4`).
- `src/med/silver/rxnav_map.py`: `fetch_rxnav_map()` cachea el puente `ATC → rxcui / rxnorm_name / unii` en `data/silver/rxnav_atc_map.parquet` (`2,517` × `5`, `1,764` con `rxcui`).
- `src/med/gold/gold_build.py` + `src/med/gold/clinical_build.py`: `run_gold()` genera:
  - `data/gold/medicamentos_maestro.parquet` (`163,756` × `51`, 1 fila por presentación con composición, roles, `es_venta_libre` y flags clínicos de CIMA/openFDA)
  - `data/gold/medicamentos_composicion.parquet` (`246,358` × `18`, 1 fila por principio activo + dosis por presentación)
  - `data/gold/atc_ficha_clinica.parquet` (`1,750` × `34`, ficha clínica unificada CIMA + openFDA por `atc`)
  - `data/gold/atc_interacciones.parquet` (`2,274` × `6`, interacciones ATC ↔ ATC en español de CIMA)
  - `data/gold/atc_duplicidades.parquet` (`1,315` × `5`, duplicidades terapéuticas de CIMA)
  - `data/gold/atc_geriatria.parquet` (`843` × `4`, alertas geriátricas de CIMA)
  - `data/gold/resumen_atc.parquet` (`6,912` × `4`)
  - `data/gold/resumen_estados.parquet` (`28` × `3`)
- `src/med/__init__.py`: `main()` ejecuta `Bronze → Silver (INVIMA + CIMA) → Gold` offline con `uv run med`.
- `notebooks/Untitled-1.ipynb`: consultas exploratorias sobre las tablas Gold.

## 4. Próximos pasos pendientes
1. **Cruce externo (`ATC`):** mapear `atc` únicos vigentes de INVIMA → `rxcui`/`unii` vía **RxNav/RxClass** para cruzar con `openfda_drug_label.parquet`, y usar **CIMA** (`https://cima.aemps.es/cima/rest/medicamentos?atc={ATC}`) para medicamentos no cubiertos por FDA (ej. dipirona, ambroxol, butilhioscina).
2. **Optimizar openFDA (opcional):** filtrar `openfda_drug_label.parquet` solo a registros con códigos o que crucen con INVIMA si se desea subirlo a Git (<100 MB).
3. **Simulación DGH:** crear BD simulada (SQLite/DuckDB) con maestro de farmacia (`CUM`, `IUM`, stock, lotes) cruzada con `medicamentos_maestro.parquet`.
4. **Capa IA + UI:** crear `src/med/ai/` (RAG sobre Gold con MedGemma) y la interfaz para explicar tratamientos.
