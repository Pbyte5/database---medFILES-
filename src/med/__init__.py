from med.bronze.bronze_ingest import load_bronze
from med.gold.gold_build import run_gold
from med.silver.silver_transform import run_silver


def main() -> None:
    """Run the Bronze -> Silver -> Gold ETL pipeline."""
    print("1/3 Cargando capa Bronze...")
    df_invima, df_venta_libre = load_bronze()
    print(f"    INVIMA crudo: {df_invima.shape}, venta_libre: {df_venta_libre.shape}")

    print("2/3 Transformando capa Silver...")
    invima_clean, venta_libre_clean = run_silver(df_invima, df_venta_libre)
    print(f"    INVIMA limpio: {invima_clean.shape}, venta_libre: {venta_libre_clean.shape}")

    print("3/3 Construyendo capa Gold...")
    gold_tables = run_gold(invima_clean, venta_libre_clean)
    for name, table in gold_tables.items():
        print(f"    Gold {name}: {table.shape}")

    print("ETL completado.")
