import pandas as pd

from med.config import BRONZE_DIR

INVIMA_FILES = [
    "renovacion.csv",
    "vencidos.csv",
    "vigentes.csv",
    "otros_estados.csv",
]


def _read_csv_str(filename: str) -> pd.DataFrame:
    """Read a CSV from Bronze as raw strings with normalized lowercase column names."""
    path = BRONZE_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo: {path}")

    df = pd.read_csv(path, dtype=str)
    df.columns = df.columns.str.lower()
    return df


def load_bronze() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and concatenate the 4 main INVIMA datasets plus the OTC (venta_libre) dataset."""
    invima_frames = []
    expected_cols: list[str] | None = None

    for filename in INVIMA_FILES:
        df = _read_csv_str(filename)
        cols = list(df.columns)
        if expected_cols is None:
            expected_cols = cols
        elif cols != expected_cols:
            raise ValueError(f"Esquema distinto en {filename}: {cols}")
        df["fuente_archivo"] = filename
        invima_frames.append(df)

    df_invima = pd.concat(invima_frames, ignore_index=True)
    df_venta_libre = _read_csv_str("venta_libre.csv")
    return df_invima, df_venta_libre


if __name__ == "__main__":
    invima_df, venta_libre_df = load_bronze()
    print(f"Bronze INVIMA: {invima_df.shape}, Venta libre: {venta_libre_df.shape}")
