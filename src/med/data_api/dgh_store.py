"""Persistent SQLite transactional store for DGH orders, audit log, and pharmacy inventory.

Designed as a minimal repository layer behind med-data-api so Postgres can replace
SQLite later without changing the AI or web services.
"""

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from med.config import BASE_DIR

DEFAULT_DGH_DB_PATH = Path(os.getenv("DGH_DB_PATH", str(BASE_DIR / "data" / "dgh.sqlite3")))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DghStore:
    """Thread-safe SQLite repository for signed DGH orders, audit trail, and stock."""

    def __init__(self, db_path: Path | str = DEFAULT_DGH_DB_PATH) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS dgh_ordenes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paciente TEXT NOT NULL,
                    documento TEXT,
                    servicio TEXT NOT NULL,
                    medico TEXT NOT NULL,
                    nivel TEXT NOT NULL,
                    requiere_justificacion INTEGER NOT NULL,
                    justificacion TEXT,
                    cums_json TEXT NOT NULL,
                    items_json TEXT NOT NULL,
                    prefer_dci INTEGER NOT NULL DEFAULT 1,
                    num_alertas INTEGER NOT NULL DEFAULT 0,
                    criticas INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dgh_auditoria (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    evento TEXT NOT NULL,
                    orden_id INTEGER,
                    detalle TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dgh_inventario (
                    cum_norm TEXT PRIMARY KEY,
                    producto TEXT NOT NULL,
                    principioactivo TEXT,
                    atc TEXT,
                    stock INTEGER NOT NULL DEFAULT 0,
                    lote TEXT,
                    fecha_vencimiento TEXT,
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def save_order(
        self,
        *,
        paciente: str,
        documento: str = "",
        servicio: str,
        medico: str,
        cums: list[str],
        items: list[dict[str, object]],
        nivel: str,
        requiere_justificacion: bool,
        justificacion: str = "",
        prefer_dci: bool = True,
        num_alertas: int = 0,
        criticas: int = 0,
    ) -> dict[str, object]:
        """Persist a signed DGH order, enforcing clinical justification for critical alerts."""
        clean_just = str(justificacion or "").strip()
        if not cums:
            raise ValueError("La orden debe contener al menos un medicamento.")
        if requiere_justificacion and not clean_just:
            raise ValueError(
                "Se requiere justificación clínica obligatoria para firmar una orden con alertas críticas."
            )

        now = _utc_now()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO dgh_ordenes (
                    paciente, documento, servicio, medico, nivel,
                    requiere_justificacion, justificacion, cums_json, items_json,
                    prefer_dci, num_alertas, criticas, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(paciente or "Sin nombre").strip(),
                    str(documento or "").strip(),
                    str(servicio or "Sin servicio").strip(),
                    str(medico or "Sin especificar").strip(),
                    str(nivel),
                    1 if requiere_justificacion else 0,
                    clean_just,
                    json.dumps(cums, ensure_ascii=False),
                    json.dumps(items, ensure_ascii=False),
                    1 if prefer_dci else 0,
                    int(num_alertas),
                    int(criticas),
                    now,
                ),
            )
            orden_id = int(cur.lastrowid)
            evento = "ORDEN_FIRMADA_CON_JUSTIFICACION" if requiere_justificacion else "ORDEN_FIRMADA"
            detalle = (
                f"Orden #{orden_id} · {servicio} · {paciente} [{nivel}] "
                f"({len(cums)} medicamento(s), {criticas} alerta(s) crítica(s))"
            )
            self._conn.execute(
                """
                INSERT INTO dgh_auditoria (evento, orden_id, detalle, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (evento, orden_id, detalle, now),
            )
            self._conn.commit()

        return {
            "id": orden_id,
            "paciente": str(paciente or "Sin nombre").strip(),
            "documento": str(documento or "").strip(),
            "servicio": str(servicio or "Sin servicio").strip(),
            "medico": str(medico or "Sin especificar").strip(),
            "nivel": str(nivel),
            "requiere_justificacion": bool(requiere_justificacion),
            "justificacion": clean_just,
            "cums": cums,
            "items": items,
            "prefer_dci": bool(prefer_dci),
            "num_alertas": int(num_alertas),
            "criticas": int(criticas),
            "created_at": now,
        }

    def list_orders(self, limit: int = 50) -> list[dict[str, object]]:
        """Return recent signed DGH orders newest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM dgh_ordenes ORDER BY id DESC LIMIT ?",
                (max(1, min(int(limit), 200)),),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "paciente": r["paciente"],
                "documento": r["documento"],
                "servicio": r["servicio"],
                "medico": r["medico"],
                "nivel": r["nivel"],
                "requiere_justificacion": bool(r["requiere_justificacion"]),
                "justificacion": r["justificacion"] or "",
                "cums": json.loads(r["cums_json"]),
                "items": json.loads(r["items_json"]),
                "prefer_dci": bool(r["prefer_dci"]),
                "num_alertas": int(r["num_alertas"]),
                "criticas": int(r["criticas"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def list_audit(self, limit: int = 50) -> list[dict[str, object]]:
        """Return recent DGH audit log entries newest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM dgh_auditoria ORDER BY id DESC LIMIT ?",
                (max(1, min(int(limit), 200)),),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "evento": r["evento"],
                "orden_id": r["orden_id"],
                "detalle": r["detalle"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def upsert_inventory_item(
        self,
        *,
        cum_norm: str,
        producto: str,
        principioactivo: str = "",
        atc: str = "",
        stock: int = 0,
        lote: str = "",
        fecha_vencimiento: str = "",
    ) -> dict[str, object]:
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO dgh_inventario (
                    cum_norm, producto, principioactivo, atc, stock, lote, fecha_vencimiento, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cum_norm) DO UPDATE SET
                    producto=excluded.producto,
                    principioactivo=excluded.principioactivo,
                    atc=excluded.atc,
                    stock=excluded.stock,
                    lote=excluded.lote,
                    fecha_vencimiento=excluded.fecha_vencimiento,
                    updated_at=excluded.updated_at
                """,
                (cum_norm, producto, principioactivo, atc, int(stock), lote, fecha_vencimiento, now),
            )
            self._conn.commit()
        return {
            "cum_norm": cum_norm,
            "producto": producto,
            "principioactivo": principioactivo,
            "atc": atc,
            "stock": int(stock),
            "lote": lote,
            "fecha_vencimiento": fecha_vencimiento,
            "updated_at": now,
        }

    def get_inventory(self, query: str | None = None, limit: int = 50) -> list[dict[str, object]]:
        """Query simulated DGH pharmacy stock by CUM, product, active ingredient, or ATC."""
        lim = max(1, min(int(limit), 200))
        with self._lock:
            if query and query.strip():
                pattern = f"%{query.strip().upper()}%"
                rows = self._conn.execute(
                    """
                    SELECT * FROM dgh_inventario
                    WHERE UPPER(cum_norm) LIKE ?
                       OR UPPER(producto) LIKE ?
                       OR UPPER(COALESCE(principioactivo, '')) LIKE ?
                       OR UPPER(COALESCE(atc, '')) LIKE ?
                    ORDER BY producto ASC
                    LIMIT ?
                    """,
                    (pattern, pattern, pattern, pattern, lim),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM dgh_inventario ORDER BY producto ASC LIMIT ?",
                    (lim,),
                ).fetchall()
        return [dict(r) for r in rows]

    def seed_inventory_if_empty(self, maestro_df, sample_size: int = 50) -> int:
        """Seed a deterministic sample of dispensable medications when stock table is empty."""
        with self._lock:
            count = int(self._conn.execute("SELECT COUNT(*) FROM dgh_inventario").fetchone()[0])
        if count > 0:
            return 0
        disp = maestro_df[
            (maestro_df["estadoregistro"] == "Vigente")
            & (maestro_df["estadocum"].astype(str) == "Activo")
            & (~maestro_df["muestramedica"].fillna(False).astype(bool))
        ].drop_duplicates(subset=["atc"]).head(sample_size)
        inserted = 0
        for idx, (_, row) in enumerate(disp.iterrows(), start=1):
            cum_norm = f"{str(row['expedientecum']).replace('.', '').strip()}-{str(row['consecutivocum']).replace('.', '').strip()}"
            self.upsert_inventory_item(
                cum_norm=cum_norm,
                producto=str(row["producto"]),
                principioactivo=str(row["principioactivo_norm"] or ""),
                atc=str(row["atc"] or ""),
                stock=100 + (idx * 7) % 400,
                lote=f"LOT-{2026}{idx:03d}",
                fecha_vencimiento="2028-12-31",
            )
            inserted += 1
        return inserted

    def close(self) -> None:
        with self._lock:
            self._conn.close()
