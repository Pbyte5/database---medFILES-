"""Standalone HTTP server exposing Gold clinical data and deterministic safety rules."""

import argparse
import json
import os
import urllib.parse
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from med.data_api.dgh_store import DEFAULT_DGH_DB_PATH, DghStore
from med.data_api.retriever import GoldClinicalRetriever
from med.config import GOLD_DIR
from med.contracts import (
    PatientContext,
    build_citations_from_analysis,
    build_dgh_notifications,
)


def _parse_cums(raw_cums: list[str]) -> list[tuple[str, str]]:
    """Convert ['exp-cons', ...] strings into deduplicated (exp, cons) tuples."""
    parsed: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in raw_cums:
        s = str(item).strip()
        if "-" not in s:
            continue
        exp, cons = s.rsplit("-", 1)
        pair = (exp.strip(), cons.strip())
        if pair not in seen:
            seen.add(pair)
            parsed.append(pair)
    return parsed


def _row_to_drug_dict(row) -> dict[str, object]:
    """Serialize a DataFrame row from extract_drugs_from_message into JSON primitives."""
    return {
        "expedientecum": str(row["expedientecum"]),
        "consecutivocum": str(row["consecutivocum"]),
        "cum": f"{row['expedientecum']}-{row['consecutivocum']}",
        "producto": str(row["producto"]) if row["producto"] is not None else "",
        "principioactivo_norm": (
            str(row["principioactivo_norm"]) if row["principioactivo_norm"] is not None else ""
        ),
        "atc": str(row["atc"]) if row["atc"] is not None else "",
        "formafarmaceutica": (
            str(row["formafarmaceutica"]) if row["formafarmaceutica"] is not None else ""
        ),
        "viaadministracion": (
            str(row["viaadministracion"]) if row["viaadministracion"] is not None else ""
        ),
        "registrosanitario": (
            str(row["registrosanitario"]) if row["registrosanitario"] is not None else ""
        ),
        "composicion_detalle": (
            str(row["composicion_detalle"]) if row["composicion_detalle"] is not None else ""
        ),
    }


def make_data_handler(
    retriever: GoldClinicalRetriever,
    api_key: str | None = None,
    dgh_store: DghStore | None = None,
):
    """Create a versioned REST handler serving Gold clinical data and persistent DGH state."""
    store = dgh_store or DghStore(":memory:")

    class DataApiHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, payload: object, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _authorized(self) -> bool:
            if not api_key:
                return True
            provided = self.headers.get("X-API-Key", "")
            return provided == api_key

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(
                    {
                        "status": "ok",
                        "service": "med-data-api",
                        "maestro_rows": int(len(retriever.maestro)),
                        "vigente_rows": int(len(retriever._vigente)),
                        "ficha_atcs": int(len(retriever.ficha)),
                        "dci_entries": int(len(retriever._dci_catalog)),
                    }
                )
                return

            if not self._authorized():
                self._send_json({"error": "No autorizado"}, status=HTTPStatus.UNAUTHORIZED)
                return

            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/v1/search":
                q = qs.get("q", [""])[0]
                limit = int(qs.get("limit", ["12"])[0])
                self._send_json({"results": retriever.search_vigente(q, limit=limit)})
                return

            if parsed.path == "/v1/principios":
                q = qs.get("q", [""])[0]
                limit = int(qs.get("limit", ["12"])[0])
                self._send_json({"results": retriever.search_principios(q, limit=limit)})
                return

            if parsed.path == "/v1/presentaciones":
                atc = qs.get("atc", [""])[0]
                principio = qs.get("principio", [""])[0] or None
                limit = int(qs.get("limit", ["40"])[0])
                self._send_json(
                    {
                        "presentations": retriever.get_presentaciones(
                            atc, principioactivo=principio, limit=limit
                        )
                    }
                )
                return

            if parsed.path == "/v1/ficha":
                atc = qs.get("atc", [""])[0]
                detail = retriever.get_ficha_detail(atc)
                if detail is None:
                    self._send_json({"error": "Ficha no encontrada"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"ficha": detail})
                return

            if parsed.path == "/v1/dgh/ordenes":
                limit = int(qs.get("limit", ["50"])[0])
                self._send_json({"ordenes": store.list_orders(limit=limit)})
                return

            if parsed.path == "/v1/dgh/auditoria":
                limit = int(qs.get("limit", ["50"])[0])
                self._send_json({"auditoria": store.list_audit(limit=limit)})
                return

            if parsed.path == "/v1/dgh/inventario":
                q = qs.get("q", [""])[0] or None
                limit = int(qs.get("limit", ["50"])[0])
                self._send_json({"inventario": store.get_inventory(query=q, limit=limit)})
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._authorized():
                self._send_json({"error": "No autorizado"}, status=HTTPStatus.UNAUTHORIZED)
                return

            parsed = urllib.parse.urlparse(self.path)
            try:
                data = self._read_json_body()
            except (json.JSONDecodeError, ValueError):
                self._send_json({"error": "JSON inválido"}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/v1/extract":
                message = str(data.get("message") or "")
                rows = retriever.extract_drugs_from_message(message)
                self._send_json({"drugs": [_row_to_drug_dict(r) for r in rows]})
                return

            if parsed.path == "/v1/unknown-terms":
                message = str(data.get("message") or "")
                known_meds = data.get("known_meds") or []
                self._send_json(
                    {
                        "unknown_terms": retriever.find_unknown_drug_terms(
                            message, known_meds=known_meds
                        )
                    }
                )
                return

            if parsed.path == "/v1/suggest":
                term = str(data.get("term") or "")
                limit = int(data.get("limit", 3))
                self._send_json(
                    {"suggestions": retriever.suggest_similar_principios(term, limit=limit)}
                )
                return

            if parsed.path == "/v1/analyze":
                patient = PatientContext.from_dict(data.get("patient"))
                cums = _parse_cums(data.get("cums") or [])
                prefer_dci = bool(data.get("prefer_dci", False))
                analysis = retriever.analyze_prescription(
                    cums, patient=patient, prefer_dci=prefer_dci
                )
                citations = build_citations_from_analysis(analysis)
                self._send_json({"analysis": asdict(analysis), "citations": citations})
                return

            if parsed.path == "/v1/dgh/validar-orden":
                patient = PatientContext.from_dict(data.get("patient"))
                cums = _parse_cums(data.get("cums") or [])
                prefer_dci = bool(data.get("prefer_dci", False))
                analysis = retriever.analyze_prescription(
                    cums, patient=patient, prefer_dci=prefer_dci
                )
                citations = build_citations_from_analysis(analysis)
                dgh_alert = build_dgh_notifications(analysis)
                self._send_json(
                    {
                        **dgh_alert,
                        "analysis": asdict(analysis),
                        "sources": analysis.fuentes,
                        "citations": citations,
                    }
                )
                return

            if parsed.path == "/v1/dgh/ordenes":
                patient = PatientContext.from_dict(data.get("patient"))
                cums_pairs = _parse_cums(data.get("cums") or [])
                prefer_dci = bool(data.get("prefer_dci", True))
                analysis = retriever.analyze_prescription(
                    cums_pairs, patient=patient, prefer_dci=prefer_dci
                )
                dgh_alert = build_dgh_notifications(analysis)
                try:
                    saved = store.save_order(
                        paciente=str(data.get("paciente") or "Sin nombre"),
                        documento=str(data.get("documento") or ""),
                        servicio=str(data.get("servicio") or "Urgencias"),
                        medico=str(data.get("medico") or "Sin especificar"),
                        cums=[f"{e}-{c}" for e, c in cums_pairs],
                        items=[
                            {
                                "cum": m["cum"],
                                "atc": m["atc"],
                                "label": m.get("label") or m["producto"],
                                "principioactivo": m.get("principioactivo") or "",
                            }
                            for m in analysis.medicamentos
                        ],
                        nivel=str(dgh_alert["nivel"]),
                        requiere_justificacion=bool(dgh_alert["requiere_justificacion"]),
                        justificacion=str(data.get("justificacion") or ""),
                        prefer_dci=prefer_dci,
                        num_alertas=int(dgh_alert["total_alertas"]),
                        criticas=int(dgh_alert["criticas"]),
                    )
                except ValueError as exc:
                    self._send_json(
                        {"error": str(exc), **dgh_alert},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                self._send_json({"orden": saved, "validacion": dgh_alert}, status=HTTPStatus.CREATED)
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return DataApiHandler


def main(argv: list[str] | None = None) -> None:
    """Start the standalone clinical database HTTP service."""
    parser = argparse.ArgumentParser(description="API independiente de base de datos clínica Gold")
    parser.add_argument("--host", default=os.getenv("DATA_API_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("DATA_API_PORT", "8001")))
    parser.add_argument("--gold-dir", type=Path, default=Path(os.getenv("GOLD_DIR", str(GOLD_DIR))))
    parser.add_argument("--dgh-db", type=Path, default=DEFAULT_DGH_DB_PATH)
    parser.add_argument("--api-key", default=os.getenv("DATA_API_KEY") or None)
    args = parser.parse_args(argv)

    print(f"Cargando tablas Gold desde {args.gold_dir} ...")
    retriever = GoldClinicalRetriever(args.gold_dir)
    dgh_store = DghStore(args.dgh_db)
    seeded = dgh_store.seed_inventory_if_empty(retriever.maestro, sample_size=50)
    print(f"Store DGH SQLite listo en {args.dgh_db} (inventario sembrado: {seeded})")
    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_data_handler(retriever, args.api_key, dgh_store=dgh_store),
    )
    print(f"Data API disponible en: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nData API detenida.")
    finally:
        server.server_close()
        dgh_store.close()


if __name__ == "__main__":
    main()
