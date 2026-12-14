import argparse
import json
import os
import re
import unicodedata
import urllib.parse
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from med.ai.medgemma_client import (
    DEFAULT_CASES_PATH,
    DEFAULT_MODEL,
    OLLAMA_URL,
    sanitize_unverified_citations,
    strip_markdown,
    stream_medgemma_chat,
)
from med.contracts import (
    PatientContext,
    build_citations_from_analysis,
    build_dgh_notifications as _build_dgh_notifications,
)
from med.data_api.client import RemoteClinicalDataClient

HTML_PATH = Path(__file__).with_name("index.html")
AFFIRMATIVE_RE = re.compile(r"^(?:si|sí|ok|okay|dale|claro|yes|correcto|ese|esa|exacto)[.!\s]*$", re.I)
SUGGESTION_RE = re.compile(r"¿Quisiste decir:\s*([^?]+)\?", re.I)
GREETING_RE = re.compile(
    r"^(?:hola+|buenas?(?:\s+(?:dias|días|tardes|noches))?|saludos|hey|ayuda"
    r"|como\s+funciona\w*|cómo\s+funciona\w*|que\s+(?:haces|puedes\s+hacer)|qué\s+(?:haces|puedes\s+hacer))[.!?¡¿\s]*$",
    re.I,
)
THANKS_RE = re.compile(r"^(?:muchas\s+)?gracias[.!\s]*$", re.I)
PATIENT_STATUS_RE = re.compile(
    r"\b(?:ESTADO\s+DEL\s+PACIENTE|COMO\s+ESTA\s+EL\s+PACIENTE"
    r"|PERFIL\s+DEL\s+PACIENTE|DATOS\s+DEL\s+PACIENTE|RESUMEN\s+DEL\s+PACIENTE"
    r"|QUE\s+MEDICAMENTOS\s+TIENE|QUE\s+ALERGIAS\s+TIENE"
    r"|ANTECEDENTES\s+DEL\s+PACIENTE|PACIENTE\s+QUE\s+TAL|ORDEN\s+ACTUAL"
    r"|ESTADO\s+DE\s+LA\s+ORDEN|QUE\s+TIENE\s+EL\s+PACIENTE)\b"
)
FORM_OR_DOSE_HINT_RE = re.compile(
    r"\b[0-9.]+-\d+\b"
    r"|\b\d+(?:[.,]\d+)?\s*(?:MG|G|MCG|ML|UI|%)\b"
    r"|\b(?:100|150|200|250|300|325|400|500|600|650|800|1000)\b"
    r"|\b(?:TABLETA\w*|CAPSULA\w*|COMPRIMID\w*|GRAGEA\w*|JARABE\w*|SUSPENSION\w*"
    r"|SOLUCION\w*|GOTAS|INYECTABLE\w*|AMPOLLA\w*|VIAL|CREMA|GEL|UNGUENTO"
    r"|POMADA|PARCHE\w*|SPRAY|SUPOSITORIO\w*|OVULO\w*|ORAL|INTRAVENOS\w*"
    r"|IV|IM|INTRAMUSCULAR|SUBCUTAN\w*|TOPICA|OFTALM\w*|OTIC\w*|INHALA\w*"
    r"|NASAL|RECTAL|VAGINAL)\b",
    re.I,
)


def _strip_accents_upper(text: str) -> str:
    """Normalize text to uppercase ASCII without diacritics for grouping."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).upper().strip()


def _presentation_group_key(item: dict[str, object]) -> tuple[str, str, str, str]:
    """Collapse cosmetic coating/wording variants into clinically distinct presentations."""
    forma = _strip_accents_upper(str(item.get("formafarmaceutica") or ""))
    via = _strip_accents_upper(str(item.get("viaadministracion") or ""))
    comp = _strip_accents_upper(str(item.get("composicion") or ""))
    if forma.startswith("TABLETA ") and any(k in forma for k in ("RECUBIERTA", "CUBIERTA")):
        if not any(
            k in forma
            for k in ("PROLONGADA", "RETARD", "EFERVESCENTE", "MASTICABLE", "DISPERSABLE")
        ):
            forma = "TABLETA"
    main_dose = re.sub(r"\([^)]*\)", " ", comp)
    main_dose = re.sub(
        r"\b(\d+(?:[.,]\d+)?)\s*G\b",
        lambda m: f"{float(m.group(1).replace(',', '.')) * 1000:g} MG",
        main_dose,
    )
    main_dose = re.sub(r"\s+", " ", main_dose).strip()
    vol_key = ""
    if "(" in comp:
        ref_part = comp.split("(", 1)[1]
        m_vol = re.search(r"\b(\d+(?:[.,]\d+)?\s*(?:ML|L|G|MG|MCG))\b", ref_part)
        if m_vol:
            vol_key = m_vol.group(1).replace(" ", "")
    return (forma, via, main_dose, vol_key)


def _collapse_presentations(
    raw_presentations: list[dict[str, object]],
    max_options: int = 5,
) -> tuple[int, list[dict[str, object]]]:
    """Deduplicate generic presentations and rank dispensable, most-common options first."""
    groups: dict[tuple[str, str, str, str], dict[str, object]] = {}
    for p in raw_presentations:
        key = _presentation_group_key(p)
        marcas = int(p.get("num_marcas") or 1)
        disp = bool(p.get("dispensable", False))
        cur = groups.get(key)
        if cur is None:
            groups[key] = {
                "item": dict(p),
                "total_marcas": marcas,
                "dispensable": disp,
            }
            continue
        cur["total_marcas"] = int(cur["total_marcas"]) + marcas
        cur_item = cur["item"]
        cur_disp = bool(cur["dispensable"])
        cur_marcas = int(cur_item.get("num_marcas") or 1)
        if (disp and not cur_disp) or (disp == cur_disp and marcas > cur_marcas):
            cur["item"] = dict(p)
            cur["dispensable"] = disp

    ranked = sorted(
        groups.values(),
        key=lambda g: (
            not bool(g["dispensable"]),
            -int(g["total_marcas"]),
            str(g["item"].get("label") or ""),
        ),
    )
    options: list[dict[str, object]] = []
    for entry in ranked[:max_options]:
        it = entry["item"]
        options.append(
            {
                "cum": str(it.get("cum") or ""),
                "atc": str(it.get("atc") or ""),
                "principioactivo": str(it.get("principioactivo") or ""),
                "formafarmaceutica": str(it.get("formafarmaceutica") or ""),
                "viaadministracion": str(it.get("viaadministracion") or ""),
                "composicion": str(it.get("composicion") or ""),
                "label": str(it.get("label") or ""),
                "num_marcas": int(entry["total_marcas"]),
                "dispensable": bool(entry["dispensable"]),
            }
        )
    return len(ranked), options


def _build_presentation_guidance(
    retriever,
    detected_item: dict[str, object],
) -> dict[str, object] | None:
    """Build deterministic single- or multi-presentation chat guidance for one generic drug."""
    atc = str(detected_item.get("atc") or "").strip().upper()
    ing = str(detected_item.get("principioactivo") or "").strip()
    if not atc:
        return None
    raw = retriever.get_presentaciones(atc, principioactivo=ing or None, limit=60)
    if not raw:
        return None
    total, options = _collapse_presentations(raw, max_options=5)
    display_name = ing or str(detected_item.get("producto") or atc)
    if total == 1 and options:
        opt = options[0]
        prefix_text = (
            f"En la base verificada solo hay información de una presentación de "
            f"{display_name} ({atc}): {opt['label']}.\n\n"
        )
        return {
            "mode": "single",
            "principioactivo": display_name,
            "atc": atc,
            "total": 1,
            "prefix_text": prefix_text,
            "suffix_text": "",
            "options": options,
        }
    if total > 1 and options:
        suffix_text = (
            f"\n\nEncontré {total} presentaciones distintas de {display_name} ({atc}) "
            f"en la base verificada. ¿Quieres información de alguna presentación en específico? "
            f"Selecciona una de las opciones de abajo o escríbela para ver su ficha y vía específica."
        )
        return {
            "mode": "multiple",
            "principioactivo": display_name,
            "atc": atc,
            "total": total,
            "prefix_text": "",
            "suffix_text": suffix_text,
            "options": options,
        }
    return None


def _patient_status_reply(message: str, patient: PatientContext) -> str | None:
    """Summarize the configured patient profile and empty order deterministically."""
    if not PATIENT_STATUS_RE.search(_strip_accents_upper(message)):
        return None
    parts: list[str] = []
    if patient.edad is not None:
        parts.append(f"edad {patient.edad} años")
    if patient.embarazo:
        parts.append("embarazo activo")
    if patient.lactancia:
        parts.append("lactancia activa")
    if patient.alergias:
        parts.append(f"alergias: {', '.join(patient.alergias)}")
    if patient.antecedentes:
        parts.append(f"antecedentes: {', '.join(patient.antecedentes)}")
    if not parts:
        return (
            "El paciente aún no tiene perfil clínico ni medicamentos cargados en la orden actual. "
            "Configura edad, embarazo/lactancia, alergias o antecedentes en Perfil y Antecedentes, "
            "y agrega medicamentos desde Dinámica Gerencial para evaluar riesgos."
        )
    return (
        f"Perfil clínico actual del paciente: {'; '.join(parts)}. "
        "No hay medicamentos activos en la orden actual; agrégalos desde Dinámica Gerencial "
        "para validar interacciones, duplicidades y alertas."
    )


def _conversational_reply(message: str, patient: PatientContext | None = None) -> str | None:
    """Return a safe deterministic reply for greetings, thanks, or patient-status queries."""
    clean = message.strip()
    if GREETING_RE.match(clean):
        return (
            "Hola. Soy el asistente clínico conectado a INVIMA, CIMA y openFDA. "
            "Escribe el nombre de un principio activo para consultar su ficha y citas verificadas, "
            "o formula medicamentos en Dinámica Gerencial para validar interacciones, duplicidades y alertas."
        )
    if THANKS_RE.match(clean):
        return (
            "Con gusto. Si necesitas consultar otro principio activo o validar una orden médica, "
            "escríbeme o agrégala desde Dinámica Gerencial."
        )
    if patient is not None:
        return _patient_status_reply(clean, patient)
    return None


def _resolve_affirmative_suggestion(message: str, history: list[dict]) -> str | None:
    """If user replies 'sí' to a prior suggestion, return the first suggested drug name."""
    if not AFFIRMATIVE_RE.match(message.strip()):
        return None
    for item in reversed(history or []):
        if item.get("role") == "assistant" and item.get("content"):
            match = SUGGESTION_RE.search(str(item["content"]))
            if match:
                first = match.group(1).split(",")[0].strip()
                if first:
                    return first
            break
    return None


def _parse_patient(data: dict) -> PatientContext:
    """Build a PatientContext from incoming JSON payload."""
    return PatientContext.from_dict(data)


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


def _make_handler(retriever, dgh_store=None):
    """Create an HTTP request handler bound to a local retriever or RemoteClinicalDataClient."""
    is_remote = isinstance(retriever, RemoteClinicalDataClient)
    if not is_remote and dgh_store is None:
        from med.data_api.dgh_store import DghStore

        dgh_store = DghStore(":memory:")

    class ChatHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            # Keep server stdout concise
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

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                html = HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if parsed.path == "/health":
                self._send_json(
                    {
                        "status": "ok",
                        "service": "med-web",
                        "data_mode": "remote" if is_remote else "local",
                        "data_api_url": retriever.base_url if is_remote else None,
                        "ollama_url": OLLAMA_URL,
                        "model": DEFAULT_MODEL,
                    }
                )
                return

            if parsed.path == "/api/search":
                qs = urllib.parse.parse_qs(parsed.query)
                query = qs.get("q", [""])[0]
                self._send_json({"results": retriever.search_vigente(query, limit=12)})
                return

            if parsed.path == "/api/principios":
                qs = urllib.parse.parse_qs(parsed.query)
                query = qs.get("q", [""])[0]
                self._send_json({"results": retriever.search_principios(query, limit=12)})
                return

            if parsed.path == "/api/presentaciones":
                qs = urllib.parse.parse_qs(parsed.query)
                atc = qs.get("atc", [""])[0]
                principio = qs.get("principio", [""])[0] or None
                self._send_json(
                    {
                        "presentations": retriever.get_presentaciones(
                            atc, principioactivo=principio, limit=40
                        )
                    }
                )
                return

            if parsed.path == "/api/cases":
                cases = {}
                if DEFAULT_CASES_PATH.exists():
                    cases = json.loads(DEFAULT_CASES_PATH.read_text(encoding="utf-8"))
                self._send_json({"cases": cases})
                return

            if parsed.path == "/api/ficha":
                qs = urllib.parse.parse_qs(parsed.query)
                atc = qs.get("atc", [""])[0]
                detail = retriever.get_ficha_detail(atc)
                if detail is None:
                    self._send_json({"error": "Ficha no encontrada"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"ficha": detail})
                return

            if parsed.path == "/api/dgh/ordenes":
                qs = urllib.parse.parse_qs(parsed.query)
                limit = int(qs.get("limit", ["50"])[0])
                ordenes = (
                    retriever.list_dgh_orders(limit=limit)
                    if is_remote
                    else dgh_store.list_orders(limit=limit)
                )
                self._send_json({"ordenes": ordenes})
                return

            if parsed.path == "/api/dgh/inventario":
                qs = urllib.parse.parse_qs(parsed.query)
                q = qs.get("q", [""])[0] or None
                limit = int(qs.get("limit", ["50"])[0])
                inventario = (
                    retriever.get_dgh_inventory(query=q, limit=limit)
                    if is_remote
                    else dgh_store.get_inventory(query=q, limit=limit)
                )
                self._send_json({"inventario": inventario})
                return

            if parsed.path == "/api/dgh/auditoria":
                qs = urllib.parse.parse_qs(parsed.query)
                limit = int(qs.get("limit", ["50"])[0])
                auditoria = (
                    retriever.list_dgh_audit(limit=limit)
                    if is_remote
                    else dgh_store.list_audit(limit=limit)
                )
                self._send_json({"auditoria": auditoria})
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            try:
                data = self._read_json_body()
            except json.JSONDecodeError:
                self._send_json({"error": "JSON inválido"}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/analyze":
                patient = _parse_patient(data.get("patient") or {})
                cums = _parse_cums(data.get("cums") or [])
                prefer_dci = bool(data.get("prefer_dci", False))
                analysis = retriever.analyze_prescription(
                    cums, patient=patient, prefer_dci=prefer_dci
                )
                citations = build_citations_from_analysis(analysis)
                self._send_json({"analysis": asdict(analysis), "citations": citations})
                return

            if parsed.path == "/api/dgh/validar-orden":
                patient = _parse_patient(data.get("patient") or {})
                cums = _parse_cums(data.get("cums") or [])
                prefer_dci = bool(data.get("prefer_dci", False))
                analysis = retriever.analyze_prescription(
                    cums, patient=patient, prefer_dci=prefer_dci
                )
                dgh_alert = _build_dgh_notifications(analysis)
                citations = build_citations_from_analysis(analysis)
                self._send_json(
                    {
                        **dgh_alert,
                        "analysis": asdict(analysis),
                        "sources": analysis.fuentes,
                        "citations": citations,
                    }
                )
                return

            if parsed.path == "/api/dgh/ordenes":
                if is_remote:
                    status_code, resp_payload = retriever.save_dgh_order(data)
                    self._send_json(resp_payload, status=status_code)
                    return
                patient = _parse_patient(data.get("patient") or {})
                cums_pairs = _parse_cums(data.get("cums") or [])
                prefer_dci = bool(data.get("prefer_dci", True))
                analysis = retriever.analyze_prescription(
                    cums_pairs, patient=patient, prefer_dci=prefer_dci
                )
                dgh_alert = _build_dgh_notifications(analysis)
                try:
                    saved = dgh_store.save_order(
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
                    self._send_json({"error": str(exc), **dgh_alert}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json({"orden": saved, "validacion": dgh_alert}, status=HTTPStatus.CREATED)
                return

            if parsed.path == "/api/chat":
                message = str(data.get("message") or "").strip()
                if not message:
                    self._send_json({"error": "Mensaje vacío"}, status=HTTPStatus.BAD_REQUEST)
                    return

                patient = _parse_patient(data.get("patient") or {})
                patient_cums = _parse_cums(data.get("cums") or [])
                history = data.get("history") or []
                mode = str(data.get("mode") or "auditoria")
                use_ai = bool(data.get("use_ai", True))
                prefer_dci = bool(data.get("prefer_dci", False))
                auto_add = bool(data.get("auto_add", False))

                suggested_confirm = _resolve_affirmative_suggestion(message, history)
                if suggested_confirm:
                    message = suggested_confirm

                selected_cum_str = str(data.get("selected_cum") or "").strip()
                selected_pairs = _parse_cums([selected_cum_str]) if selected_cum_str else []
                seen = set(patient_cums)
                eval_cums = list(patient_cums)
                newly_added = []
                detected_items = []
                selected_cum_norm = ""

                if selected_pairs:
                    sel_pair = selected_pairs[0]
                    selected_cum_norm = f"{sel_pair[0]}-{sel_pair[1]}"
                    if sel_pair not in seen:
                        seen.add(sel_pair)
                        eval_cums.append(sel_pair)
                else:
                    detected = retriever.extract_drugs_from_message(message)
                    for row in detected:
                        pair = (str(row["expedientecum"]), str(row["consecutivocum"]))
                        if pair not in seen:
                            seen.add(pair)
                            eval_cums.append(pair)
                            ing = str(row["principioactivo_norm"]) if row["principioactivo_norm"] else str(row["producto"])
                            atc_val = str(row["atc"]) if row["atc"] else ""
                            forma_val = str(row["formafarmaceutica"]) if row["formafarmaceutica"] else ""
                            via_val = str(row["viaadministracion"]) if row["viaadministracion"] else ""
                            det_label = (
                                f"{ing} ({atc_val})"
                                if prefer_dci and ing
                                else f"{row['producto']} ({pair[0]}-{pair[1]})"
                            )
                            newly_added.append(det_label)
                            detected_items.append(
                                {
                                    "cum": f"{pair[0]}-{pair[1]}",
                                    "label": det_label,
                                    "producto": ing if prefer_dci else str(row["producto"]),
                                    "principioactivo": ing,
                                    "presentacion": f"{forma_val} · {via_val}".strip(" ·"),
                                    "atc": atc_val,
                                }
                            )

                if auto_add:
                    patient_cums = list(eval_cums)

                analysis = retriever.analyze_prescription(
                    eval_cums, patient=patient, prefer_dci=prefer_dci
                )
                if selected_cum_norm:
                    for med in analysis.medicamentos:
                        if str(med.get("cum") or "") == selected_cum_norm:
                            med["presentacion_seleccionada"] = True
                            ing = str(med.get("principioactivo") or med.get("producto") or "")
                            atc_val = str(med.get("atc") or "")
                            forma_val = str(med.get("formafarmaceutica") or "")
                            via_val = str(med.get("viaadministracion") or "")
                            det_label = (
                                f"{ing} ({atc_val})"
                                if prefer_dci and ing
                                else f"{med.get('producto')} ({selected_cum_norm})"
                            )
                            newly_added.append(det_label)
                            detected_items.append(
                                {
                                    "cum": selected_cum_norm,
                                    "label": det_label,
                                    "producto": ing if prefer_dci else str(med.get("producto") or ""),
                                    "principioactivo": ing,
                                    "presentacion": f"{forma_val} · {via_val}".strip(" ·"),
                                    "atc": atc_val,
                                }
                            )
                            break

                patient_analysis = (
                    analysis
                    if (auto_add or not detected_items)
                    else retriever.analyze_prescription(
                        patient_cums, patient=patient, prefer_dci=prefer_dci
                    )
                )
                patient_cum_strs = {f"{e}-{c}" for e, c in patient_cums}
                if prefer_dci and not selected_cum_norm and not FORM_OR_DOSE_HINT_RE.search(message):
                    for med in analysis.medicamentos:
                        if str(med.get("cum") or "") not in patient_cum_strs:
                            med["via_no_especificada"] = True

                citations = build_citations_from_analysis(analysis)
                unknown_terms = (
                    []
                    if (selected_cum_norm and detected_items)
                    else retriever.find_unknown_drug_terms(
                        message, known_meds=analysis.medicamentos
                    )
                )
                presentations_info = None
                if (
                    not unknown_terms
                    and not selected_cum_norm
                    and not patient_cums
                    and len(detected_items) == 1
                    and not FORM_OR_DOSE_HINT_RE.search(message)
                ):
                    presentations_info = _build_presentation_guidance(retriever, detected_items[0])

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def _send_event(event: dict) -> None:
                    line = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()

                _send_event(
                    {
                        "type": "analysis",
                        "cums": [f"{e}-{c}" for e, c in patient_cums],
                        "patient_cums": [f"{e}-{c}" for e, c in patient_cums],
                        "detected": newly_added,
                        "detected_items": detected_items,
                        "auto_added": auto_add,
                        "unknown_terms": unknown_terms,
                        "presentations_info": presentations_info,
                        "analysis": asdict(analysis),
                        "patient_analysis": asdict(patient_analysis),
                        "citations": [] if unknown_terms else citations,
                    }
                )

                if unknown_terms:
                    term_list = ", ".join(f"'{t.lower()}'" for t in unknown_terms)
                    suggestions: list[str] = []
                    for term in unknown_terms:
                        for s in retriever.suggest_similar_principios(term, limit=2):
                            if s not in suggestions:
                                suggestions.append(s)
                    msg_parts = [
                        f"No se encontró {term_list} en la base verificada (INVIMA / CIMA / openFDA), "
                        "por lo que no puedo dar indicaciones ni asociar citas a ese término."
                    ]
                    if suggestions:
                        msg_parts.append(f"¿Quisiste decir: {', '.join(suggestions)}?")
                    if patient_cums:
                        msg_parts.append(
                            "No se asoció este término a los medicamentos de la orden actual."
                        )
                    else:
                        msg_parts.append(
                            "Verifica la ortografía o agrega el principio activo desde Dinámica Gerencial."
                        )
                    refusal = " ".join(msg_parts)
                    _send_event({"type": "token", "text": refusal})
                    _send_event(
                        {
                            "type": "sources",
                            "sources": [],
                            "citations": [],
                            "sanitized_text": refusal,
                            "blocked_unknown": True,
                        }
                    )
                    _send_event({"type": "done"})
                    return

                if not analysis.medicamentos:
                    refusal = _conversational_reply(message, patient=patient) or (
                        "Solo puedo ayudarte con consultas farmacológicas verificadas "
                        "(INVIMA, CIMA y openFDA) y con la revisión de la orden clínica del paciente. "
                        "No reconozco un medicamento en esta consulta ni hay medicamentos activos en la orden. "
                        "Escribe el nombre de un principio activo o agrega medicamentos desde Dinámica Gerencial."
                    )
                    _send_event({"type": "token", "text": refusal})
                    _send_event(
                        {
                            "type": "sources",
                            "sources": [],
                            "citations": [],
                            "sanitized_text": refusal,
                            "blocked_unknown": True,
                        }
                    )
                    _send_event({"type": "done"})
                    return

                assistant_chunks: list[str] = []
                ai_failed = False
                prefix_text = str((presentations_info or {}).get("prefix_text") or "")
                suffix_text = str((presentations_info or {}).get("suffix_text") or "")

                if prefix_text and not use_ai:
                    assistant_chunks.append(prefix_text)
                    _send_event({"type": "token", "text": prefix_text})
                elif use_ai:
                    if prefix_text:
                        assistant_chunks.append(prefix_text)
                        _send_event({"type": "token", "text": prefix_text})
                    try:
                        for token in stream_medgemma_chat(
                            user_message=message,
                            analysis=analysis,
                            patient=patient,
                            history=history,
                            mode=mode,
                            model=DEFAULT_MODEL,
                            allow_markdown=False,
                            citations=citations,
                        ):
                            assistant_chunks.append(token)
                            _send_event({"type": "token", "text": token})
                    except Exception as exc:
                        ai_failed = True
                        assistant_chunks.clear()
                        _send_event(
                            {
                                "type": "error",
                                "error": f"No se pudo consultar Ollama ({DEFAULT_MODEL}): {exc}",
                            }
                        )

                if suffix_text and not ai_failed:
                    clean_suffix = suffix_text.lstrip("\n") if not assistant_chunks else suffix_text
                    assistant_chunks.append(clean_suffix)
                    _send_event({"type": "token", "text": clean_suffix})

                full_reply = "".join(assistant_chunks)
                sanitized_reply = (
                    sanitize_unverified_citations(strip_markdown(full_reply), citations)
                    if (full_reply and not ai_failed)
                    else ""
                )
                sources = retriever.build_sources(analysis, extra_text=None)
                _send_event(
                    {
                        "type": "sources",
                        "sources": sources,
                        "citations": citations,
                        "presentations_info": presentations_info,
                        "sanitized_text": sanitized_reply if (full_reply and not ai_failed) else None,
                    }
                )
                _send_event({"type": "done"})
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return ChatHandler


def main(argv: list[str] | None = None) -> None:
    """Start the clinical web chat server (coupled local mode or remote Data API mode)."""
    parser = argparse.ArgumentParser(description="Servidor web + IA (MedGemma) desacoplable de la BD Gold")
    parser.add_argument("--host", default=os.getenv("WEB_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("WEB_PORT", "8000")))
    parser.add_argument("--data-api-url", default=os.getenv("DATA_API_URL") or None)
    parser.add_argument("--data-api-key", default=os.getenv("DATA_API_KEY") or None)
    args = parser.parse_args(argv)

    dgh_store = None
    if args.data_api_url:
        print(f"Conectando a Data API remota: {args.data_api_url}")
        retriever = RemoteClinicalDataClient(args.data_api_url, api_key=args.data_api_key)
    else:
        print("Cargando tablas Gold en modo local (define DATA_API_URL para modo separado)...")
        from med.data_api.dgh_store import DEFAULT_DGH_DB_PATH, DghStore
        from med.data_api.retriever import GoldClinicalRetriever

        retriever = GoldClinicalRetriever()
        dgh_store = DghStore(DEFAULT_DGH_DB_PATH)
        dgh_store.seed_inventory_if_empty(retriever.maestro, sample_size=50)

    server = ThreadingHTTPServer(
        (args.host, args.port),
        _make_handler(retriever, dgh_store=dgh_store),
    )
    print(f"Chat web disponible en: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
    finally:
        server.server_close()
        if dgh_store is not None:
            dgh_store.close()


if __name__ == "__main__":
    main()
