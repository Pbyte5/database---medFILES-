"""Zero-dependency shared contracts between the clinical data API and the AI/web service."""

import math
import re
from dataclasses import dataclass, field

CIMA_TERATOGEN_CRIT_PAT = re.compile(r"^(?:[DX]\b|.*\([DX]\))", re.I)


def _is_missing(value: object) -> bool:
    """Check None, float NaN, or pandas NA without importing pandas."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if getattr(type(value), "__name__", "") == "NAType":
        return True
    return False


def clean_url(value: object) -> str | None:
    """Return a valid HTTP(S) URL or None for placeholders like 'No Disponible'."""
    if _is_missing(value):
        return None
    text = str(value).strip()
    if text.startswith(("https://", "http://")):
        return text
    return None


def classify_cima_teratogen(text: object) -> str:
    """Classify a CIMA teratogenia label (including 'A,B o C (D)/(X)') as CRITICA or PRECAUCION."""
    if _is_missing(text):
        return "PRECAUCION"
    return "CRITICA" if CIMA_TERATOGEN_CRIT_PAT.search(str(text).strip()) else "PRECAUCION"


def verbatim_excerpt(text: object, max_chars: int = 320) -> str | None:
    """Return an unmodified whitespace-normalized excerpt ending on a word boundary."""
    if _is_missing(text):
        return None
    clean = " ".join(str(text).split())
    if not clean:
        return None
    if len(clean) <= max_chars:
        return clean
    clipped = clean[:max_chars]
    if " " in clipped:
        clipped = clipped.rsplit(" ", 1)[0]
    return clipped.rstrip(" ,;:")


@dataclass(frozen=True)
class PatientContext:
    """Clinical profile attributes used to evaluate prescription rules."""

    edad: int | None = None
    embarazo: bool = False
    lactancia: bool = False
    alergias: tuple[str, ...] = ()
    antecedentes: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict | None) -> "PatientContext":
        """Parse a PatientContext safely from a JSON-like dictionary."""
        payload = data or {}
        raw_age = payload.get("edad")
        edad = int(raw_age) if raw_age not in (None, "", "null") else None
        alergias = tuple(str(x).strip() for x in (payload.get("alergias") or []) if str(x).strip())
        antecedentes = tuple(
            str(x).strip() for x in (payload.get("antecedentes") or []) if str(x).strip()
        )
        return cls(
            edad=edad,
            embarazo=bool(payload.get("embarazo", False)),
            lactancia=bool(payload.get("lactancia", False)),
            alergias=alergias,
            antecedentes=antecedentes,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize PatientContext into JSON-ready primitives."""
        return {
            "edad": self.edad,
            "embarazo": self.embarazo,
            "lactancia": self.lactancia,
            "alergias": list(self.alergias),
            "antecedentes": list(self.antecedentes),
        }


@dataclass
class PrescriptionAnalysis:
    """Deterministic clinical findings retrieved from Gold for a set of CUMs."""

    medicamentos: list[dict[str, object]] = field(default_factory=list)
    interacciones: list[dict[str, object]] = field(default_factory=list)
    duplicidades: list[dict[str, object]] = field(default_factory=list)
    alertas_geriatria: list[dict[str, object]] = field(default_factory=list)
    alertas_embarazo: list[dict[str, object]] = field(default_factory=list)
    alertas_lactancia: list[dict[str, object]] = field(default_factory=list)
    alertas_alergias: list[dict[str, object]] = field(default_factory=list)
    alertas_antecedentes: list[dict[str, object]] = field(default_factory=list)
    fichas_clinicas: list[dict[str, object]] = field(default_factory=list)
    fuentes: list[dict[str, object]] = field(default_factory=list)
    no_encontrados: list[tuple[str, str]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict | None) -> "PrescriptionAnalysis":
        """Rehydrate a PrescriptionAnalysis received over HTTP/JSON."""
        payload = data or {}
        raw_missing = payload.get("no_encontrados") or []
        missing: list[tuple[str, str]] = [
            (str(pair[0]), str(pair[1]))
            for pair in raw_missing
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        ]
        return cls(
            medicamentos=list(payload.get("medicamentos") or []),
            interacciones=list(payload.get("interacciones") or []),
            duplicidades=list(payload.get("duplicidades") or []),
            alertas_geriatria=list(payload.get("alertas_geriatria") or []),
            alertas_embarazo=list(payload.get("alertas_embarazo") or []),
            alertas_lactancia=list(payload.get("alertas_lactancia") or []),
            alertas_alergias=list(payload.get("alertas_alergias") or []),
            alertas_antecedentes=list(payload.get("alertas_antecedentes") or []),
            fichas_clinicas=list(payload.get("fichas_clinicas") or []),
            fuentes=list(payload.get("fuentes") or []),
            no_encontrados=missing,
        )


def build_citations_from_analysis(analysis: PrescriptionAnalysis) -> list[dict[str, object]]:
    """Build numbered, unmodified verbatim source citations linked to verified URLs."""
    med_by_label: dict[str, dict[str, object]] = {}
    for m in analysis.medicamentos:
        custom_label = str(m.get("label") or "")
        if custom_label:
            med_by_label[custom_label] = m
        med_by_label[f"{m['producto']} ({m['cum']})"] = m

    med_by_atc: dict[str, dict[str, object]] = {}
    for m in analysis.medicamentos:
        atc = str(m.get("atc") or "")
        if atc and atc not in med_by_atc:
            med_by_atc[atc] = m

    def _url_for(atc: str, label: str, prefer: str) -> tuple[str | None, str]:
        med = med_by_label.get(label) or med_by_atc.get(atc) or {}
        cima_url = clean_url(med.get("url_fictec_cima")) or clean_url(med.get("url_prosp_cima"))
        fda_url = clean_url(med.get("url_fda_dailymed"))
        if prefer == "fda":
            if fda_url:
                return fda_url, "fda"
            if cima_url:
                return cima_url, "cima"
            return None, "fda"
        if cima_url:
            return cima_url, "cima"
        if fda_url:
            return fda_url, "fda"
        return None, "cima"

    citations: list[dict[str, object]] = []
    seen: set[tuple[str, str, str]] = set()
    seen_prefixes: set[tuple[str, str, str]] = set()

    def _add(
        categoria: str,
        fuente: str,
        medicamento: str,
        atc: str,
        raw_text: object,
        prefer: str,
        max_chars: int = 340,
    ) -> None:
        quote = verbatim_excerpt(raw_text, max_chars=max_chars)
        if not quote:
            return
        dedup = (fuente, atc, quote)
        prefix_key = (fuente, atc, quote.lstrip(".")[:60])
        if dedup in seen or (len(quote) >= 60 and prefix_key in seen_prefixes):
            return
        seen.add(dedup)
        if len(quote) >= 60:
            seen_prefixes.add(prefix_key)
        url, tipo = _url_for(atc, medicamento, prefer)
        idx = len(citations) + 1
        citations.append(
            {
                "id": f"C{idx}",
                "numero": idx,
                "categoria": categoria,
                "fuente": fuente,
                "medicamento": medicamento,
                "atc": atc,
                "cita": quote,
                "url": url,
                "tipo": tipo,
            }
        )

    for it in analysis.interacciones:
        med_a = str(it["medicamento_a"])
        med_b = str(it["medicamento_b"])
        atc_a = str(it.get("atc_a") or "")
        fuente = str(it.get("fuente") or "CIMA")
        _add(
            categoria="Interacción",
            fuente=fuente,
            medicamento=f"{med_a} / {med_b}",
            atc=atc_a,
            raw_text=it.get("efecto"),
            prefer="fda" if "FDA" in fuente.upper() else "cima",
            max_chars=320,
        )

    for dp in analysis.duplicidades:
        med_a = str(dp["medicamento_a"])
        med_b = str(dp["medicamento_b"])
        med_obj = med_by_label.get(med_a) or {}
        _add(
            categoria="Duplicidad",
            fuente=str(dp.get("fuente") or "CIMA"),
            medicamento=f"{med_a} / {med_b}",
            atc=str(med_obj.get("atc") or ""),
            raw_text=dp.get("efecto") or dp.get("recomendacion"),
            prefer="cima",
            max_chars=320,
        )

    for e in analysis.alertas_embarazo:
        fuente = str(e.get("fuente") or "CIMA")
        prefer = "fda" if fuente.lower().startswith("openfda") else "cima"
        _add(
            categoria="Embarazo",
            fuente=fuente,
            medicamento=str(e["medicamento"]),
            atc=str(e.get("atc") or ""),
            raw_text=e.get("teratogenia_cima"),
            prefer=prefer,
            max_chars=340,
        )

    for ant in analysis.alertas_antecedentes[:8]:
        fuente = str(ant.get("fuente") or "CIMA")
        prefer = "fda" if fuente.lower().startswith("openfda") else "cima"
        _add(
            categoria=f"Antecedente: {ant['antecedente']}",
            fuente=fuente,
            medicamento=str(ant["medicamento"]),
            atc=str(ant.get("atc") or ""),
            raw_text=ant.get("detalle"),
            prefer=prefer,
            max_chars=300,
        )

    for g in analysis.alertas_geriatria[:6]:
        _add(
            categoria="Geriatría",
            fuente="CIMA",
            medicamento=str(g["medicamento"]),
            atc=str(g.get("atc") or ""),
            raw_text=g.get("alerta"),
            prefer="cima",
            max_chars=260,
        )

    for lac in analysis.alertas_lactancia:
        fuente = str(lac.get("fuente") or "openFDA")
        _add(
            categoria="Lactancia",
            fuente=fuente,
            medicamento=str(lac["medicamento"]),
            atc=str(lac.get("atc") or ""),
            raw_text=lac.get("detalle"),
            prefer="fda" if fuente.lower().startswith("openfda") else "cima",
            max_chars=300,
        )

    has_active_alerts = bool(
        analysis.interacciones
        or analysis.duplicidades
        or analysis.alertas_embarazo
        or analysis.alertas_antecedentes
        or analysis.alertas_geriatria
        or analysis.alertas_lactancia
    )
    for f in analysis.fichas_clinicas:
        med_label = str(f["medicamento"])
        atc = str(f.get("atc") or "")
        if not has_active_alerts:
            _add(
                categoria="Indicaciones",
                fuente="openFDA Indicaciones",
                medicamento=med_label,
                atc=atc,
                raw_text=f.get("fda_indications"),
                prefer="fda",
                max_chars=260,
            )
        _add(
            categoria="Boxed Warning",
            fuente="openFDA Boxed Warning",
            medicamento=med_label,
            atc=atc,
            raw_text=f.get("fda_boxed_warning"),
            prefer="fda",
            max_chars=320,
        )
        _add(
            categoria="Contraindicaciones",
            fuente="openFDA Contraindicaciones",
            medicamento=med_label,
            atc=atc,
            raw_text=f.get("fda_contraindications"),
            prefer="fda",
            max_chars=280,
        )
        if f.get("fda_drug_interactions"):
            _add(
                categoria="Interacciones (FDA)",
                fuente="openFDA Interacciones",
                medicamento=med_label,
                atc=atc,
                raw_text=f.get("fda_drug_interactions"),
                prefer="fda",
                max_chars=280,
            )
        if has_active_alerts:
            _add(
                categoria="Indicaciones",
                fuente="openFDA Indicaciones",
                medicamento=med_label,
                atc=atc,
                raw_text=f.get("fda_indications"),
                prefer="fda",
                max_chars=240,
            )

    return citations


def build_dgh_notifications(analysis: PrescriptionAnalysis) -> dict[str, object]:
    """Build real-time DGH clinical decision support notifications from an analysis."""
    notificaciones: list[dict[str, object]] = []

    for med in analysis.medicamentos:
        estado_reg = str(med.get("estadoregistro") or "")
        estado_cum = str(med.get("estadocum") or "")
        es_muestra = bool(med.get("muestramedica", False))
        med_title = str(med.get("label") or f"{med['producto']} ({med['cum']})")
        if estado_reg and estado_reg != "Vigente":
            notificaciones.append(
                {
                    "severidad": "CRITICA",
                    "categoria": "Estado regulatorio (INVIMA)",
                    "titulo": f"{med_title} — Registro {estado_reg}",
                    "mensaje": f"El registro sanitario {med.get('registrosanitario') or ''} figura como '{estado_reg}', no 'Vigente'.",
                    "accion": "No dispensar; seleccionar una alternativa con registro sanitario vigente.",
                }
            )
        elif estado_cum and estado_cum != "Activo":
            notificaciones.append(
                {
                    "severidad": "PRECAUCION",
                    "categoria": "Estado CUM (INVIMA)",
                    "titulo": f"{med_title} — CUM {estado_cum}",
                    "mensaje": "El registro sanitario está vigente, pero esta presentación (CUM) figura como inactiva.",
                    "accion": "Verificar presentación activa equivalente en farmacia antes de dispensar.",
                }
            )
        if es_muestra:
            notificaciones.append(
                {
                    "severidad": "PRECAUCION",
                    "categoria": "Muestra médica (INVIMA)",
                    "titulo": f"{med_title} — Muestra médica",
                    "mensaje": "El CUM corresponde a una presentación de muestra médica.",
                    "accion": "No usar para dispensación hospitalaria regular; seleccionar presentación comercial.",
                }
            )

    for al in analysis.alertas_alergias:
        sev = str(al.get("severidad") or "CRITICA")
        cat = "Alergia — reactividad cruzada" if sev == "PRECAUCION" else "Alergia registrada"
        notificaciones.append(
            {
                "severidad": sev,
                "categoria": cat,
                "titulo": f"Alergia a {al['alergia']} — {al['medicamento']}",
                "mensaje": f"Coincidencia con '{al['coincidencia']}'. {al.get('detalle') or ''}".strip(),
                "accion": (
                    "Valorar riesgo/beneficio y tipo de reacción previa."
                    if sev == "PRECAUCION"
                    else "Suspender o sustituir por alternativa segura."
                ),
            }
        )

    for it in analysis.interacciones:
        fuente = str(it.get("fuente") or "CIMA")
        sev = str(it.get("severidad") or "CRITICA")
        notificaciones.append(
            {
                "severidad": sev,
                "categoria": f"Interacción farmacológica ({fuente})",
                "titulo": f"{it['medicamento_a']} ↔ {it['medicamento_b']}",
                "mensaje": str(it["efecto"]),
                "accion": str(it["recomendacion"]),
            }
        )

    for e in analysis.alertas_embarazo:
        fuente = str(e.get("fuente") or "CIMA")
        sev = str(e.get("severidad") or classify_cima_teratogen(e["teratogenia_cima"]))
        notificaciones.append(
            {
                "severidad": sev,
                "categoria": f"Teratogenia / Embarazo ({fuente})",
                "titulo": str(e["medicamento"]),
                "mensaje": str(e["teratogenia_cima"]),
                "accion": "Evaluar riesgo/beneficio antes de dispensar.",
            }
        )

    for dp in analysis.duplicidades:
        fuente = str(dp.get("fuente") or "CIMA")
        sev = str(dp.get("severidad") or "PRECAUCION")
        notificaciones.append(
            {
                "severidad": sev,
                "categoria": f"Duplicidad ({dp['grupo_duplicidad']} · {fuente})",
                "titulo": f"{dp['medicamento_a']} ↔ {dp['medicamento_b']}",
                "mensaje": str(dp["efecto"]),
                "accion": str(dp["recomendacion"]),
            }
        )

    for ant in analysis.alertas_antecedentes:
        notificaciones.append(
            {
                "severidad": "PRECAUCION",
                "categoria": f"Antecedente: {ant['antecedente']} ({ant['fuente']})",
                "titulo": str(ant["medicamento"]),
                "mensaje": str(ant["detalle"]),
                "accion": "Verificar pertinencia clínica según historial del paciente.",
            }
        )

    for g in analysis.alertas_geriatria[:5]:
        notificaciones.append(
            {
                "severidad": "PRECAUCION",
                "categoria": "Alerta geriátrica (CIMA)",
                "titulo": str(g["medicamento"]),
                "mensaje": str(g["alerta"]),
                "accion": str(g["recomendacion"]),
            }
        )

    for lac in analysis.alertas_lactancia:
        fuente = str(lac.get("fuente") or "openFDA")
        sev = str(lac.get("severidad") or "PRECAUCION")
        notificaciones.append(
            {
                "severidad": sev,
                "categoria": f"Lactancia ({fuente})",
                "titulo": str(lac["medicamento"]),
                "mensaje": str(lac["detalle"]),
                "accion": "Revisar compatibilidad con lactancia materna.",
            }
        )

    criticas = sum(1 for n in notificaciones if n["severidad"] == "CRITICA")
    nivel = "CRITICA" if criticas > 0 else ("PRECAUCION" if notificaciones else "OK")
    return {
        "nivel": nivel,
        "requiere_justificacion": criticas > 0,
        "total_alertas": len(notificaciones),
        "criticas": criticas,
        "notificaciones": notificaciones,
    }
