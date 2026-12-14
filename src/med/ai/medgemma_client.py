import argparse
import json
import os
import re
import urllib.request
from pathlib import Path

from med.config import BASE_DIR
from med.contracts import (
    PatientContext,
    PrescriptionAnalysis,
    build_citations_from_analysis,
)

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
DEFAULT_MODEL = os.getenv("MEDGEMMA_MODEL", "medgemma:4b")
DEFAULT_CASES_PATH = BASE_DIR / "casos_prueba.json"

EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "\U00002B00-\U00002BFF"
    "\U0000FE0F"
    "\U0000200D"
    "]+"
)


CITATION_GROUP_RE = re.compile(
    r"\s*\[(C(?:\d+|#|\?|X)(?:\s*,\s*C?(?:\d+|#|\?|X))*)\]",
    re.I,
)


CANNED_PREFIXES = (
    "No se encontró ",
    "Hola. Soy el asistente clínico",
    "Con gusto. Si necesitas",
    "El paciente aún no tiene perfil",
    "Perfil clínico actual del paciente:",
    "Solo puedo ayudarte con consultas farmacológicas",
)


def _filter_ollama_history(history: list[dict[str, str]] | None) -> list[dict[str, str]]:
    """Drop canned refusal/greeting turns so small models do not parrot refusal templates."""
    raw = [
        {"role": str(item.get("role")), "content": str(item.get("content"))}
        for item in (history or [])
        if item.get("role") in {"user", "assistant"} and item.get("content")
    ]
    cleaned: list[dict[str, str]] = []
    for msg in raw:
        if msg["role"] == "assistant" and msg["content"].lstrip().startswith(CANNED_PREFIXES):
            if cleaned and cleaned[-1]["role"] == "user":
                cleaned.pop()
            continue
        cleaned.append(msg)
    return cleaned[-8:]


def strip_emojis(text: str) -> str:
    """Remove emoji glyphs and variation selectors from generated text."""
    return EMOJI_RE.sub("", text)


def strip_markdown(text: str) -> str:
    """Remove common stray Markdown markers (**bold**, heading #, * bullets) for plain text."""
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    cleaned = re.sub(r"__(.*?)__", r"\1", cleaned)
    cleaned = re.sub(r"(?m)^\s*\*\s+", "- ", cleaned)
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s+", "", cleaned)
    return cleaned


def sanitize_unverified_citations(
    text: str,
    citations: list[dict[str, object]] | None,
) -> str:
    """Keep only [C#] tags (including grouped [C1, C2]) that exist in verified citations."""
    valid_ids = {
        str(c.get("id") or "").upper()
        for c in (citations or [])
        if c.get("id")
    }

    def _replace(match: re.Match[str]) -> str:
        raw_items = [part.strip().upper() for part in match.group(1).split(",")]
        kept: list[str] = []
        for item in raw_items:
            cid = item if item.startswith("C") else f"C{item}"
            if cid in valid_ids and cid not in kept:
                kept.append(cid)
        if not kept:
            return ""
        return " " + " ".join(f"[{cid}]" for cid in kept)

    cleaned = CITATION_GROUP_RE.sub(_replace, text)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


SYSTEM_PROMPTS = {
    "auditoria": (
        "Eres un asistente farmacéutico clínico para auditoría en farmacia hospitalaria. "
        "Responde en español, de forma concisa y estructurada, y NO uses emojis. "
        "REGLA PRIORITARIA DE SEGURIDAD: Usa EXCLUSIVAMENTE los datos verificados en el contexto; "
        "no inventes medicamentos, indicaciones, interacciones, dosis ni URLs. "
        "Si el usuario pregunta por un término o medicamento que NO aparece en MEDICAMENTOS FORMULADOS, "
        "responde exactamente que no existe información verificada en INVIMA/CIMA/openFDA sobre ese término "
        "y NO uses ninguna cita entre corchetes. "
        "Si el usuario solo escribe el nombre de un medicamento sin pedir un riesgo específico, "
        "da primero una descripción básica de la ficha: 1) Principio activo, vía y código ATC, "
        "2) Indicaciones principales, 3) Advertencias o contraindicaciones relevantes. "
        "NO listes marcas comerciales ni inventes presentaciones o concentraciones; el sistema mostrará automáticamente las presentaciones verificadas. "
        "NO afirmes si un medicamento es de venta libre o requiere fórmula médica salvo que conste expresamente en el contexto. "
        "Si la etiqueta openFDA citada menciona una vía específica (por ejemplo Injection o intravenous) y la vía en la consulta no fue especificada, aclara que esa etiqueta corresponde a esa formulación y no la generalices a todas las presentaciones. "
        "Si embarazo=No y el usuario no preguntó por embarazo, NO menciones embarazo. "
        "Incluye siempre al menos una cita textual exacta de CITAS TEXTUALES VERIFICADAS: escribe la fuente, "
        'la frase exacta sin modificar dentro de comillas dobles ("...") y su identificador exacto del listado (por ejemplo [C1]). '
        "NUNCA escribas literalmente la plantilla [C#]."
    ),
    "paciente": (
        "Eres un médico que explica tratamientos a pacientes en español sencillo, cálido y claro. "
        "NO uses emojis. "
        "REGLA PRIORITARIA DE SEGURIDAD: Usa EXCLUSIVAMENTE la información verificada del contexto; "
        "no inventes medicamentos, dosis, indicaciones ni URLs. "
        "Si el paciente pregunta por un término o medicamento que NO aparece en MEDICAMENTOS FORMULADOS, "
        "responde claramente que no existe información verificada en INVIMA/CIMA/openFDA sobre ese término "
        "y NO uses ninguna cita entre corchetes. "
        "Si solo escribe el nombre de un medicamento, explícale primero para qué sirve y cómo se usa en términos "
        "generales según las indicaciones verificadas, y luego las precauciones principales; "
        "NO listes marcas comerciales ni inventes presentaciones o concentraciones; "
        "NO afirmes si es de venta libre o requiere fórmula salvo que conste expresamente en el contexto; "
        "si la etiqueta openFDA corresponde a una formulación específica (por ejemplo inyectable), acláralo; "
        "si embarazo=No y el paciente no preguntó por embarazo, NO menciones embarazo. "
        "Asocia cada alerta solo al medicamento correspondiente, y si hay una interacción contraindicada "
        "o alerta grave, indica claramente consultar al médico antes de tomarlos juntos. "
        "Incluye al menos una cita textual exacta de CITAS TEXTUALES VERIFICADAS: escribe la fuente, "
        'la frase exacta sin modificar entre comillas dobles ("...") seguida de su identificador exacto del listado (por ejemplo [C1]). '
        "NUNCA escribas literalmente la plantilla [C#]."
    ),
}


def format_clinical_context(
    analysis: PrescriptionAnalysis,
    patient: PatientContext,
    citations: list[dict[str, object]] | None = None,
) -> str:
    """Build a compact plain-text evidence brief tailored for local 4B models on CPU."""
    citations = citations if citations is not None else build_citations_from_analysis(analysis)
    alergias_txt = ", ".join(patient.alergias) if patient.alergias else "ninguna registrada"
    antecedentes_txt = ", ".join(patient.antecedentes) if patient.antecedentes else "ninguno registrado"
    lines = [
        (
            f"PACIENTE: edad={patient.edad or 'no especificada'}, "
            f"embarazo={'Sí' if patient.embarazo else 'No'}, "
            f"lactancia={'Sí' if patient.lactancia else 'No'}, "
            f"alergias={alergias_txt}, "
            f"antecedentes={antecedentes_txt}"
        ),
        "",
        "MEDICAMENTOS FORMULADOS:",
    ]
    if not analysis.medicamentos:
        lines.append("- NINGÚN MEDICAMENTO VERIFICADO EN GOLD. PROHIBIDO USAR CITAS ENTRE CORCHETES O INVENTAR INDICACIONES.")
    for m in analysis.medicamentos:
        flags = []
        if m["alerta_conduccion_cima"]:
            flags.append("afecta conducción")
        if m["boxed_warning_fda"]:
            flags.append("advertencia FDA")
        flag_txt = f" [{', '.join(flags)}]" if flags else ""
        if m.get("prefer_dci"):
            ing = m.get("principioactivo") or m["producto"]
            if m.get("presentacion_seleccionada"):
                forma = m.get("formafarmaceutica") or ""
                comp = m.get("composicion_detalle") or ""
                via_txt = f"presentación {forma}, vía {m['viaadministracion']}" if forma else f"vía {m['viaadministracion']}"
                comp_txt = f" ({comp})" if comp else ""
                lines.append(f"- {ing} (ATC {m['atc']}), {via_txt}{comp_txt}{flag_txt}")
            else:
                via_txt = (
                    "vía no especificada en la consulta"
                    if m.get("via_no_especificada")
                    else f"vía {m['viaadministracion']}"
                )
                lines.append(f"- {ing} (ATC {m['atc']}), {via_txt}{flag_txt}")
        else:
            lines.append(
                f"- {m['producto']} (CUM {m['cum']}, ATC {m['atc']}): "
                f"{m['composicion_detalle']}, vía {m['viaadministracion']}{flag_txt}"
            )

    ind_lines = []
    for f in analysis.fichas_clinicas:
        ind = f.get("fda_indications")
        if ind:
            short_ind = ind[:240].rstrip() + ("..." if len(ind) > 240 else "")
            ind_lines.append(f"- {f['medicamento']}: {short_ind}")
    if ind_lines:
        lines.append("")
        lines.append("INDICACIONES PRINCIPALES (openFDA):")
        lines.extend(ind_lines)

    if analysis.alertas_alergias:
        lines.append("")
        lines.append("ALERTAS DE ALERGIA:")
        for al in analysis.alertas_alergias:
            lines.append(
                f"- PELIGRO ALERGIA: {al['medicamento']} coincide con alergia '{al['alergia']}' ({al['coincidencia']})"
            )

    if analysis.alertas_antecedentes:
        lines.append("")
        lines.append("ALERTAS POR ANTECEDENTES DEL PACIENTE:")
        for ant in analysis.alertas_antecedentes[:8]:
            lines.append(
                f"- {ant['medicamento']} [antecedente '{ant['antecedente']}', {ant['fuente']}]: {ant['detalle']}"
            )

    lines.append("")
    lines.append("INTERACCIONES DETECTADAS (CIMA):")
    if analysis.interacciones:
        for it in analysis.interacciones:
            lines.append(
                f"- CONTRAINDICADA/ALERTA: {it['medicamento_a']} + {it['medicamento_b']} -> "
                f"{it['efecto']} Recomendación: {it['recomendacion']}"
            )
    else:
        lines.append("- Ninguna interacción directa registrada en CIMA.")

    if analysis.duplicidades:
        lines.append("")
        lines.append("DUPLICIDADES TERAPÉUTICAS (CIMA):")
        for dp in analysis.duplicidades:
            lines.append(
                f"- {dp['medicamento_a']} + {dp['medicamento_b']} ({dp['grupo_duplicidad']}): "
                f"{dp['recomendacion']}"
            )

    if analysis.alertas_geriatria:
        lines.append("")
        lines.append("ALERTAS GERIATRÍA CIMA (edad >= 65):")
        for g in analysis.alertas_geriatria[:6]:
            lines.append(f"- {g['medicamento']}: si {g['alerta']} -> {g['recomendacion']}")

    if patient.embarazo and analysis.alertas_embarazo:
        lines.append("")
        lines.append("ALERTAS EMBARAZO (CIMA / openFDA):")
        for e in analysis.alertas_embarazo:
            fuente = e.get("fuente", "CIMA")
            severidad = e.get("severidad", "CRITICA")
            lines.append(
                f"- {e['medicamento']} [{fuente}, {severidad}]: {e['teratogenia_cima']}"
            )

    if patient.lactancia and analysis.alertas_lactancia:
        lines.append("")
        lines.append("ALERTAS LACTANCIA:")
        for lac in analysis.alertas_lactancia:
            fuente = lac.get("fuente", "openFDA")
            sev = lac.get("severidad", "PRECAUCION")
            lines.append(f"- {lac['medicamento']} [{fuente}, {sev}]: {lac['detalle']}")

    boxed_lines = []
    contra_lines = []
    inter_fda_lines = []
    for f in analysis.fichas_clinicas:
        bw = f.get("fda_boxed_warning")
        if bw:
            short_bw = bw[:320].rstrip() + ("..." if len(bw) > 320 else "")
            boxed_lines.append(f"- {f['medicamento']}: {short_bw}")
        ct = f.get("fda_contraindications")
        if ct:
            short_ct = ct[:260].rstrip() + ("..." if len(ct) > 260 else "")
            contra_lines.append(f"- {f['medicamento']}: {short_ct}")
        fi = f.get("fda_drug_interactions")
        if fi:
            short_fi = fi[:260].rstrip() + ("..." if len(fi) > 260 else "")
            inter_fda_lines.append(f"- {f['medicamento']}: {short_fi}")

    if boxed_lines:
        lines.append("")
        lines.append("ADVERTENCIAS EN RECUADRO / BOXED WARNING (openFDA):")
        lines.extend(boxed_lines)

    if contra_lines:
        lines.append("")
        lines.append("CONTRAINDICACIONES (openFDA):")
        lines.extend(contra_lines)

    if inter_fda_lines:
        lines.append("")
        lines.append("INTERACCIONES EN ETIQUETA (openFDA):")
        lines.extend(inter_fda_lines)

    if citations:
        lines.append("")
        lines.append('CITAS TEXTUALES VERIFICADAS (copiar literalmente entre comillas "..." usando su ID exacto, ej. [C1]):')
        for c in citations:
            lines.append(
                f'[{c["id"]}] {c["fuente"]} ({c["categoria"]} - {c["medicamento"]}): "{c["cita"]}"'
            )

    return "\n".join(lines)


def _parse_cum(cum_str: str) -> tuple[str, str]:
    """Parse 'expedientecum-consecutivocum' into a (exp, cons) tuple."""
    if "-" not in cum_str:
        raise ValueError(f"Formato de CUM inválido '{cum_str}'. Usa 'expedientecum-consecutivocum'.")
    exp, cons = cum_str.rsplit("-", 1)
    return exp.strip(), cons.strip()


def _print_deterministic_summary(analysis: PrescriptionAnalysis) -> None:
    """Print retrieved Gold medications and deterministic clinical alerts."""
    print("=== 1. DATOS DETERMINISTAS RECUPERADOS DE GOLD ===")
    if analysis.no_encontrados:
        print(f"CUMs no encontrados: {analysis.no_encontrados}")

    print(f"Medicamentos ({len(analysis.medicamentos)}):")
    for m in analysis.medicamentos:
        print(f"  - [{m['cum']}] {m['producto']} | {m['composicion_detalle']} | ATC={m['atc']}")

    print(f"\nInteracciones CIMA ({len(analysis.interacciones)}):")
    for it in analysis.interacciones:
        print(
            f"  - {it['medicamento_a']} <-> {it['medicamento_b']}: "
            f"{it['efecto']} | {it['recomendacion']}"
        )

    print(f"\nDuplicidades CIMA ({len(analysis.duplicidades)}):")
    for dp in analysis.duplicidades:
        print(
            f"  - {dp['medicamento_a']} <-> {dp['medicamento_b']} ({dp['grupo_duplicidad']}): "
            f"{dp['recomendacion']}"
        )

    print(f"\nAlertas geriatría CIMA ({len(analysis.alertas_geriatria)}):")
    for g in analysis.alertas_geriatria:
        print(f"  - {g['medicamento']}: {g['alerta']} -> {g['recomendacion']}")

    print(f"\nAlertas embarazo ({len(analysis.alertas_embarazo)}):")
    for e in analysis.alertas_embarazo:
        fuente = e.get("fuente", "CIMA")
        sev = e.get("severidad", "")
        tag = f" [{fuente} | {sev}]" if sev else f" [{fuente}]"
        print(f"  - {e['medicamento']}{tag}: {e['teratogenia_cima']}")

    if analysis.alertas_alergias:
        print(f"\nAlertas alergias ({len(analysis.alertas_alergias)}):")
        for al in analysis.alertas_alergias:
            print(f"  - {al['medicamento']}: alergia a '{al['alergia']}' ({al['coincidencia']})")

    if analysis.alertas_antecedentes:
        print(f"\nAlertas por antecedentes ({len(analysis.alertas_antecedentes)}):")
        for ant in analysis.alertas_antecedentes:
            print(
                f"  - {ant['medicamento']} [{ant['antecedente']} | {ant['fuente']}]: {ant['detalle']}"
            )


def _search_cums(retriever, query: str, limit: int = 15) -> None:
    """Search Vigente presentations in Gold by product, active ingredient, or ATC."""
    m = retriever.maestro
    vig = m[m["estadoregistro"] == "Vigente"]
    q = query.strip().upper()
    mask = (
        vig["producto"].str.upper().str.contains(q, na=False, regex=False)
        | vig["principioactivo_norm"].str.upper().str.contains(q, na=False, regex=False)
        | vig["atc"].str.upper().str.contains(q, na=False, regex=False)
    )
    hits = vig[mask][
        ["expedientecum", "consecutivocum", "producto", "composicion_detalle", "atc"]
    ].head(limit)
    if hits.empty:
        print(f"Sin resultados vigentes para '{query}'.")
        return
    for row in hits.itertuples(index=False):
        print(f"{row.expedientecum}-{row.consecutivocum} | {row.producto} | {row.composicion_detalle} | ATC={row.atc}")


def stream_medgemma_chat(
    user_message: str,
    analysis: PrescriptionAnalysis,
    patient: PatientContext | None = None,
    history: list[dict[str, str]] | None = None,
    mode: str = "auditoria",
    model: str = DEFAULT_MODEL,
    ollama_url: str = OLLAMA_URL,
    allow_markdown: bool = False,
    citations: list[dict[str, object]] | None = None,
):
    """Stream tokens from Ollama /api/chat grounded on current Gold evidence and chat history."""
    if mode not in SYSTEM_PROMPTS:
        raise ValueError(f"Modo inválido: {mode}. Usa 'auditoria' o 'paciente'.")

    patient = patient or PatientContext()
    citations = citations if citations is not None else build_citations_from_analysis(analysis)
    context_text = format_clinical_context(analysis, patient, citations=citations)
    format_rule = (
        "Usa formato Markdown claro."
        if allow_markdown
        else "Responde SOLO en texto plano sin Markdown (NO uses asteriscos **, ni #, ni bloques de código; usa guiones - para listas)."
    )

    system_content = (
        f"{SYSTEM_PROMPTS[mode]} {format_rule}\n\n"
        f"CONTEXTO CLÍNICO ACTUAL VERIFICADO (GOLD):\n{context_text}"
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]
    messages.extend(_filter_ollama_history(history))
    messages.append({"role": "user", "content": user_message})

    body = {
        "model": model,
        "stream": True,
        "options": {"temperature": 0.0, "num_predict": 600},
        "messages": messages,
    }
    req = urllib.request.Request(
        ollama_url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            chunk = json.loads(line)
            delta = strip_emojis(chunk.get("message", {}).get("content", ""))
            if delta:
                yield delta
            if chunk.get("done"):
                break


def ask_medgemma(
    analysis: PrescriptionAnalysis,
    patient: PatientContext | None = None,
    mode: str = "auditoria",
    model: str = DEFAULT_MODEL,
    ollama_url: str = OLLAMA_URL,
    allow_markdown: bool = False,
    citations: list[dict[str, object]] | None = None,
) -> str:
    """Send grounded Gold prescription evidence to local MedGemma via Ollama."""
    if mode not in SYSTEM_PROMPTS:
        raise ValueError(f"Modo inválido: {mode}. Usa 'auditoria' o 'paciente'.")

    patient = patient or PatientContext()
    citations = citations if citations is not None else build_citations_from_analysis(analysis)
    context_text = format_clinical_context(analysis, patient, citations=citations)
    format_rule = (
        "Usa formato Markdown claro."
        if allow_markdown
        else "Responde SOLO en texto plano sin Markdown (NO uses asteriscos **, ni #, ni bloques de código; usa guiones - para listas)."
    )

    if mode == "auditoria":
        task = (
            "Genera un dictamen breve de auditoría farmacéutica con: "
            "1) Resumen de medicamentos detectados, "
            "2) Riesgos críticos (interacciones, duplicidades, geriatría, embarazo, boxed warnings), "
            "3) Acción recomendada para el médico/farmacéutico."
        )
    else:
        task = (
            "Explica al paciente en lenguaje claro: "
            "1) Para qué es cada medicamento de su fórmula, "
            "2) Qué alertas o combinaciones peligrosas se detectaron, "
            "3) Qué debe hacer hoy (si hay interacción contraindicada o alerta grave, consultar antes de tomarlos)."
        )

    body = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 600},
        "messages": [
            {"role": "system", "content": f"{SYSTEM_PROMPTS[mode]} {format_rule}"},
            {
                "role": "user",
                "content": f"{task}\n\nCONTEXTO VERIFICADO:\n{context_text}",
            },
        ],
    }

    req = urllib.request.Request(
        ollama_url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    content = strip_emojis(result["message"]["content"])
    if not allow_markdown:
        content = strip_markdown(content)
    return sanitize_unverified_citations(content, citations)


def _load_cases(path: Path = DEFAULT_CASES_PATH) -> dict[str, dict]:
    """Load editable JSON test cases if present."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _run_analysis_output(
    analysis: PrescriptionAnalysis,
    patient: PatientContext,
    unresolved: list[str] | None = None,
    run_ai: bool = False,
    mode_arg: str = "auditoria",
    allow_markdown: bool = False,
) -> None:
    """Print deterministic alerts and optionally invoke MedGemma."""
    if unresolved:
        print(f"No se encontraron en Vigente: {unresolved}")
    _print_deterministic_summary(analysis)

    citations = build_citations_from_analysis(analysis)
    if citations:
        print(f"\n=== 2. CITAS TEXTUALES VERIFICADAS ({len(citations)}) ===")
        for c in citations:
            url_txt = f" -> {c['url']}" if c.get("url") else ""
            print(f"  [{c['id']}] {c['fuente']} | {c['medicamento']}: \"{c['cita']}\"{url_txt}")

    if not run_ai:
        return

    modes = ["auditoria", "paciente"] if mode_arg == "ambos" else [mode_arg]
    for mode in modes:
        print(f"\n=== RESPUESTA MEDGEMMA:4B (MODO {mode.upper()}) ===")
        print(
            ask_medgemma(
                analysis,
                patient=patient,
                mode=mode,
                allow_markdown=allow_markdown,
                citations=citations,
            )
        )


def _interactive_loop(
    retriever,
    default_edad: int | None,
    default_embarazo: bool,
    run_ai: bool,
    mode_arg: str,
    allow_markdown: bool,
) -> None:
    """Interactive REPL to test free-text prescriptions immediately against Gold."""
    print("Modo interactivo (escribe 'salir' para terminar).")
    print("Ejemplo: escitalopram, domperidona, losartan 50, ibuprofeno 800")
    print(f"Paciente actual -> edad={default_edad}, embarazo={default_embarazo}")
    print("Puedes cambiar edad/embarazo escribiendo: edad=72  o  embarazo=si/no\n")

    edad = default_edad
    embarazo = default_embarazo

    while True:
        try:
            raw = input("Medicamentos> ").strip()
        except EOFError:
            break
        if not raw:
            continue
        if raw.lower() in {"salir", "exit", "quit", "q"}:
            break
        if raw.lower().startswith("edad="):
            val = raw.split("=", 1)[1].strip()
            edad = int(val) if val and val.lower() != "none" else None
            print(f"Edad actualizada: {edad}\n")
            continue
        if raw.lower().startswith("embarazo="):
            val = raw.split("=", 1)[1].strip().lower()
            embarazo = val in {"si", "sí", "true", "1", "s"}
            print(f"Embarazo actualizado: {embarazo}\n")
            continue

        patient = PatientContext(edad=edad, embarazo=embarazo)
        analysis, unresolved = retriever.analyze_text_prescription(raw, patient=patient)
        _run_analysis_output(
            analysis,
            patient=patient,
            unresolved=unresolved,
            run_ai=run_ai,
            mode_arg=mode_arg,
            allow_markdown=allow_markdown,
        )
        print()


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint to search CUMs, inspect rules, and test MedGemma interactively."""
    parser = argparse.ArgumentParser(description="Prueba de reglas Gold + MedGemma 4B")
    parser.add_argument("--caso", help="Nombre del caso en casos_prueba.json")
    parser.add_argument("--texto", help="Lista libre separada por comas (ej: 'warfarina, ibuprofeno')")
    parser.add_argument("--interactivo", action="store_true", help="Consola interactiva para escribir casos")
    parser.add_argument("--cums", nargs="+", help="Lista de CUMs en formato expedientecum-consecutivocum")
    parser.add_argument("--edad", type=int, default=None, help="Edad del paciente")
    parser.add_argument("--embarazo", action="store_true", help="Activar alertas de embarazo")
    parser.add_argument("--lactancia", action="store_true", help="Activar alertas de lactancia")
    parser.add_argument("--alergias", nargs="*", default=[], help="Alergias del paciente")
    parser.add_argument("--antecedentes", nargs="*", default=[], help="Antecedentes médicos del paciente")
    parser.add_argument("--modo", choices=["auditoria", "paciente", "ambos"], default="auditoria")
    parser.add_argument("--solo-reglas", action="store_true", help="Ejecuta solo Gold sin llamar a Ollama")
    parser.add_argument("--con-ia", action="store_true", help="En --texto o --interactivo, también llama a MedGemma")
    parser.add_argument("--markdown", action="store_true", help="Permite Markdown en la respuesta de MedGemma")
    parser.add_argument("--buscar", help="Busca CUMs vigentes por producto, principio activo o ATC")
    parser.add_argument("--casos-file", type=Path, default=DEFAULT_CASES_PATH)
    args = parser.parse_args(argv)

    from med.data_api.retriever import GoldClinicalRetriever

    retriever = GoldClinicalRetriever()
    if args.buscar:
        _search_cums(retriever, args.buscar)
        return

    if args.interactivo:
        _interactive_loop(
            retriever,
            default_edad=args.edad,
            default_embarazo=args.embarazo,
            run_ai=args.con_ia and not args.solo_reglas,
            mode_arg=args.modo,
            allow_markdown=args.markdown,
        )
        return

    if args.texto:
        patient = PatientContext(
            edad=args.edad,
            embarazo=args.embarazo,
            lactancia=args.lactancia,
            alergias=tuple(args.alergias),
            antecedentes=tuple(args.antecedentes),
        )
        analysis, unresolved = retriever.analyze_text_prescription(args.texto, patient=patient)
        _run_analysis_output(
            analysis,
            patient=patient,
            unresolved=unresolved,
            run_ai=args.con_ia and not args.solo_reglas,
            mode_arg=args.modo,
            allow_markdown=args.markdown,
        )
        return

    cases = _load_cases(args.casos_file)
    if args.cums:
        raw_cums = args.cums
        edad = args.edad
        embarazo = args.embarazo
        lactancia = args.lactancia
        alergias = tuple(args.alergias)
        antecedentes = tuple(args.antecedentes)
        text_case = None
    else:
        case_name = args.caso or "adulto_mayor_interaccion"
        if case_name not in cases:
            available = ", ".join(sorted(cases)) or "(ninguno)"
            raise KeyError(f"Caso '{case_name}' no encontrado. Disponibles: {available}")
        case = cases[case_name]
        print(f"Caso: {case_name} -> {case.get('descripcion', '')}\n")
        raw_cums = case.get("cums")
        text_case = case.get("texto")
        edad = args.edad if args.edad is not None else case.get("edad")
        embarazo = args.embarazo or bool(case.get("embarazo", False))
        lactancia = args.lactancia or bool(case.get("lactancia", False))
        alergias = tuple(args.alergias or case.get("alergias", []))
        antecedentes = tuple(args.antecedentes or case.get("antecedentes", []))

    patient = PatientContext(
        edad=edad,
        embarazo=embarazo,
        lactancia=lactancia,
        alergias=alergias,
        antecedentes=antecedentes,
    )
    if text_case and not raw_cums:
        analysis, unresolved = retriever.analyze_text_prescription(text_case, patient=patient)
    else:
        parsed_cums = [_parse_cum(c) for c in (raw_cums or [])]
        analysis = retriever.analyze_prescription(parsed_cums, patient=patient)
        unresolved = []

    _run_analysis_output(
        analysis,
        patient=patient,
        unresolved=unresolved,
        run_ai=not args.solo_reglas,
        mode_arg=args.modo,
        allow_markdown=args.markdown,
    )


if __name__ == "__main__":
    main()
