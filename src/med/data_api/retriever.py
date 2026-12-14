import difflib
import os
import re
import threading
import unicodedata
import urllib.error
import urllib.request
from med.contracts import (
    PatientContext,
    PrescriptionAnalysis,
    build_citations_from_analysis,
    classify_cima_teratogen as _classify_cima_teratogen,
    clean_url as _clean_url,
    verbatim_excerpt as _verbatim_excerpt,
)
from pathlib import Path

import pandas as pd

from med.config import GOLD_DIR

ATC_CODE_RE = re.compile(r"^[A-Z]\d{2}[A-Z]{2}\d{2}$")
CUM_CODE_RE = re.compile(r"^[0-9.]+-\d+$")

GENERIC_CHEM_STOPWORDS = {
    "ACIDO",
    "SOLUCION",
    "MEZCLA",
    "AGUA",
    "BASE",
    "SODIO",
    "POTASIO",
    "CALCIO",
    "HIERRO",
    "CLORURO",
    "SULFATO",
    "OXIDO",
    "GLUCOSA",
    "ETANOL",
    "ACEITE",
    "ALCOHOL",
    "VITAMINA",
    "MAGNESIO",
    "ZINC",
    "CARBONATO",
    "FOSFATO",
    "CITRATO",
}

CHAT_STOPWORDS = {
    "PACIENTE",
    "HOMBRE",
    "MUJER",
    "ANOS",
    "TOMA",
    "TOMAR",
    "TOMANDO",
    "RECETA",
    "FORMULA",
    "MEDICAMENTO",
    "MEDICAMENTOS",
    "TIENE",
    "PUEDE",
    "PUEDO",
    "DARLE",
    "MEZCLA",
    "MEZCLAR",
    "COMBINAR",
    "JUNTOS",
    "JUNTO",
    "RIESGO",
    "INTERACCION",
    "INTERACCIONES",
    "ALERTA",
    "ALERTAS",
    "DOLOR",
    "FIEBRE",
    "PRESION",
    "SANGRE",
    "TRATAMIENTO",
    "BUENAS",
    "HOLA",
    "GRACIAS",
    "SOBRE",
    "ENTRE",
    "DESDE",
    "HASTA",
    "PARA",
    "COMO",
    "ESTA",
    "ESTE",
    "TODO",
    "OTRO",
    "OTRA",
    "OTROS",
    "CUAL",
    "CUALES",
    "EXPLICA",
    "EXPLICAME",
    "EXPLICALE",
    "CAMBIO",
    "CAMBIAR",
    "ALTERNATIVA",
    "SEGURO",
    "SEGURA",
    "EFECTO",
    "EFECTOS",
    "ANTECEDENTE",
    "ANTECEDENTES",
    "ALERGIA",
    "ALERGIAS",
    "EMBARAZO",
    "LACTANCIA",
    "TABLETA",
    "TABLETAS",
    "CAPSULA",
    "CAPSULAS",
    "JARABE",
    "GOTAS",
    "CREMA",
    "SUSPENSION",
    "SOLUCION",
    "INYECTABLE",
    "COMPRIMIDOS",
    "GRAJEAS",
    "GRAGEAS",
}

ANTECEDENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "HIPERTENSION": ("HIPERTENSION", "HYPERTENSION", "BLOOD PRESSURE"),
    "ULCERA": ("ULCERA", "ULCER", "SANGRADO GASTROINTESTINAL", "GASTROINTESTINAL BLEEDING", "PEPTIC"),
    "GASTRITIS": ("ULCERA", "GASTROINTESTINAL", "STOMACH BLEEDING", "ULCER"),
    "HEMORRAGIA": ("HEMORRAGIA", "SANGRADO", "BLEEDING", "HEMORRHAGE"),
    "SANGRADO": ("SANGRADO", "HEMORRAGIA", "BLEEDING", "HEMORRHAGE"),
    "RENAL": ("RENAL", "RIÑON", "RINON", "KIDNEY"),
    "CARDIACA": ("INSUFICIENCIA CARDIACA", "HEART FAILURE", "CARDIAC", "ARRHYTHMIA", "ARRITMIA"),
    "HEPATICA": ("HEPATIC", "LIVER", "HEPATICA", "HIGADO"),
    "HIGADO": ("HEPATIC", "LIVER", "HEPATICA", "HIGADO"),
    "ASMA": ("ASMA", "ASTHMA", "BRONCHOSPASM"),
    "DIABETES": ("DIABETES", "HYPERGLYCEMIA", "HYPOGLYCEMIA", "BLOOD SUGAR"),
    "EPILEPSIA": ("EPILEP", "SEIZURE", "CONVULSION"),
    "GLAUCOMA": ("GLAUCOMA",),
    "HIPERKALEMIA": ("HIPERKALEMIA", "HYPERKALEMIA", "POTASSIUM"),
    "HIPONATREMIA": ("HIPONATREMIA", "HYPONATREMIA"),
}

ALLERGY_CLASS_SYNONYMS: dict[str, tuple[str, ...]] = {
    "AINE": ("IBUPROFENO", "NAPROXENO", "DICLOFENACO", "MELOXICAM", "ETORICOXIB", "CELECOXIB", "KETOPROFENO", "KETOROLACO", "PIROXICAM", "INDOMETACINA", "ACIDO ACETILSALICILICO", "ACIDO ACETIL SALICILICO", "ACETILSALICIL", "ASPIRINA", "SALICILAT", "NSAID", "ANTIINFLAMATORIO"),
    "AINES": ("IBUPROFENO", "NAPROXENO", "DICLOFENACO", "MELOXICAM", "ETORICOXIB", "CELECOXIB", "KETOPROFENO", "KETOROLACO", "PIROXICAM", "INDOMETACINA", "ACIDO ACETILSALICILICO", "ACIDO ACETIL SALICILICO", "ACETILSALICIL", "ASPIRINA", "SALICILAT", "NSAID", "ANTIINFLAMATORIO"),
    "AAS": ("ACIDO ACETILSALICILICO", "ACIDO ACETIL SALICILICO", "ACETILSALICIL", "ASPIRINA", "ASA "),
    "ASA": ("ACIDO ACETILSALICILICO", "ACIDO ACETIL SALICILICO", "ACETILSALICIL", "ASPIRINA", "ASA "),
    "ASPIRINA": ("ACIDO ACETILSALICILICO", "ACIDO ACETIL SALICILICO", "ACETILSALICIL", "ASPIRINA"),
    "SALICILATO": ("ACIDO ACETILSALICILICO", "ACIDO ACETIL SALICILICO", "ACETILSALICIL", "SALICILAT", "ASPIRINA"),
    "SALICILATOS": ("ACIDO ACETILSALICILICO", "ACIDO ACETIL SALICILICO", "ACETILSALICIL", "SALICILAT", "ASPIRINA"),
    "PENICILINA": ("PENICILINA", "AMOXICILINA", "AMPICILINA", "PIPERACILINA", "OXACILINA", "DICLOXACILINA", "BETALACTAM"),
    "PENICILINAS": ("PENICILINA", "AMOXICILINA", "AMPICILINA", "PIPERACILINA", "OXACILINA", "DICLOXACILINA", "BETALACTAM"),
    "CEFALOSPORINA": ("CEFALEXINA", "CEFAZOLINA", "CEFRADINA", "CEFTRIAXONA", "CEFUROXIMA", "CEFEPIMA", "CEFTAZIDIMA", "CEFIXIMA"),
    "CEFALOSPORINAS": ("CEFALEXINA", "CEFAZOLINA", "CEFRADINA", "CEFTRIAXONA", "CEFUROXIMA", "CEFEPIMA", "CEFTAZIDIMA", "CEFIXIMA"),
    "SULFA": ("SULFAMETOXAZOL", "SULFADIAZINA", "SULFASALAZINA", "SULFONAMID"),
    "SULFAS": ("SULFAMETOXAZOL", "SULFADIAZINA", "SULFASALAZINA", "SULFONAMID"),
    "DIPIRONA": ("DIPIRONA", "METAMIZOL"),
    "METAMIZOL": ("DIPIRONA", "METAMIZOL"),
    "PARACETAMOL": ("ACETAMINOFEN", "PARACETAMOL"),
    "ACETAMINOFEN": ("ACETAMINOFEN", "PARACETAMOL"),
}

ALLERGY_ATC_RULES: dict[str, tuple[tuple[str, ...], tuple[str, ...], str]] = {
    # alergia_norm -> (prefijos_directos_criticos, prefijos_reactividad_cruzada_precaucion, nota_cruzada)
    "AINE": (("M01A", "N02BA"), (), ""),
    "AINES": (("M01A", "N02BA"), (), ""),
    "AAS": (("N02BA",), (), ""),
    "ASA": (("N02BA",), (), ""),
    "ASPIRINA": (("N02BA",), (), ""),
    "SALICILATO": (("N02BA",), (), ""),
    "SALICILATOS": (("N02BA",), (), ""),
    "PENICILINA": (
        ("J01C",),
        ("J01DB", "J01DC", "J01DD", "J01DE", "J01DF", "J01DH"),
        "Posible reactividad cruzada entre betalactámicos; verificar severidad previa y cadena lateral.",
    ),
    "PENICILINAS": (
        ("J01C",),
        ("J01DB", "J01DC", "J01DD", "J01DE", "J01DF", "J01DH"),
        "Posible reactividad cruzada entre betalactámicos; verificar severidad previa y cadena lateral.",
    ),
    "CEFALOSPORINA": (
        ("J01DB", "J01DC", "J01DD", "J01DE"),
        ("J01C", "J01DH"),
        "Posible reactividad cruzada entre betalactámicos; verificar severidad previa y cadena lateral.",
    ),
    "CEFALOSPORINAS": (
        ("J01DB", "J01DC", "J01DD", "J01DE"),
        ("J01C", "J01DH"),
        "Posible reactividad cruzada entre betalactámicos; verificar severidad previa y cadena lateral.",
    ),
    "SULFA": (
        ("J01EB", "J01EC", "J01EE", "D06BA"),
        ("C03CA", "C03BA", "M01AH", "A10BB"),
        "Sulfonamida no antibiótica; el riesgo de reactividad cruzada es bajo, confirmar tipo de reacción previa.",
    ),
    "SULFAS": (
        ("J01EB", "J01EC", "J01EE", "D06BA"),
        ("C03CA", "C03BA", "M01AH", "A10BB"),
        "Sulfonamida no antibiótica; el riesgo de reactividad cruzada es bajo, confirmar tipo de reacción previa.",
    ),
    "OPIOIDE": (("N02A",), (), ""),
    "OPIOIDES": (("N02A",), (), ""),
}

HIGH_RISK_DUPLICITY_CLASSES: tuple[tuple[str, tuple[str, ...], str, str, str], ...] = (
    (
        "Anticoagulantes (ISMP)",
        ("B01AA", "B01AB", "B01AE", "B01AF", "B01AX05"),
        "CRITICA",
        "Doble anticoagulación detectada: riesgo grave de hemorragia mayor.",
        "Evitar administración simultánea salvo protocolo de terapia puente supervisado.",
    ),
    (
        "Opioides (ISMP)",
        ("N02A",),
        "CRITICA",
        "Doble opioide detectado: riesgo de sedación profunda, depresión respiratoria y sobredosis.",
        "Confirmar si corresponde a rotación/rescate supervisado; monitorizar frecuencia respiratoria y sedación.",
    ),
    (
        "AINEs sistémicos",
        ("M01A",),
        "PRECAUCION",
        "Doble AINE sistémico: aumenta toxicidad gastrointestinal, renal y cardiovascular sin eficacia adicional.",
        "Evitar combinación y mantener un solo AINE a la menor dosis efectiva.",
    ),
    (
        "Benzodiacepinas",
        ("N05BA", "N05CD", "N03AE01"),
        "PRECAUCION",
        "Doble benzodiacepina: riesgo aumentado de sedación, confusión, caídas y depresión respiratoria.",
        "Revisar indicación clínica y considerar desescalada a un único agente.",
    ),
)

CURATED_CRITICAL_INTERACTIONS: tuple[tuple[tuple[str, ...], tuple[str, ...], str, str, str], ...] = (
    (
        ("N02A",),
        ("N05BA", "N05CD", "N03AE01"),
        "CRITICA",
        "Uso concomitante de opioide y benzodiacepina: riesgo de sedación profunda, depresión respiratoria, coma y muerte.",
        "Evitar combinación si existen alternativas; si es indispensable, usar dosis mínimas y monitorizar.",
    ),
    (
        ("B01AB",),
        ("B01AA", "B01AF"),
        "CRITICA",
        "Uso concomitante de heparina/HBPM con warfarina o anticoagulante oral directo: riesgo elevado de hemorragia grave.",
        "Solo administrar juntos en terapia puente estrictamente monitorizada (INR/anti-Xa según corresponda).",
    ),
    (
        ("B01AB",),
        ("M01A", "B01AC"),
        "CRITICA",
        "Heparina/HBPM con AINE sistémico o antiagregante: aumento significativo del riesgo de sangrado.",
        "Evaluar beneficio/riesgo, valorar protección gástrica y vigilar signos de hemorragia.",
    ),
    (
        ("B05XA01",),
        ("C09A", "C09C", "C03DA"),
        "CRITICA",
        "Cloruro de potasio con IECA, ARA-II o antagonista de aldosterona: riesgo de hiperkalemia grave y arritmias.",
        "Monitorizar potasio sérico y función renal antes y durante la coadministración.",
    ),
    (
        ("L04AX03", "L01BA01"),
        ("M01A", "J01EE01"),
        "CRITICA",
        "Metotrexato con AINE sistémico o trimetoprim-sulfametoxazol: reduce eliminación de metotrexato con riesgo de toxicidad hematológica y renal grave.",
        "Evitar combinación o ajustar estrictamente con seguimiento estrecho de hemograma y función renal.",
    ),
    (
        ("J01XA01",),
        ("J01GB", "J01CR05"),
        "PRECAUCION",
        "Vancomicina con aminoglucósido o piperacilina-tazobactam: incremento del riesgo de nefrotoxicidad aguda.",
        "Monitorizar creatinina sérica, gasto urinario y niveles valle de vancomicina; evaluar alternativa.",
    ),
)

HIGH_RISK_LACTATION_ATCS: dict[str, str] = {
    "C01BD01": "Amiodarona: contraindicada/desaconsejada en lactancia por alto paso a leche y riesgo de toxicidad tiroidea y bradicardia en el lactante.",
    "N05AN01": "Litio: alto paso a leche materna con riesgo de toxicidad neonatal (hipotonía, letargia, hipotiroidismo); monitorizar estrictamente o evitar.",
    "R05DA04": "Codeína: riesgo de sedación grave y depresión respiratoria en el lactante (especialmente en metabolizadores ultrarrápidos CYP2D6).",
    "N02AJ06": "Combinación con codeína: riesgo de sedación grave y depresión respiratoria en el lactante por metabolización a morfina.",
    "N02AX02": "Tramadol: desaconsejado durante la lactancia por riesgo de sedación y depresión respiratoria en el lactante.",
    "N02AJ13": "Combinación con tramadol: desaconsejada durante la lactancia por riesgo de depresión respiratoria en el lactante.",
    "L01BA01": "Metotrexato: contraindicado en lactancia por riesgo de inmunosupresión y toxicidad citotóxica en el lactante.",
    "L04AX03": "Metotrexato: contraindicado en lactancia por riesgo de inmunosupresión y toxicidad citotóxica en el lactante.",
    "V10XA01": "Yodo-131: contraindicado en lactancia por captación tiroidea de radiación en el lactante.",
    "L04AX02": "Talidomida: contraindicada en lactancia por alto riesgo de toxicidad grave en el lactante.",
    "L04AX04": "Lenalidomida: contraindicada en lactancia por riesgo de toxicidad grave en el lactante.",
    "L04AX06": "Pomalidomida: contraindicada en lactancia por riesgo de toxicidad grave en el lactante.",
    "D10BA01": "Isotretinoína: contraindicada en lactancia por riesgo de toxicidad sistémica en el lactante.",
}

ACETAMINOPHEN_RE = re.compile(r"\b(?:ACETAMINOFEN|PARACETAMOL)\b")


def _is_topical_or_local_route(via: object) -> bool:
    """Return True if the administration route is primarily topical, ophthalmic, or otic."""
    v = _normalize_text(via)
    return any(tok in v for tok in ("TOPICA", "CUTANE", "OFTALM", "OPTIC", "OTIC", "DERM"))


def _has_acetaminophen(principio_norm: object, atc: str) -> bool:
    """Detect acetaminophen/paracetamol both as monotherapy and inside fixed combinations."""
    if atc in {"N02BE01", "N02BE51", "N02BE71", "N02AJ06", "N02AJ13"}:
        return True
    return bool(ACETAMINOPHEN_RE.search(_normalize_text(principio_norm)))


def _is_dispensable_row(row: pd.Series) -> bool:
    """Return True when a CUM is Vigente, Activo, and not a medical sample."""
    estado_reg = str(row.get("estadoregistro") or "")
    estado_cum = str(row.get("estadocum") or "")
    muestra = bool(row.get("muestramedica")) if pd.notna(row.get("muestramedica")) else False
    return estado_reg == "Vigente" and estado_cum == "Activo" and not muestra


DAILYMED_URL_TEMPLATE = "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}"

CIMA_TERATOGEN_CRIT_PAT = re.compile(r"^(?:[DX]\b|.*\([DX]\))", re.I)

PREGNANCY_NEG_BEFORE_PAT = re.compile(
    r"(?:not\s+known|unknown|whether|no\s+evidence|unlikely\s+to|not\s+expected\s+to"
    r"|does\s+not|do\s+not|has\s+not\s+been\s+shown\s+to|not\s+been\s+shown\s+to"
    r"|no\s+increased\s+risk\s+of|not\s+associated\s+with"
    r"|other\s+drugs\s+which\s+have\s+suspected)\s+(?:\w+\s+){0,8}$"
    r"|\bno\s+(?:significant\s+|known\s+|clear\s+)?$",
    re.I,
)
PREGNANCY_NEG_AFTER_PAT = re.compile(
    r"^\s*(?:is\s+not\s+known|has\s+not\s+been\s+established)",
    re.I,
)
PREGNANCY_CRITICAL_PAT = re.compile(
    r"EMBRYO-?FETAL\s+(?:TOXICIT\w*|HARM|DEATH|LETHAL\w*)"
    r"|TERMINATION\s+OF\s+PREGNANCY"
    r"|SEVERE\s+BIRTH\s+DEFECT\w*"
    r"|BIRTH\s+DEFECT\w*"
    r"|CAUSE\s+(?:FETAL\s+(?:HARM|DEATH)|CONGENITAL\s+(?:ANOMAL\w*|MALFORM\w*)|ABORTION)"
    r"|CONTRAINDICATED\s+(?:FOR\s+USE\s+)?(?:IN|DURING|TO)\s*[:;\s•\-]*\s*(?:(?:EARLY|LATE)\s+)?(?:PREGNAN\w*|WOMEN\s+(?:WHO\s+ARE\s+(?:OR\s+MAY\s+BECOME\s+)?PREGNAN\w*|CONTEMPLATING\s+PREGNANCY)|FEMALES\s+WHO\s+ARE\s+(?:OR\s+MAY\s+BECOME\s+)?PREGNAN\w*)"
    r"|PREGNANCY\b[^;\n]{0,55}\b(?:IS\s+)?CONTRAINDICATED\b"
    r"|DO\s+NOT\s+(?:USE|ADMINISTER|TAKE)\s+(?:IN|DURING|TO)\s+PREGNAN\w*"
    r"|SHOULD\s+NOT\s+BE\s+(?:USED|TAKEN|ADMINISTERED)\s+(?:BY|IN|DURING)\s+PREGNAN\w*"
    r"|(?<!NON-)(?<!NON)TERATOGEN(?:IC|ICITY|S?)\b",
    re.I,
)


def _normalize_cum_part(value: object) -> str:
    """Normalize an expediente or consecutivo CUM token by removing dots and whitespace."""
    if value is None or pd.isna(value):
        return ""
    return str(value).replace(".", "").strip()


def _detect_openfda_pregnancy_alert(ficha_row: pd.Series) -> dict[str, str] | None:
    """Detect critical embryo-fetal or pregnancy contraindications from openFDA label sections."""
    sources = (
        ("openFDA Boxed Warning", ficha_row.get("fda_boxed_warning")),
        ("openFDA Contraindicaciones", ficha_row.get("fda_contraindications")),
        ("openFDA Advertencias", ficha_row.get("fda_warnings")),
    )
    for fuente, raw_value in sources:
        if raw_value is None or pd.isna(raw_value):
            continue
        clean = " ".join(str(raw_value).split())
        for match in PREGNANCY_CRITICAL_PAT.finditer(clean):
            before = clean[max(0, match.start() - 55) : match.start()]
            after = clean[match.end() : min(len(clean), match.end() + 40)]
            if PREGNANCY_NEG_BEFORE_PAT.search(before) or PREGNANCY_NEG_AFTER_PAT.search(after):
                continue
            start = max(0, match.start() - 80)
            if start > 0:
                sp = clean.find(" ", start)
                if 0 <= sp < match.start():
                    start = sp + 1
            end = min(len(clean), match.end() + 280)
            if end < len(clean):
                sp = clean.rfind(" ", match.end(), end)
                if sp > match.end():
                    end = sp
            prefix = "..." if start > 0 else ""
            suffix = "..." if end < len(clean) else ""
            return {
                "fuente": fuente,
                "severidad": "CRITICA",
                "detalle": f"{prefix}{clean[start:end].strip()}{suffix}",
            }
    return None


def _split_atcs(row: pd.Series) -> list[str]:
    """Extract all ATC codes attached to a presentation row."""
    raw = row.get("atcs")
    if pd.notna(raw):
        return [c.strip() for c in str(raw).split(" | ") if c.strip()]
    primary = row.get("atc")
    return [str(primary).strip()] if pd.notna(primary) else []


def _truncate(text: object, max_chars: int = 900) -> str | None:
    """Trim long FDA label text cleanly for small local LLM context windows."""
    if text is None or pd.isna(text):
        return None
    clean = " ".join(str(text).split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def _snippet_around(text: object, keyword: str, radius: int = 140) -> str | None:
    """Extract a focused window around the matched keyword in clinical text."""
    if text is None or pd.isna(text):
        return None
    clean = " ".join(str(text).split())
    pos = _normalize_text(clean).find(keyword)
    if pos < 0:
        return _truncate(clean, radius * 2)
    start = max(0, pos - radius)
    end = min(len(clean), pos + len(keyword) + radius)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(clean) else ""
    return f"{prefix}{clean[start:end].strip()}{suffix}"


UNKNOWN_DRUG_QUERY_RE = re.compile(
    r"\b(?:PARA QUE SIRVE|QUE ES|QUE HACE|COMO SE TOMA|COMO FUNCIONA"
    r"|DOSIS DE|EFECTOS?(?: SECUNDARIOS| ADVERSOS)? DE"
    r"|CONTRAINDICACIONES DE|INDICACIONES DE|INTERACCIONES DE"
    r"|PUEDO TOMAR|PUEDE TOMAR|TOMAR|SIRVE)\s+(?:EL|LA|LOS|LAS|UN|UNA)?\s*([A-Z0-9]{4,})\b"
)

NON_DRUG_QUERY_WORDS = CHAT_STOPWORDS | {
    "ESTE", "ESTA", "ESTOS", "ESTAS", "ESO", "ESOS", "ESAS", "AQUELLO",
    "CADA", "TODO", "TODA", "TODOS", "TODAS", "AMBOS", "AMBAS", "ELLOS", "ELLAS",
    "FARMACO", "FARMACOS", "MEDICINA", "MEDICINAS", "ORDEN", "PRODUCTO", "PRODUCTOS",
    "PRINCIPIO", "ACTIVO", "COMPONENTE", "INGREDIENTE", "ACTUAL", "PRESCRITO",
    "FORMULADO", "RECETADO", "ANTERIOR", "SIGUIENTE", "PRIMERO", "SEGUNDO", "TERCERO",
    "ULTIMO", "NUEVO", "NUEVA", "GENERICO", "COMERCIAL", "PASTILLA", "PASTILLAS",
    "INYECCION", "INHALADOR", "POMADA", "UNGUENTO", "GEL", "AMP", "AMPOLLA",
    "ALIMENTO", "ALIMENTOS", "COMIDA", "AGUA", "LECHE", "DOCTOR", "MEDICO",
    "INFECCION", "GRIPA", "GRIPE", "TOS", "MAREOS", "MAREO", "NAUSEAS", "NAUSEA",
    "VOMITO", "DIARREA", "ESTREÑIMIENTO", "ESTRENIMIENTO", "INSOMNIO", "ANSIEDAD",
    "DEPRESION", "DIABETES", "HIPERTENSION", "ASMA", "ARTRITIS", "MIGRANA",
    "ALERGIAS", "ALERTA", "ALERTAS", "DUPLICIDAD", "INTERACCION", "INTERACCIONES",
    "MEZCLAR", "TOMAR", "USAR", "DARLE", "APLICAR", "INYECTAR", "SUSPENDER",
    "CAMBIAR", "REEMPLAZAR", "SIMILAR", "PARECIDO", "HORA", "HORAS", "DIA", "DIAS",
    "SEMANA", "SEMANAS", "MES", "MESES", "VEZ", "VECES", "NOCHE", "MANANA", "TARDE",
    "AYUNAS", "NINGUNO", "NINGUNA", "NADA", "ALGO", "MISMO", "MISMA", "JUNTOS",
    "JUNTAS", "SOLO", "SOLA", "CON", "SIN", "MAS", "MENOS", "MUCHO", "POCO",
    "SINTOMA", "SINTOMAS", "ENFERMEDAD", "PRUEBA", "CASO", "CASOS", "DOSIS",
    "COMBINACION", "COMBINACIONES", "TRATAMIENTOS", "FORMULAS", "ORDENES",
}


def _normalize_text(value: object) -> str:
    """Normalize free text to uppercase ASCII without accents or extra whitespace."""
    if value is None or pd.isna(value):
        return ""
    decomposed = unicodedata.normalize("NFKD", str(value))
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(ascii_only.upper().split())


class GoldClinicalRetriever:
    """Deterministic lookup and clinical rule evaluator over Gold Parquet tables."""

    def __init__(self, gold_dir: Path = GOLD_DIR) -> None:
        self.maestro = pd.read_parquet(gold_dir / "medicamentos_maestro.parquet")
        self.maestro["_exp_norm"] = self.maestro["expedientecum"].map(_normalize_cum_part)
        self.maestro["_cons_norm"] = self.maestro["consecutivocum"].map(_normalize_cum_part)
        self.ficha = pd.read_parquet(gold_dir / "atc_ficha_clinica.parquet")
        self.interacciones = pd.read_parquet(gold_dir / "atc_interacciones.parquet")
        self.duplicidades = pd.read_parquet(gold_dir / "atc_duplicidades.parquet")
        self.geriatria = pd.read_parquet(gold_dir / "atc_geriatria.parquet")

        self._ficha_by_atc = self.ficha.set_index("atc")
        self._url_live_cache: dict[str, bool] = {}
        self._url_cache_lock = threading.Lock()
        self._verify_urls_live = os.getenv("VERIFY_CIMA_URLS", "1").lower() not in {"0", "false", "no"}
        self._vigente = self.maestro[self.maestro["estadoregistro"] == "Vigente"].copy()
        self._vigente["_dispensable"] = (
            (self._vigente["estadocum"].astype(str) == "Activo")
            & (~self._vigente["muestramedica"].fillna(False).astype(bool))
        )
        self._vigente["_prod_norm"] = self._vigente["producto"].map(_normalize_text)
        self._vigente["_comp_norm"] = self._vigente["composicion_detalle"].map(_normalize_text)
        self._vigente["_ing_norm"] = self._vigente["principioactivo_norm"].fillna("")

        self._known_single_ingredients = set()
        self._known_two_word_ingredients = set()
        self._ingredient_counts: dict[str, int] = {}
        for val in self._vigente["_ing_norm"]:
            for part in str(val).split("+"):
                p = part.strip()
                if not p:
                    continue
                words = p.split()
                if len(words) >= 2:
                    self._known_two_word_ingredients.add(f"{words[0]} {words[1]}")
                first_w = words[0]
                if len(first_w) >= 5 and first_w not in GENERIC_CHEM_STOPWORDS:
                    self._known_single_ingredients.add(first_w)
                    self._ingredient_counts[first_w] = self._ingredient_counts.get(first_w, 0) + 1

        self._known_brands = set()
        for prod in self._vigente["_prod_norm"]:
            first = prod.split()[0] if prod else ""
            if len(first) >= 5 and first.isalpha() and first not in CHAT_STOPWORDS:
                self._known_brands.add(first)

        dci_df = self._vigente[
            self._vigente["principioactivo_norm"].notna()
            & (self._vigente["principioactivo_norm"].astype(str).str.strip() != "")
        ].copy()
        dci_df["_desc_norm"] = dci_df["descripcionatc"].map(_normalize_text)
        dci_df["_forma_norm"] = dci_df["formafarmaceutica"].map(_normalize_text)
        dci_df["_via_norm"] = dci_df["viaadministracion"].map(_normalize_text)
        dci_df["_pres_key"] = (
            dci_df["_forma_norm"] + "|" + dci_df["_via_norm"] + "|" + dci_df["_comp_norm"]
        )
        self._dci_catalog = (
            dci_df.groupby(["principioactivo_norm", "atc"], as_index=False)
            .agg(
                descripcionatc=("descripcionatc", "first"),
                _desc_norm=("_desc_norm", "first"),
                num_principios_activos=("num_principios_activos", "min"),
                num_presentaciones=("_pres_key", "nunique"),
                num_registros=("expedientecum", "count"),
                tiene_cima=("tiene_cima", "any"),
                tiene_fda=("tiene_fda", "any"),
            )
        )
        self._dci_catalog["_haystack"] = (
            self._dci_catalog["principioactivo_norm"].astype(str)
            + " "
            + self._dci_catalog["_desc_norm"].astype(str)
            + " "
            + self._dci_catalog["atc"].fillna("").astype(str)
        )

    def search_principios(self, query: str, limit: int = 12) -> list[dict[str, object]]:
        """Search unique active-ingredient (DCI) + ATC entries across Vigente records."""
        norm = _normalize_text(query)
        if len(norm) < 2:
            return []

        tokens = [t for t in re.findall(r"[A-Z0-9]+", norm) if len(t) >= 2]
        if not tokens:
            return []

        mask = pd.Series(True, index=self._dci_catalog.index)
        for tok in tokens:
            mask &= self._dci_catalog["_haystack"].str.contains(tok, regex=False)

        hits = self._dci_catalog[mask].copy()
        if hits.empty:
            return []

        phrase = " ".join(tokens)
        ing_s = hits["principioactivo_norm"].astype(str)
        desc_s = hits["_desc_norm"].astype(str)
        hits["_rank_exact"] = (ing_s == phrase).astype(int) * 4 + (desc_s == phrase).astype(int) * 2
        hits["_rank_prefix"] = (
            ing_s.str.startswith(phrase).astype(int) * 2
            + desc_s.str.startswith(phrase).astype(int)
        )
        hits["_rank_len"] = -ing_s.str.len()
        hits = hits.sort_values(
            [
                "_rank_exact",
                "_rank_prefix",
                "num_principios_activos",
                "tiene_cima",
                "tiene_fda",
                "num_presentaciones",
                "_rank_len",
                "principioactivo_norm",
            ],
            ascending=[False, False, True, False, False, False, False, True],
        ).head(limit)

        results = []
        for row in hits.itertuples(index=False):
            results.append(
                {
                    "principioactivo": str(row.principioactivo_norm),
                    "atc": str(row.atc) if pd.notna(row.atc) else "",
                    "descripcionatc": str(row.descripcionatc) if pd.notna(row.descripcionatc) else "",
                    "num_principios_activos": int(row.num_principios_activos),
                    "num_presentaciones": int(row.num_presentaciones),
                    "tiene_cima": bool(row.tiene_cima),
                    "tiene_fda": bool(row.tiene_fda),
                }
            )
        return results

    def get_presentaciones(
        self,
        atc: str,
        principioactivo: str | None = None,
        limit: int = 40,
    ) -> list[dict[str, object]]:
        """Return deduplicated generic presentations (form, route, strength) for an ATC/DCI."""
        atc_code = str(atc or "").strip().upper()
        if not atc_code:
            return []

        sub = self._vigente[self._vigente["atc"] == atc_code]
        if principioactivo:
            ing_norm = _normalize_text(principioactivo)
            filtered = sub[sub["principioactivo_norm"] == ing_norm]
            if not filtered.empty:
                sub = filtered

        if sub.empty:
            return []

        sub = sub.copy()
        sub["_forma_clean"] = sub["formafarmaceutica"].fillna("SIN FORMA ESPECIFICADA").astype(str).str.strip()
        sub["_via_clean"] = sub["viaadministracion"].fillna("SIN VÍA").astype(str).str.strip()
        sub["_comp_clean"] = sub["composicion_detalle"].fillna("").astype(str).str.strip()
        sub["_pres_key"] = (
            sub["_forma_clean"].map(_normalize_text)
            + "|"
            + sub["_via_clean"].map(_normalize_text)
            + "|"
            + sub["_comp_clean"].map(_normalize_text)
        )

        # Count how many Vigente commercial records share each generic presentation
        counts = sub.groupby("_pres_key").size().to_dict()
        ranked = sub.sort_values(
            ["_dispensable", "tiene_cima", "tiene_fda", "_forma_clean", "_via_clean", "_comp_clean"],
            ascending=[False, False, False, True, True, True],
        )
        dedup = ranked.drop_duplicates(subset=["_pres_key"]).sort_values(
            ["_forma_clean", "_via_clean", "_comp_clean"],
            ascending=[True, True, True],
        )

        results = []
        for _, row in dedup.head(limit).iterrows():
            forma = str(row["_forma_clean"])
            via = str(row["_via_clean"])
            comp = str(row["_comp_clean"] or row["principioactivo_norm"] or "")
            ing = str(row["principioactivo_norm"]) if pd.notna(row["principioactivo_norm"]) else ""
            results.append(
                {
                    "cum": f"{row['expedientecum']}-{row['consecutivocum']}",
                    "atc": atc_code,
                    "principioactivo": ing,
                    "descripcionatc": str(row["descripcionatc"]) if pd.notna(row["descripcionatc"]) else "",
                    "formafarmaceutica": forma,
                    "viaadministracion": via,
                    "composicion": comp,
                    "label": f"{forma} · {via} · {comp}",
                    "num_marcas": int(counts.get(row["_pres_key"], 1)),
                    "dispensable": bool(row["_dispensable"]),
                    "estadocum": str(row["estadocum"]) if pd.notna(row["estadocum"]) else "",
                    "muestramedica": bool(row["muestramedica"]) if pd.notna(row["muestramedica"]) else False,
                }
            )
        return results

    def search_vigente(self, query: str, limit: int = 12) -> list[dict[str, object]]:
        """Fast autocomplete search across Vigente presentations by name, ingredient, ATC, or CUM."""
        norm = _normalize_text(query)
        if len(norm) < 2:
            return []

        if CUM_CODE_RE.match(norm):
            exp, cons = norm.rsplit("-", 1)
            row = self.find_by_cum(exp, cons)
            if row is None:
                return []
            return [
                {
                    "cum": f"{row['expedientecum']}-{row['consecutivocum']}",
                    "producto": row["producto"],
                    "composicion": row["composicion_detalle"],
                    "atc": row["atc"],
                }
            ]

        tokens = [t for t in re.findall(r"[A-Z0-9]+", norm) if len(t) >= 2]
        if not tokens:
            return []

        haystack = (
            self._vigente["_prod_norm"]
            + " "
            + self._vigente["_ing_norm"]
            + " "
            + self._vigente["atc"].fillna("")
        )
        mask = pd.Series(True, index=self._vigente.index)
        for tok in tokens:
            mask &= haystack.str.contains(tok, regex=False)

        hits = self._vigente[mask].sort_values(
            ["_dispensable", "num_principios_activos", "tiene_cima", "producto"],
            ascending=[False, True, False, True],
        )
        seen_keys: set[tuple[str, str]] = set()
        results = []
        for row in hits.itertuples(index=False):
            dedup_key = (str(row.producto), str(row.composicion_detalle))
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            results.append(
                {
                    "cum": f"{row.expedientecum}-{row.consecutivocum}",
                    "producto": row.producto,
                    "composicion": row.composicion_detalle,
                    "atc": row.atc,
                }
            )
            if len(results) >= limit:
                break
        return results

    def extract_drugs_from_message(self, message: str) -> list[pd.Series]:
        """Detect mentioned drugs (CUM, ATC, ingredient names, or brands) in a free-text message."""
        norm = _normalize_text(message)
        if not norm:
            return []

        resolved: list[pd.Series] = []
        seen_cums: set[tuple[str, str]] = set()

        def _add_row(row: pd.Series | None) -> None:
            if row is None:
                return
            key = (str(row["expedientecum"]), str(row["consecutivocum"]))
            if key not in seen_cums:
                seen_cums.add(key)
                resolved.append(row)

        for cum_match in re.findall(r"\b[0-9.]+-\d+\b", norm):
            _add_row(self.find_by_cum(*cum_match.rsplit("-", 1)))

        for atc_match in re.findall(r"\b[A-Z]\d{2}[A-Z]{2}\d{2}\b", norm):
            hits = self._vigente[self._vigente["atc"] == atc_match]
            if not hits.empty:
                _add_row(hits.iloc[0])

        tokens = re.findall(r"[A-Z0-9]+", norm)
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            # Check two-word active ingredient + optional numeric strength (e.g. "ACIDO VALPROICO 500")
            if i + 1 < len(tokens):
                pair = f"{tok} {tokens[i + 1]}"
                if pair in self._known_two_word_ingredients:
                    query = pair
                    if i + 2 < len(tokens) and tokens[i + 2].isdigit():
                        query = f"{pair} {tokens[i + 2]}"
                        i += 1
                    _add_row(self.resolve_drug_text(query))
                    i += 2
                    continue

            if tok not in CHAT_STOPWORDS and (
                tok in self._known_single_ingredients or tok in self._known_brands
            ):
                query = tok
                if i + 1 < len(tokens) and tokens[i + 1].isdigit():
                    query = f"{tok} {tokens[i + 1]}"
                    i += 1
                _add_row(self.resolve_drug_text(query))
            i += 1

        return resolved

    def suggest_similar_principios(self, term: str, limit: int = 3) -> list[str]:
        """Suggest clean, high-frequency active-ingredient names from Gold for likely typos."""
        norm = _normalize_text(term)
        if len(norm) < 4:
            return []
        clean_candidates = [
            name
            for name in self._known_single_ingredients
            if name.isalpha() and self._ingredient_counts.get(name, 0) >= 3
        ]
        matches = difflib.get_close_matches(norm, clean_candidates, n=max(limit * 3, 6), cutoff=0.72)
        ranked = sorted(
            matches,
            key=lambda m: (
                round(difflib.SequenceMatcher(None, norm, m).ratio(), 2),
                self._ingredient_counts.get(m, 0),
            ),
            reverse=True,
        )
        # Filter out rare misspelled INVIMA variants when a dominant clean spelling exists
        top_clean: list[str] = []
        for name in ranked:
            if name not in top_clean:
                top_clean.append(name)
            if len(top_clean) >= limit:
                break
        return top_clean

    def find_unknown_drug_terms(
        self,
        message: str,
        known_meds: list[dict[str, object]] | None = None,
    ) -> list[str]:
        """Detect drug-lookup queries or bare drug-like typos referring to terms absent from Gold."""
        norm = _normalize_text(message)
        if not norm:
            return []

        known_text = " ".join(
            _normalize_text(
                f"{m.get('producto', '')} {m.get('principioactivo', '')} {m.get('descripcionatc', '')}"
            )
            for m in (known_meds or [])
        )
        unknown: list[str] = []
        seen: set[str] = set()

        def _consider(tok: str) -> None:
            if (
                not tok
                or tok in seen
                or tok.isdigit()
                or tok in NON_DRUG_QUERY_WORDS
                or ATC_CODE_RE.match(tok)
                or CUM_CODE_RE.match(tok)
                or tok in self._known_single_ingredients
                or tok in self._known_brands
                or (known_text and tok in known_text)
            ):
                return
            if any(tok in pair.split() for pair in self._known_two_word_ingredients):
                return
            seen.add(tok)
            unknown.append(tok)

        for match in UNKNOWN_DRUG_QUERY_RE.finditer(norm):
            _consider(match.group(1).strip())

        # Also catch bare 1-2 word typos like "inuprofn" or "ibuprofen" when no real drug was found
        if not unknown:
            raw_tokens = re.findall(r"[A-Z0-9]+", norm)
            if 1 <= len(raw_tokens) <= 2:
                has_known = any(
                    t in self._known_single_ingredients or t in self._known_brands
                    for t in raw_tokens
                )
                if not has_known:
                    for tok in raw_tokens:
                        if len(tok) >= 5:
                            _consider(tok)

        return unknown

    def _is_url_live(self, url: str | None) -> str | None:
        """Return url unless a live HTTP check confirms 404/410 (or other 4xx excluding 405/429)."""
        if not url:
            return None
        if not self._verify_urls_live:
            return url
        with self._url_cache_lock:
            cached = self._url_live_cache.get(url)
        if cached is not None:
            return url if cached else None
        req = urllib.request.Request(
            url,
            method="HEAD",
            headers={"User-Agent": "MedIA/1.0"},
        )
        ok = True
        try:
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                ok = int(getattr(resp, "status", 200)) < 400
        except urllib.error.HTTPError as exc:
            if exc.code in {405, 429} or exc.code >= 500:
                ok = True
            else:
                ok = False
            with self._url_cache_lock:
                self._url_live_cache[url] = ok
            return url if ok else None
        except Exception:
            # Offline / sandbox / transient DNS error: keep URL without poisoning cache
            return url
        with self._url_cache_lock:
            self._url_live_cache[url] = ok
        return url if ok else None

    def _urls_for_atc(self, atc: str) -> dict[str, str | None]:
        """Return verified external monograph URLs (CIMA PDFs and DailyMed FDA) for an ATC."""
        if not atc or atc not in self._ficha_by_atc.index:
            return {"url_fictec_cima": None, "url_prosp_cima": None, "url_fda_dailymed": None}
        f = self._ficha_by_atc.loc[atc]
        return {
            "url_fictec_cima": self._is_url_live(_clean_url(f["url_fictec_cima"])),
            "url_prosp_cima": self._is_url_live(_clean_url(f["url_prosp_cima"])),
            "url_fda_dailymed": (
                DAILYMED_URL_TEMPLATE.format(set_id=str(f["fda_set_id"]))
                if pd.notna(f["fda_set_id"])
                else None
            ),
        }

    def find_by_cum(self, expedientecum: str, consecutivocum: str) -> pd.Series | None:
        """Look up a single presentation by (expedientecum, consecutivocum), ignoring dots."""
        exp_norm = _normalize_cum_part(expedientecum)
        cons_norm = _normalize_cum_part(consecutivocum)
        if not exp_norm or not cons_norm:
            return None
        mask = (self.maestro["_exp_norm"] == exp_norm) & (
            self.maestro["_cons_norm"] == cons_norm
        )
        hits = self.maestro[mask]
        if hits.empty:
            return None
        return hits.iloc[0]

    def resolve_drug_text(self, query: str) -> pd.Series | None:
        """Resolve a free-text drug name, brand, dose, ATC, or CUM to the best Vigente match."""
        norm = _normalize_text(query)
        if not norm:
            return None

        if CUM_CODE_RE.match(norm):
            exp, cons = norm.rsplit("-", 1)
            return self.find_by_cum(exp, cons)

        if ATC_CODE_RE.match(norm):
            hits = self._vigente[self._vigente["atc"] == norm]
            return hits.iloc[0] if not hits.empty else None

        tokens = re.findall(r"[A-Z0-9]+", norm)
        unit_noise = {"MG", "G", "MCG", "ML", "UI", "TABLETA", "TABLETAS", "CAPSULA", "CAPSULAS"}
        word_tokens = [t for t in tokens if not t.isdigit() and t not in unit_noise]
        num_tokens = [t for t in tokens if t.isdigit()]
        if not word_tokens:
            return None

        haystack = (
            self._vigente["_prod_norm"]
            + " "
            + self._vigente["_ing_norm"]
            + " "
            + self._vigente["atc"].fillna("")
        )
        mask = pd.Series(True, index=self._vigente.index)
        for tok in word_tokens:
            mask &= haystack.str.contains(tok, regex=False)

        candidates = self._vigente[mask]
        if candidates.empty:
            return None

        word_phrase = " ".join(word_tokens)
        best_idx = None
        best_score = -1

        for idx, row in candidates.iterrows():
            ing = str(row["_ing_norm"])
            prod = str(row["_prod_norm"])
            comp = str(row["_comp_norm"])
            score = 0

            if ing == word_phrase:
                score += 400
            elif any(part.strip() == word_phrase for part in ing.split("+")):
                score += 350
            elif ing.startswith(word_phrase):
                score += 300
            elif any(part.strip().startswith(word_phrase) for part in ing.split("+")):
                score += 260

            if prod.startswith(word_phrase):
                score += 250
            elif re.search(rf"\b{re.escape(word_phrase)}\b", prod):
                score += 120

            if len(word_tokens) == 1 and int(row["num_principios_activos"]) == 1:
                score += 150
            elif int(row["num_principios_activos"]) > len(word_tokens):
                score -= 40

            for num in num_tokens:
                if re.search(rf"\b{re.escape(num)}\b", comp) or re.search(
                    rf"\b{re.escape(num)}\b", prod
                ):
                    score += 100

            if row["tiene_cima"] or row["tiene_fda"]:
                score += 30
            if bool(row.get("_dispensable", False)):
                score += 40

            if score > best_score:
                best_score = score
                best_idx = idx

        return self._vigente.loc[best_idx] if best_idx is not None else None

    def analyze_text_prescription(
        self,
        text: str,
        patient: PatientContext | None = None,
    ) -> tuple[PrescriptionAnalysis, list[str]]:
        """Parse comma/newline/plus-separated drug names and run clinical analysis."""
        items = [part.strip() for part in re.split(r"[,;\n]+", text) if part.strip()]
        cums: list[tuple[str, str]] = []
        unresolved: list[str] = []

        for item in items:
            row = self.resolve_drug_text(item)
            if row is None:
                unresolved.append(item)
                continue
            cums.append((str(row["expedientecum"]), str(row["consecutivocum"])))

        return self.analyze_prescription(cums, patient=patient), unresolved

    def analyze_prescription(
        self,
        cums: list[tuple[str, str]],
        patient: PatientContext | None = None,
        prefer_dci: bool = False,
    ) -> PrescriptionAnalysis:
        """Evaluate interactions, duplicities, age/pregnancy alerts, and clinical context."""
        patient = patient or PatientContext()
        result = PrescriptionAnalysis()

        med_atcs: list[tuple[str, str]] = []
        seen_atcs: dict[str, str] = {}
        med_meta: list[dict[str, object]] = []

        for exp, cons in cums:
            row = self.find_by_cum(exp, cons)
            if row is None:
                result.no_encontrados.append((exp, cons))
                continue

            atcs = _split_atcs(row)
            primary_atc = str(row["atc"]) if pd.notna(row["atc"]) else ""
            ing_name = (
                str(row["principioactivo_norm"]).strip()
                if pd.notna(row["principioactivo_norm"]) and str(row["principioactivo_norm"]).strip()
                else str(row["producto"])
            )
            forma_name = (
                str(row["formafarmaceutica"]).strip()
                if pd.notna(row["formafarmaceutica"]) and str(row["formafarmaceutica"]).strip()
                else ""
            )
            if prefer_dci:
                label = f"{ing_name} ({primary_atc})" if primary_atc else ing_name
            else:
                label = f"{row['producto']} ({exp}-{cons})"
            urls = self._urls_for_atc(primary_atc)
            is_topical = _is_topical_or_local_route(row["viaadministracion"])
            has_apap = _has_acetaminophen(row["principioactivo_norm"], primary_atc)
            estado_cum = str(row["estadocum"]) if pd.notna(row["estadocum"]) else ""
            es_muestra = bool(row["muestramedica"]) if pd.notna(row["muestramedica"]) else False

            result.medicamentos.append(
                {
                    "cum": f"{exp}-{cons}",
                    "label": label,
                    "principioactivo": ing_name,
                    "formafarmaceutica": forma_name,
                    "producto": row["producto"],
                    "registrosanitario": row["registrosanitario"],
                    "estadoregistro": row["estadoregistro"],
                    "estadocum": estado_cum,
                    "muestramedica": es_muestra,
                    "atc": row["atc"],
                    "descripcionatc": row["descripcionatc"],
                    "composicion_detalle": row["composicion_detalle"],
                    "viaadministracion": row["viaadministracion"],
                    "es_venta_libre": bool(row["es_venta_libre"]),
                    "alerta_conduccion_cima": bool(row["alerta_conduccion_cima"]),
                    "boxed_warning_fda": bool(row["boxed_warning_fda"]),
                    "prefer_dci": prefer_dci,
                    **urls,
                }
            )
            med_meta.append(
                {
                    "label": label,
                    "atcs": atcs,
                    "primary_atc": primary_atc,
                    "is_topical": is_topical,
                    "has_apap": has_apap,
                }
            )
            for code in atcs:
                med_atcs.append((code, label))
                seen_atcs.setdefault(code, label)

            if patient.alergias:
                searchable_med = " ".join(
                    [
                        _normalize_text(row["producto"]),
                        _normalize_text(row["principioactivo_norm"]),
                        _normalize_text(row["descripcionatc"]),
                    ]
                )
                seen_allergy_pairs: set[str] = set()
                for allergy in patient.alergias:
                    al_norm = _normalize_text(allergy)
                    if not al_norm or al_norm in seen_allergy_pairs:
                        continue
                    terms = ALLERGY_CLASS_SYNONYMS.get(al_norm, (al_norm,))
                    matched_term = next((t for t in terms if t in searchable_med), None)
                    direct_prefixes, cross_prefixes, cross_note = ALLERGY_ATC_RULES.get(
                        al_norm, ((), (), "")
                    )
                    direct_atc = next(
                        (
                            c
                            for c in atcs
                            if any(c.startswith(p) for p in direct_prefixes)
                        ),
                        None,
                    )
                    cross_atc = next(
                        (
                            c
                            for c in atcs
                            if any(c.startswith(p) for p in cross_prefixes)
                        ),
                        None,
                    )
                    if matched_term or direct_atc:
                        seen_allergy_pairs.add(al_norm)
                        result.alertas_alergias.append(
                            {
                                "medicamento": label,
                                "alergia": allergy,
                                "coincidencia": matched_term or f"ATC {direct_atc}",
                                "severidad": "CRITICA",
                                "detalle": "Coincidencia directa con alergia registrada.",
                            }
                        )
                    elif cross_atc:
                        seen_allergy_pairs.add(al_norm)
                        result.alertas_alergias.append(
                            {
                                "medicamento": label,
                                "alergia": allergy,
                                "coincidencia": f"reactividad cruzada (ATC {cross_atc})",
                                "severidad": "PRECAUCION",
                                "detalle": cross_note,
                            }
                        )

        # Pairwise interaction & duplicity checks (CIMA + curated ISMP/ingredient safety rules)
        seen_inter_keys: set[tuple[str, str, str]] = set()
        seen_inter_pairs: set[tuple[str, str]] = set()
        seen_dup_keys: set[tuple[str, str, str]] = set()
        seen_dup_pairs: set[tuple[str, str]] = set()

        for code_a, label_a in med_atcs:
            inter_rules = self.interacciones[self.interacciones["atc"] == code_a]
            for _, rule in inter_rules.iterrows():
                target_prefix = str(rule["atc_interaccion"])
                for code_b, label_b in med_atcs:
                    if label_a == label_b:
                        continue
                    if code_b.startswith(target_prefix):
                        pair_key = tuple(sorted((label_a, label_b)))
                        key = pair_key + (str(rule["efecto_interaccion"]),)
                        if key not in seen_inter_keys:
                            seen_inter_keys.add(key)  # type: ignore[arg-type]
                            seen_inter_pairs.add(pair_key)  # type: ignore[arg-type]
                            result.interacciones.append(
                                {
                                    "medicamento_a": label_a,
                                    "atc_a": code_a,
                                    "medicamento_b": label_b,
                                    "atc_b": code_b,
                                    "regla_atc": target_prefix,
                                    "fuente": "CIMA",
                                    "severidad": "CRITICA",
                                    "efecto": rule["efecto_interaccion"],
                                    "recomendacion": rule["recomendacion_interaccion"],
                                }
                            )

            dup_rules = self.duplicidades[self.duplicidades["atc"] == code_a]
            for _, rule in dup_rules.iterrows():
                target_prefix = str(rule["atc_duplicidad"])
                for code_b, label_b in med_atcs:
                    if label_a == label_b:
                        continue
                    if code_b.startswith(target_prefix):
                        pair_key = tuple(sorted((label_a, label_b)))
                        key = pair_key + (target_prefix,)
                        if key not in seen_dup_keys:
                            seen_dup_keys.add(key)  # type: ignore[arg-type]
                            seen_dup_pairs.add(pair_key)  # type: ignore[arg-type]
                            result.duplicidades.append(
                                {
                                    "medicamento_a": label_a,
                                    "medicamento_b": label_b,
                                    "grupo_duplicidad": rule["descripcion_atc_duplicidad"],
                                    "fuente": "CIMA",
                                    "severidad": "PRECAUCION",
                                    "efecto": rule["efecto_duplicidad"],
                                    "recomendacion": rule["recomendacion_duplicidad"],
                                }
                            )

        # Deterministic P0 fallbacks: hidden acetaminophen, high-risk classes, and ISMP interactions
        for i in range(len(med_meta)):
            ma = med_meta[i]
            for j in range(i + 1, len(med_meta)):
                mb = med_meta[j]
                if ma["label"] == mb["label"]:
                    continue
                pair_key = tuple(sorted((str(ma["label"]), str(mb["label"]))))

                # Hidden/explicit acetaminophen/paracetamol duplication across mono + combinations
                if ma["has_apap"] and mb["has_apap"] and pair_key not in seen_dup_pairs:
                    seen_dup_pairs.add(pair_key)  # type: ignore[arg-type]
                    result.duplicidades.append(
                        {
                            "medicamento_a": ma["label"],
                            "medicamento_b": mb["label"],
                            "grupo_duplicidad": "Acetaminofén / Paracetamol (riesgo hepático)",
                            "fuente": "Regla farmacológica (principio activo)",
                            "severidad": "CRITICA",
                            "efecto": "Duplicidad de acetaminofén/paracetamol: riesgo de hepatotoxicidad por dosis acumulada (>4 g/día en adultos).",
                            "recomendacion": "Consolidar o ajustar dosis total diaria entre todos los productos que contengan acetaminofén/paracetamol.",
                        }
                    )

                # High-risk pharmacological class duplicities
                if pair_key not in seen_dup_pairs:
                    for grp_name, prefixes, sev, efecto, recom in HIGH_RISK_DUPLICITY_CLASSES:
                        skip_topical = "M01A" in prefixes
                        if skip_topical and (ma["is_topical"] or mb["is_topical"]):
                            continue
                        hit_a = any(c.startswith(p) for c in ma["atcs"] for p in prefixes)
                        hit_b = any(c.startswith(p) for c in mb["atcs"] for p in prefixes)
                        if hit_a and hit_b:
                            seen_dup_pairs.add(pair_key)  # type: ignore[arg-type]
                            result.duplicidades.append(
                                {
                                    "medicamento_a": ma["label"],
                                    "medicamento_b": mb["label"],
                                    "grupo_duplicidad": grp_name,
                                    "fuente": "Guía ISMP (alto riesgo)",
                                    "severidad": sev,
                                    "efecto": efecto,
                                    "recomendacion": recom,
                                }
                            )
                            break

                # Curated critical ISMP interactions when CIMA has no direct pair rule
                if pair_key not in seen_inter_pairs:
                    for pref_a, pref_b, sev, efecto, recom in CURATED_CRITICAL_INTERACTIONS:
                        skip_topical = "M01A" in pref_a or "M01A" in pref_b
                        match_ab = any(c.startswith(p) for c in ma["atcs"] for p in pref_a) and any(
                            c.startswith(p) for c in mb["atcs"] for p in pref_b
                        )
                        match_ba = any(c.startswith(p) for c in mb["atcs"] for p in pref_a) and any(
                            c.startswith(p) for c in ma["atcs"] for p in pref_b
                        )
                        if not (match_ab or match_ba):
                            continue
                        if skip_topical:
                            if (
                                (any(c.startswith("M01A") for c in ma["atcs"]) and ma["is_topical"])
                                or (any(c.startswith("M01A") for c in mb["atcs"]) and mb["is_topical"])
                            ):
                                continue
                        seen_inter_pairs.add(pair_key)  # type: ignore[arg-type]
                        result.interacciones.append(
                            {
                                "medicamento_a": ma["label"],
                                "atc_a": ma["primary_atc"],
                                "medicamento_b": mb["label"],
                                "atc_b": mb["primary_atc"],
                                "regla_atc": f"{pref_a[0]} <-> {pref_b[0]}",
                                "fuente": "Guía ISMP/FDA (alto riesgo)",
                                "severidad": sev,
                                "efecto": efecto,
                                "recomendacion": recom,
                            }
                        )
                        break

        # Per-ATC clinical monographs + patient-specific alerts
        norm_antecedents = [(_normalize_text(a), a) for a in patient.antecedentes if _normalize_text(a)]
        for code, label in seen_atcs.items():
            ger_rows = self.geriatria[self.geriatria["atc"] == code]
            if patient.edad is not None and patient.edad >= 65:
                for _, ger in ger_rows.iterrows():
                    alerta_txt = (
                        str(ger["alerta_geriatria"]).strip()
                        if pd.notna(ger["alerta_geriatria"]) and str(ger["alerta_geriatria"]).strip()
                        else (
                            str(ger["riesgo_geriatria"]).strip()
                            if pd.notna(ger["riesgo_geriatria"]) and str(ger["riesgo_geriatria"]).strip()
                            else "Precaución en adulto mayor"
                        )
                    )
                    riesgo_txt = (
                        str(ger["riesgo_geriatria"]).strip()
                        if pd.notna(ger["riesgo_geriatria"])
                        else ""
                    )
                    recom_txt = (
                        str(ger["recomendacion_geriatria"]).strip()
                        if pd.notna(ger["recomendacion_geriatria"])
                        else "Revisar relación beneficio/riesgo."
                    )
                    result.alertas_geriatria.append(
                        {
                            "medicamento": label,
                            "atc": code,
                            "alerta": alerta_txt,
                            "riesgo": riesgo_txt,
                            "recomendacion": recom_txt,
                        }
                    )

            f = self._ficha_by_atc.loc[code] if code in self._ficha_by_atc.index else None

            if norm_antecedents:
                fda_contra = _normalize_text(f["fda_contraindications"]) if f is not None else ""
                fda_warn = _normalize_text(f["fda_warnings"]) if f is not None else ""
                fda_box = _normalize_text(f["fda_boxed_warning"]) if f is not None else ""
                seen_ant: set[tuple[str, str]] = set()

                for ant_norm, ant_orig in norm_antecedents:
                    kws = {ant_norm}
                    for stem, mapped in ANTECEDENT_KEYWORDS.items():
                        if stem in ant_norm:
                            kws.update(mapped)

                    for _, ger in ger_rows.iterrows():
                        ger_text = _normalize_text(
                            f"{ger['alerta_geriatria']} {ger['riesgo_geriatria']}"
                        )
                        if any(kw in ger_text for kw in kws):
                            key = (label, f"cima:{ger['alerta_geriatria']}")
                            if key not in seen_ant:
                                seen_ant.add(key)
                                result.alertas_antecedentes.append(
                                    {
                                        "medicamento": label,
                                        "atc": code,
                                        "antecedente": ant_orig,
                                        "fuente": "CIMA",
                                        "detalle": f"{ger['alerta_geriatria']} -> {ger['recomendacion_geriatria']}",
                                    }
                                )

                    if f is not None:
                        for source_name, field_norm, raw_field in (
                            ("openFDA Contraindicaciones", fda_contra, f["fda_contraindications"]),
                            ("openFDA Boxed Warning", fda_box, f["fda_boxed_warning"]),
                            ("openFDA Advertencias", fda_warn, f["fda_warnings"]),
                        ):
                            matched_kw = next((kw for kw in kws if field_norm and kw in field_norm), None)
                            if matched_kw:
                                key = (label, source_name)
                                if key not in seen_ant:
                                    seen_ant.add(key)
                                    result.alertas_antecedentes.append(
                                        {
                                            "medicamento": label,
                                            "atc": code,
                                            "antecedente": ant_orig,
                                            "fuente": source_name,
                                            "detalle": _snippet_around(raw_field, matched_kw),
                                        }
                                    )
                                break

            lact_note = HIGH_RISK_LACTATION_ATCS.get(code) if patient.lactancia else None
            if lact_note:
                result.alertas_lactancia.append(
                    {
                        "medicamento": label,
                        "atc": code,
                        "fuente": "Guía clínica (alto riesgo lactancia)",
                        "severidad": "CRITICA",
                        "detalle": lact_note,
                    }
                )

            if f is None:
                continue

            if patient.embarazo:
                if pd.notna(f["teratogenia_cima"]):
                    terat_txt = str(f["teratogenia_cima"])
                    result.alertas_embarazo.append(
                        {
                            "medicamento": label,
                            "atc": code,
                            "fuente": "CIMA",
                            "severidad": _classify_cima_teratogen(terat_txt),
                            "teratogenia_cima": terat_txt,
                        }
                    )
                else:
                    fda_preg = _detect_openfda_pregnancy_alert(f)
                    if fda_preg is not None:
                        result.alertas_embarazo.append(
                            {
                                "medicamento": label,
                                "atc": code,
                                "fuente": fda_preg["fuente"],
                                "severidad": fda_preg["severidad"],
                                "teratogenia_cima": fda_preg["detalle"],
                            }
                        )

            if patient.lactancia and not lact_note:
                preg_full = _normalize_text(f["fda_pregnancy"])
                warn_full = _normalize_text(f["fda_warnings"])
                lact_kw = next(
                    (k for k in ("LACTAT", "NURSING", "BREASTFEED", "BREAST MILK") if k in preg_full),
                    None,
                )
                if lact_kw:
                    result.alertas_lactancia.append(
                        {
                            "medicamento": label,
                            "atc": code,
                            "fuente": "openFDA",
                            "severidad": "PRECAUCION",
                            "detalle": _snippet_around(f["fda_pregnancy"], lact_kw, radius=150),
                        }
                    )
                else:
                    warn_kw = next(
                        (k for k in ("LACTAT", "BREASTFEED", "NURSING MOTHER") if k in warn_full),
                        None,
                    )
                    if warn_kw:
                        result.alertas_lactancia.append(
                            {
                                "medicamento": label,
                                "atc": code,
                                "fuente": "openFDA Advertencias",
                                "severidad": "PRECAUCION",
                                "detalle": _snippet_around(f["fda_warnings"], warn_kw, radius=150),
                            }
                        )

            urls = self._urls_for_atc(code)
            result.fichas_clinicas.append(
                {
                    "atc": code,
                    "medicamento": label,
                    "fuente_clinica": f["fuente_clinica"],
                    **urls,
                    "teratogenia_cima": None if pd.isna(f["teratogenia_cima"]) else f["teratogenia_cima"],
                    "fda_boxed_warning": _truncate(f["fda_boxed_warning"], 500),
                    "fda_indications": _truncate(f["fda_indications_and_usage"], 600),
                    "fda_contraindications": _truncate(f["fda_contraindications"], 500),
                    "fda_drug_interactions": _truncate(f["fda_drug_interactions"], 600),
                }
            )

        result.fuentes = self.build_sources(result)
        return result

    def _source_entry_from_med(self, med: dict[str, object]) -> dict[str, object]:
        """Build a ChatGPT/Gemini-style source citation item for a medication."""
        enlaces = []
        if med.get("url_fictec_cima"):
            enlaces.append(
                {"label": "Ficha Técnica CIMA (PDF)", "url": med["url_fictec_cima"], "tipo": "cima"}
            )
        if med.get("url_prosp_cima"):
            enlaces.append(
                {"label": "Prospecto CIMA (PDF)", "url": med["url_prosp_cima"], "tipo": "cima"}
            )
        if med.get("url_fda_dailymed"):
            enlaces.append(
                {"label": "Etiqueta FDA (DailyMed)", "url": med["url_fda_dailymed"], "tipo": "fda"}
            )
        titulo = (
            med.get("principioactivo") or med["producto"]
            if med.get("prefer_dci")
            else med["producto"]
        )
        return {
            "titulo": titulo,
            "cum": med["cum"],
            "atc": med["atc"],
            "registrosanitario": med.get("registrosanitario"),
            "composicion": med.get("composicion_detalle"),
            "enlaces": enlaces,
        }

    def build_sources(
        self,
        analysis: PrescriptionAnalysis,
        extra_text: str | None = None,
    ) -> list[dict[str, object]]:
        """Build deduplicated verified source cards for prescribed and mentioned drugs."""
        sources: list[dict[str, object]] = []
        seen_atcs: set[str] = set()

        for med in analysis.medicamentos:
            atc = str(med.get("atc") or "")
            if atc:
                seen_atcs.add(atc)
            sources.append(self._source_entry_from_med(med))

        if extra_text:
            for row in self.extract_drugs_from_message(extra_text):
                atc = str(row["atc"]) if pd.notna(row["atc"]) else ""
                if atc and atc in seen_atcs:
                    continue
                if atc:
                    seen_atcs.add(atc)
                med_dict = {
                    "producto": row["producto"],
                    "cum": f"{row['expedientecum']}-{row['consecutivocum']}",
                    "atc": atc,
                    "registrosanitario": row["registrosanitario"],
                    "composicion_detalle": row["composicion_detalle"],
                    **self._urls_for_atc(atc),
                }
                sources.append(self._source_entry_from_med(med_dict))

        return sources

    def get_ficha_detail(self, atc: str) -> dict[str, object] | None:
        """Return full clinical monograph from atc_ficha_clinica for an ATC code."""
        code = str(atc).strip().upper()
        if code not in self._ficha_by_atc.index:
            return None
        f = self._ficha_by_atc.loc[code]
        return {
            "atc": code,
            "descripcionatc_invima": None if pd.isna(f["descripcionatc_invima"]) else str(f["descripcionatc_invima"]),
            "fuente_clinica": None if pd.isna(f["fuente_clinica"]) else str(f["fuente_clinica"]),
            "rxnorm_name": None if pd.isna(f["rxnorm_name"]) else str(f["rxnorm_name"]),
            "unii": None if pd.isna(f["unii"]) else str(f["unii"]),
            "teratogenia_cima": None if pd.isna(f["teratogenia_cima"]) else str(f["teratogenia_cima"]),
            "biomarcadores_cima": None if pd.isna(f["biomarcadores_cima"]) else str(f["biomarcadores_cima"]),
            **self._urls_for_atc(code),
            "fda_indications": _truncate(f["fda_indications_and_usage"], 1500),
            "fda_dosage": _truncate(f["fda_dosage_and_administration"], 1200),
            "fda_contraindications": _truncate(f["fda_contraindications"], 1200),
            "fda_boxed_warning": _truncate(f["fda_boxed_warning"], 1200),
            "fda_drug_interactions": _truncate(f["fda_drug_interactions"], 1500),
        }
