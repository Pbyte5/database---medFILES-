"""Backward-compatible re-export shim; canonical implementation lives in med.data_api.retriever."""

from med.data_api.retriever import (
    ALLERGY_ATC_RULES,
    ALLERGY_CLASS_SYNONYMS,
    CURATED_CRITICAL_INTERACTIONS,
    DAILYMED_URL_TEMPLATE,
    HIGH_RISK_DUPLICITY_CLASSES,
    HIGH_RISK_LACTATION_ATCS,
    GoldClinicalRetriever,
    PatientContext,
    PrescriptionAnalysis,
    _classify_cima_teratogen,
    _clean_url,
    _detect_openfda_pregnancy_alert,
    _normalize_cum_part,
    _normalize_text,
    _verbatim_excerpt,
    build_citations_from_analysis,
)

__all__ = [
    "ALLERGY_ATC_RULES",
    "ALLERGY_CLASS_SYNONYMS",
    "CURATED_CRITICAL_INTERACTIONS",
    "DAILYMED_URL_TEMPLATE",
    "HIGH_RISK_DUPLICITY_CLASSES",
    "HIGH_RISK_LACTATION_ATCS",
    "GoldClinicalRetriever",
    "PatientContext",
    "PrescriptionAnalysis",
    "_classify_cima_teratogen",
    "_clean_url",
    "_detect_openfda_pregnancy_alert",
    "_normalize_cum_part",
    "_normalize_text",
    "_verbatim_excerpt",
    "build_citations_from_analysis",
]
