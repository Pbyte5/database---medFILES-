"""Zero-dependency HTTP client allowing the AI/web service to connect to med-data-api."""

import json
import urllib.error
import urllib.parse
import urllib.request

from med.contracts import PatientContext, PrescriptionAnalysis


class RemoteClinicalDataClient:
    """Duck-typed drop-in replacement for GoldClinicalRetriever over HTTP."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self, has_body: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {}
        if has_body:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    def _get(self, path: str, params: dict[str, str] | None = None) -> dict:
        query = f"?{urllib.parse.urlencode(params)}" if params else ""
        req = urllib.request.Request(
            f"{self.base_url}{path}{query}",
            headers=self._headers(has_body=False),
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(has_body=True),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> dict:
        """Check connectivity and loaded table counts on the remote data API."""
        return self._get("/health")

    def search_vigente(self, query: str, limit: int = 12) -> list[dict[str, object]]:
        data = self._get("/v1/search", {"q": query, "limit": str(limit)})
        return list(data.get("results") or [])

    def search_principios(self, query: str, limit: int = 12) -> list[dict[str, object]]:
        data = self._get("/v1/principios", {"q": query, "limit": str(limit)})
        return list(data.get("results") or [])

    def get_presentaciones(
        self,
        atc: str,
        principioactivo: str | None = None,
        limit: int = 40,
    ) -> list[dict[str, object]]:
        params = {"atc": atc, "limit": str(limit)}
        if principioactivo:
            params["principio"] = principioactivo
        data = self._get("/v1/presentaciones", params)
        return list(data.get("presentations") or [])

    def get_ficha_detail(self, atc: str) -> dict[str, object] | None:
        try:
            data = self._get("/v1/ficha", {"atc": atc})
            return data.get("ficha")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    def extract_drugs_from_message(self, message: str) -> list[dict[str, object]]:
        data = self._post("/v1/extract", {"message": message})
        return list(data.get("drugs") or [])

    def find_unknown_drug_terms(
        self,
        message: str,
        known_meds: list[dict[str, object]] | None = None,
    ) -> list[str]:
        data = self._post(
            "/v1/unknown-terms",
            {"message": message, "known_meds": list(known_meds or [])},
        )
        return list(data.get("unknown_terms") or [])

    def suggest_similar_principios(self, term: str, limit: int = 3) -> list[str]:
        data = self._post("/v1/suggest", {"term": term, "limit": limit})
        return list(data.get("suggestions") or [])

    def analyze_prescription(
        self,
        cums: list[tuple[str, str]],
        patient: PatientContext | None = None,
        prefer_dci: bool = False,
    ) -> PrescriptionAnalysis:
        patient_obj = patient or PatientContext()
        data = self._post(
            "/v1/analyze",
            {
                "cums": [f"{e}-{c}" for e, c in cums],
                "patient": patient_obj.to_dict(),
                "prefer_dci": prefer_dci,
            },
        )
        return PrescriptionAnalysis.from_dict(data.get("analysis"))

    def build_sources(
        self,
        analysis: PrescriptionAnalysis,
        extra_text: str | None = None,
    ) -> list[dict[str, object]]:
        return list(analysis.fuentes or [])

    def list_dgh_orders(self, limit: int = 50) -> list[dict[str, object]]:
        data = self._get("/v1/dgh/ordenes", {"limit": str(limit)})
        return list(data.get("ordenes") or [])

    def save_dgh_order(self, payload: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"{self.base_url}/v1/dgh/ordenes",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(has_body=True),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return int(getattr(resp, "status", 201)), json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8") or "{}"
            return exc.code, json.loads(body)

    def get_dgh_inventory(self, query: str | None = None, limit: int = 50) -> list[dict[str, object]]:
        params = {"limit": str(limit)}
        if query:
            params["q"] = query
        data = self._get("/v1/dgh/inventario", params)
        return list(data.get("inventario") or [])

    def list_dgh_audit(self, limit: int = 50) -> list[dict[str, object]]:
        data = self._get("/v1/dgh/auditoria", {"limit": str(limit)})
        return list(data.get("auditoria") or [])
