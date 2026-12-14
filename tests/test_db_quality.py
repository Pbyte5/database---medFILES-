"""Database-only quality, ETL invariant, and DGH SQLite persistence tests."""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from med.config import GOLD_DIR, SILVER_DIR
from med.data_api.client import RemoteClinicalDataClient
from med.data_api.dgh_store import DghStore
from med.data_api.retriever import GoldClinicalRetriever
from med.data_api.server import make_data_handler
from med.web.app import _make_handler


class DatabaseQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.maestro = pd.read_parquet(GOLD_DIR / "medicamentos_maestro.parquet")
        cls.comp = pd.read_parquet(GOLD_DIR / "medicamentos_composicion.parquet")
        cls.ficha = pd.read_parquet(GOLD_DIR / "atc_ficha_clinica.parquet")
        cls.inter = pd.read_parquet(GOLD_DIR / "atc_interacciones.parquet")
        cls.dup = pd.read_parquet(GOLD_DIR / "atc_duplicidades.parquet")
        cls.ger = pd.read_parquet(GOLD_DIR / "atc_geriatria.parquet")
        cls.vig = cls.maestro[cls.maestro["estadoregistro"] == "Vigente"]

    def test_unique_keys_and_cum_norm(self) -> None:
        self.assertIn("cum_norm", self.maestro.columns)
        self.assertEqual(int(self.maestro["cum_norm"].duplicated().sum()), 0)
        self.assertFalse(self.maestro["cum_norm"].str.contains(r"\.", regex=True, na=False).any())
        self.assertEqual(int(self.ficha["atc"].duplicated().sum()), 0)
        self.assertEqual(int(self.dup["atc_duplicidad"].isna().sum()), 0)

    def test_atc_corrections_and_oms_homologations_applied(self) -> None:
        self.assertIn("atc_invima_original", self.maestro.columns)
        fidx = self.ficha.set_index("atc")

        # Verified INVIMA ATC fixes
        expected_fixes = {
            "20270094": "N06AX27",  # SPRAVATO
            "20174435": "L04AC19",  # ENSPRYNG
            "20111919": "J02AC02",  # ITRAISDIN
            "20001979": "S01XA20",  # SPLASH TEARS
        }
        exp_plain = self.maestro["expedientecum"].astype(str).str.replace(".", "", regex=False).str.strip()
        for exp, target_atc in expected_fixes.items():
            with self.subTest(expediente=exp):
                rows = self.maestro[exp_plain == exp]
                self.assertFalse(rows.empty)
                self.assertTrue((rows["atc"] == target_atc).all())
                self.assertIn(target_atc, fidx.index)

        # Obsolete WHO ATCs homologated -> now covered in atc_ficha_clinica
        self.assertIn("N02BF02", fidx.index)  # Pregabalina (ex N03AX16)
        self.assertIn("J01DB05", fidx.index)  # Cefadroxilo (ex J01DA09)
        self.assertFalse((self.vig["atc"] == "N03AX16").any())
        self.assertFalse((self.vig["atc"] == "J01DA09").any())

    def test_openfda_no_defencath_on_heparin_and_extra_fields_present(self) -> None:
        fidx = self.ficha.set_index("atc")
        hep = fidx.loc["B01AB01"]
        if pd.notna(hep["fda_indications_and_usage"]):
            self.assertNotIn("DEFENCATH", str(hep["fda_indications_and_usage"]).upper())
        if pd.notna(hep["fda_substance_name"]):
            self.assertNotIn("TAUROLIDINE", str(hep["fda_substance_name"]).upper())

        # Extra openFDA clinical columns extracted from bronze JSON
        for col in (
            "fda_nursing_mothers",
            "fda_geriatric_use",
            "fda_pediatric_use",
            "fda_overdosage",
            "fda_use_in_specific_populations",
        ):
            self.assertIn(col, self.ficha.columns)
            self.assertGreater(int(self.ficha[col].notna().sum()), 50)

    def test_venta_libre_route_compatibility_blocks_oral_antifungals_and_aciclovir(self) -> None:
        # Oral aciclovir (J05AB01) and ketoconazol (J02AB02) must NOT be OTC.
        oral_rx = self.vig[
            self.vig["atc"].isin(["J05AB01", "J02AB02"])
            & self.vig["viaadministracion"].fillna("").str.contains("ORAL", case=False)
        ]
        self.assertFalse(oral_rx.empty)
        self.assertFalse(
            oral_rx["es_venta_libre"].any(),
            f"Falsos OTC orales encontrados: {oral_rx[oral_rx['es_venta_libre']][['producto','atc']].head(5).to_dict('records')}",
        )
        # Solid oral itraconazol (J02AC02: capsules/tablets) must NOT inherit the
        # INVIMA venta_libre.csv oral-solution row ("Itraconazol 1 g / 100mL Solucion oral").
        itra_solid = self.vig[
            (self.vig["atc"] == "J02AC02")
            & self.vig["formafarmaceutica"].fillna("").str.contains("CAPSULA|TABLETA|COMPRIMID", case=False, regex=True)
        ]
        self.assertFalse(itra_solid.empty)
        self.assertFalse(
            itra_solid["es_venta_libre"].any(),
            f"Falsos OTC sólidos de itraconazol: {itra_solid[itra_solid['es_venta_libre']][['producto','formafarmaceutica']].head(5).to_dict('records')}",
        )

    def test_ingredient_cleaning_geriatria_nulls_and_cima_urls(self) -> None:
        norm = self.comp["principioactivo_norm"].fillna("")
        # Legitimate IUPAC prefixes (e.g. 5-FLUOROURACILO, 17-PROPIONATO, 13C-UREA) are allowed;
        # leading asterisks and pure dose-unit prefixes must be zero.
        self.assertEqual(
            int(norm.str.startswith("*").sum()),
            0,
            "Quedaron principios activos iniciando con *",
        )
        self.assertEqual(
            int(norm.str.match(r"^\d+(?:[.,]\d+)?\s*(?:MG|G|MCG|ML|UI|%)\b").sum()),
            0,
            "Quedaron principios activos iniciando con dosis numérica",
        )
        self.assertIn("cantidad_sospechosa", self.maestro.columns)
        self.assertTrue(bool(self.maestro.loc[self.maestro["cum_norm"].str.startswith("20155037-"), "cantidad_sospechosa"].all()))
        self.assertEqual(int(self.ger["alerta_geriatria"].isna().sum()), 0)
        self.assertIn("es_autoreferencia_clase", self.inter.columns)
        ft = self.ficha["url_fictec_cima"].dropna().astype(str)
        self.assertTrue((ft.str.startswith("https://")).all())
        self.assertFalse((ft == "No Disponible").any())

    def test_dgh_sqlite_store_and_remote_persistence_endpoints(self) -> None:
        retriever = GoldClinicalRetriever(GOLD_DIR)
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "dgh_test.sqlite3"
            store = DghStore(db_path)
            seeded = store.seed_inventory_if_empty(retriever.maestro, sample_size=15)
            self.assertEqual(seeded, 15)
            self.assertEqual(store.seed_inventory_if_empty(retriever.maestro, sample_size=15), 0)

            data_srv = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                make_data_handler(retriever, dgh_store=store),
            )
            data_url = f"http://127.0.0.1:{data_srv.server_address[1]}"
            t_data = threading.Thread(target=data_srv.serve_forever, daemon=True)
            t_data.start()

            client = RemoteClinicalDataClient(data_url)
            web_srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(client))
            web_url = f"http://127.0.0.1:{web_srv.server_address[1]}"
            t_web = threading.Thread(target=web_srv.serve_forever, daemon=True)
            t_web.start()

            try:
                # Inventory endpoint works
                with urllib.request.urlopen(f"{web_url}/api/dgh/inventario?limit=10") as resp:
                    inv = json.loads(resp.read())["inventario"]
                self.assertEqual(len(inv), 10)

                # Critical order (thalidomide + pregnancy) WITHOUT justification -> rejected 400
                tal_cum = retriever.get_presentaciones("L04AX02", "TALIDOMIDA")[0]["cum"]
                req_bad = urllib.request.Request(
                    f"{web_url}/api/dgh/ordenes",
                    data=json.dumps(
                        {
                            "paciente": "Ana Prueba",
                            "documento": "CC 123",
                            "servicio": "Urgencias",
                            "medico": "Dra. Ruiz",
                            "cums": [tal_cum],
                            "patient": {"edad": 28, "embarazo": True},
                            "prefer_dci": True,
                            "justificacion": "",
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_400:
                    urllib.request.urlopen(req_bad)
                self.assertEqual(ctx_400.exception.code, 400)

                # Critical order WITH justification -> persisted 201 and visible in list & audit
                req_ok = urllib.request.Request(
                    f"{web_url}/api/dgh/ordenes",
                    data=json.dumps(
                        {
                            "paciente": "Ana Prueba",
                            "documento": "CC 123",
                            "servicio": "Urgencias",
                            "medico": "Dra. Ruiz",
                            "cums": [tal_cum],
                            "patient": {"edad": 28, "embarazo": True},
                            "prefer_dci": True,
                            "justificacion": "Prueba controlada de comité terapéutico.",
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_ok) as resp:
                    self.assertEqual(resp.status, 201)
                    created = json.loads(resp.read())["orden"]
                self.assertEqual(created["nivel"], "CRITICA")

                with urllib.request.urlopen(f"{web_url}/api/dgh/ordenes") as resp:
                    ordenes = json.loads(resp.read())["ordenes"]
                self.assertEqual(len(ordenes), 1)
                self.assertEqual(ordenes[0]["id"], created["id"])

                with urllib.request.urlopen(f"{web_url}/api/dgh/auditoria") as resp:
                    audit = json.loads(resp.read())["auditoria"]
                self.assertEqual(len(audit), 1)
                self.assertEqual(audit[0]["evento"], "ORDEN_FIRMADA_CON_JUSTIFICACION")
            finally:
                web_srv.shutdown()
                web_srv.server_close()
                data_srv.shutdown()
                data_srv.server_close()
                store.close()


if __name__ == "__main__":
    unittest.main()
