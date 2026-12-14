import json
import unittest
from pathlib import Path

from med.ai.gold_retriever import (
    GoldClinicalRetriever,
    PatientContext,
    _classify_cima_teratogen,
    _detect_openfda_pregnancy_alert,
    build_citations_from_analysis,
)
from med.ai.medgemma_client import (
    _filter_ollama_history,
    format_clinical_context,
    sanitize_unverified_citations,
    strip_emojis,
    strip_markdown,
)
from med.config import BASE_DIR, GOLD_DIR
from med.silver.cima_transform import _valid_url
from med.web.app import _build_dgh_notifications


class ClinicalSafetyRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = GoldClinicalRetriever(GOLD_DIR)
        cases_path = BASE_DIR / "casos_prueba.json"
        cls.cases = json.loads(cases_path.read_text(encoding="utf-8"))

    def _first_vigente_cum_for_atc(self, atc: str) -> tuple[str, str]:
        hits = self.retriever._vigente[self.retriever._vigente["atc"] == atc]
        self.assertFalse(hits.empty, f"No se encontró presentación vigente para ATC {atc}")
        row = hits.iloc[0]
        return str(row["expedientecum"]), str(row["consecutivocum"])

    def test_classic_teratogens_without_cima_trigger_critical_pregnancy_alert(self) -> None:
        critical_atcs = [
            "L04AX02",  # Talidomida
            "L04AX04",  # Lenalidomida
            "L04AX06",  # Pomalidomida
            "L04AX03",  # Metotrexato
            "G02AD06",  # Misoprostol
            "D10AD04",  # Isotretinoína
            "D11AX10",  # Finasteride
            "G03XB01",  # Mifepristona
            "L01XA01",  # Cisplatino
            "J02AC02",  # Itraconazol
            "N05BB01",  # Hidroxizina
        ]
        patient = PatientContext(edad=28, embarazo=True)
        for atc in critical_atcs:
            with self.subTest(atc=atc):
                cum = self._first_vigente_cum_for_atc(atc)
                analysis = self.retriever.analyze_prescription([cum], patient=patient)
                self.assertTrue(
                    analysis.alertas_embarazo,
                    f"Faltó alerta de embarazo para ATC {atc} ({cum})",
                )
                alerta = analysis.alertas_embarazo[0]
                self.assertEqual(alerta["severidad"], "CRITICA")
                self.assertTrue(str(alerta["fuente"]).startswith("openFDA"))

                dgh = _build_dgh_notifications(analysis)
                self.assertEqual(dgh["nivel"], "CRITICA")
                self.assertTrue(dgh["requiere_justificacion"])

    def test_thalidomide_context_includes_pregnancy_and_boxed_warning(self) -> None:
        cum = self._first_vigente_cum_for_atc("L04AX02")
        patient = PatientContext(edad=28, embarazo=True)
        analysis = self.retriever.analyze_prescription([cum], patient=patient)
        ctx = format_clinical_context(analysis, patient)
        self.assertIn("ALERTAS EMBARAZO (CIMA / openFDA):", ctx)
        self.assertIn("EMBRYO-FETAL TOXICITY", ctx)
        self.assertIn("ADVERTENCIAS EN RECUADRO / BOXED WARNING (openFDA):", ctx)
        self.assertIn("CONTRAINDICACIONES (openFDA):", ctx)

    def test_non_teratogenic_negated_labels_do_not_false_positive(self) -> None:
        # Negated sentences ("Non-teratogenic Effects", "other drugs which have suspected teratogenic potential")
        for atc in ("N05AA01", "N05AD01"):
            with self.subTest(atc=atc):
                row = self.retriever._ficha_by_atc.loc[atc]
                alert = _detect_openfda_pregnancy_alert(row)
                self.assertIsNone(
                    alert,
                    f"Falso positivo de embarazo para ATC {atc}: {alert}",
                )

        # Oral contraceptives should alert on "should not be used during pregnancy",
        # NOT on the negated phrase "do not suggest/indicate a teratogenic effect".
        # Note: G03CA01 (ethinyl estradiol) has 0 single-ingredient FDA labels, so
        # strict monotherapy matching must NOT attach a combo label to G03CA01.
        for atc in ("G03AA05", "G03AA08", "G03AB04", "G03AB05"):
            with self.subTest(atc=atc):
                row = self.retriever._ficha_by_atc.loc[atc]
                alert = _detect_openfda_pregnancy_alert(row)
                self.assertIsNotNone(alert)
                detalle = alert["detalle"].lower()
                self.assertIn("should not be used during pregnancy", detalle)
                self.assertNotIn("do not suggest a teratogenic", detalle)
                self.assertNotIn("do not indicate a teratogenic", detalle)
        self.assertNotIn("G03CA01", self.retriever._ficha_by_atc.index)

    def test_pregnancy_alert_not_triggered_when_not_pregnant(self) -> None:
        cum = self._first_vigente_cum_for_atc("L04AX02")
        analysis = self.retriever.analyze_prescription([cum], patient=PatientContext(edad=28, embarazo=False))
        self.assertFalse(analysis.alertas_embarazo)

    def test_cima_abc_d_and_x_classified_as_critica(self) -> None:
        self.assertEqual(
            _classify_cima_teratogen("A,B o C (D) - Medicamento desaconsejado..."),
            "CRITICA",
        )
        self.assertEqual(
            _classify_cima_teratogen("A,B o C (X) - Medicamento contraindicado..."),
            "CRITICA",
        )
        self.assertEqual(_classify_cima_teratogen("X - Contraindicado"), "CRITICA")
        self.assertEqual(_classify_cima_teratogen("D - Desaconsejado"), "CRITICA")

        # Real row from Gold with A,B o C (D)
        abc_rows = self.retriever.ficha[
            self.retriever.ficha["teratogenia_cima"].fillna("").str.startswith("A,B o C")
        ]
        self.assertFalse(abc_rows.empty)
        matched_cum = None
        for atc in abc_rows["atc"]:
            hits = self.retriever._vigente[self.retriever._vigente["atc"] == atc]
            if not hits.empty:
                matched_cum = (str(hits.iloc[0]["expedientecum"]), str(hits.iloc[0]["consecutivocum"]))
                break
        self.assertIsNotNone(matched_cum)
        analysis = self.retriever.analyze_prescription([matched_cum], patient=PatientContext(edad=30, embarazo=True))
        dgh = _build_dgh_notifications(analysis)
        self.assertEqual(dgh["nivel"], "CRITICA")
        self.assertTrue(dgh["requiere_justificacion"])

    def test_cum_lookup_ignores_dots(self) -> None:
        dotted = self.retriever.maestro[
            self.retriever.maestro["expedientecum"].str.contains(r"\.", regex=True, na=False)
        ].iloc[0]
        exp_dotted = str(dotted["expedientecum"])
        cons = str(dotted["consecutivocum"])
        exp_plain = exp_dotted.replace(".", "")

        row_dotted = self.retriever.find_by_cum(exp_dotted, cons)
        row_plain = self.retriever.find_by_cum(exp_plain, cons)
        self.assertIsNotNone(row_dotted)
        self.assertIsNotNone(row_plain)
        self.assertEqual(row_dotted["producto"], row_plain["producto"])

    def test_invalid_cima_urls_filtered_out(self) -> None:
        self.assertIsNone(_valid_url("No Disponible"))
        self.assertIsNone(_valid_url("javascript:alert(1)"))
        self.assertEqual(
            _valid_url("https://cima.aemps.es/cima/pdfs/es/ft/85082/85082_ft.pdf"),
            "https://cima.aemps.es/cima/pdfs/es/ft/85082/85082_ft.pdf",
        )
        # No placeholders or revoked 65627 left in cleaned atc_ficha_clinica
        ft_vals = self.retriever.ficha["url_fictec_cima"].dropna().astype(str)
        self.assertFalse((ft_vals == "No Disponible").any())
        self.assertTrue((ft_vals.str.startswith("https://")).all())
        self.assertNotIn("65627_ft.pdf", str(self.retriever._ficha_by_atc.loc["M01AE01"]["url_fictec_cima"]))

        # Runtime dead-link suppression: if a CIMA URL is marked unreachable (404),
        # _urls_for_atc omits it while preserving valid FDA links.
        orig_verify = self.retriever._verify_urls_live
        self.retriever._verify_urls_live = True
        m01_ft = str(self.retriever._ficha_by_atc.loc["M01AE01"]["url_fictec_cima"])
        with self.retriever._url_cache_lock:
            self.retriever._url_live_cache[m01_ft] = False
        try:
            urls = self.retriever._urls_for_atc("M01AE01")
            self.assertIsNone(urls["url_fictec_cima"])
            self.assertTrue(str(urls["url_fda_dailymed"]).startswith("https://dailymed.nlm.nih.gov/"))
        finally:
            with self.retriever._url_cache_lock:
                self.retriever._url_live_cache.pop(m01_ft, None)
            self.retriever._verify_urls_live = orig_verify

    def test_geriatria_null_alert_has_clean_fallback(self) -> None:
        null_rows = self.retriever.geriatria[self.retriever.geriatria["alerta_geriatria"].isna()]
        self.assertTrue(null_rows.empty, "clinical_build.py debe rellenar alerta_geriatria nula")
        b01 = self.retriever.geriatria[self.retriever.geriatria["atc"] == "B01AC05"]
        self.assertFalse(b01.empty)
        self.assertTrue(b01["alerta_geriatria"].notna().all())
        cum = self._first_vigente_cum_for_atc("M01AB01")
        analysis = self.retriever.analyze_prescription([cum], patient=PatientContext(edad=75))
        self.assertTrue(analysis.alertas_geriatria)
        for g in analysis.alertas_geriatria:
            self.assertTrue(g["alerta"])
            self.assertNotIn(str(g["alerta"]), {"None", "nan", "<NA>"})

    def test_existing_case_fixtures(self) -> None:
        for name, expected_attr in (
            ("adulto_mayor_interaccion", "interacciones"),
            ("duplicidad_aines_ara2", "duplicidades"),
            ("embarazo_teratogenia", "alertas_embarazo"),
        ):
            with self.subTest(case=name):
                case = self.cases[name]
                patient = PatientContext(edad=case.get("edad"), embarazo=bool(case.get("embarazo", False)))
                cums = [tuple(c.rsplit("-", 1)) for c in case["cums"]]
                analysis = self.retriever.analyze_prescription(cums, patient=patient)
                self.assertTrue(getattr(analysis, expected_attr))

    def test_database_invariants(self) -> None:
        self.assertEqual(
            int(self.retriever.maestro.duplicated(["_exp_norm", "_cons_norm"]).sum()),
            0,
        )
        self.assertEqual(int(self.retriever.ficha["atc"].duplicated().sum()), 0)
        self.assertEqual(
            int(self.retriever.duplicidades["atc_duplicidad"].isna().sum()),
            0,
        )

    def test_verbatim_citations_and_redirect_urls(self) -> None:
        cum = self._first_vigente_cum_for_atc("L04AX02")
        patient = PatientContext(edad=28, embarazo=True)
        analysis = self.retriever.analyze_prescription([cum], patient=patient)
        citations = build_citations_from_analysis(analysis)
        self.assertTrue(citations)
        self.assertEqual(citations[0]["id"], "C1")
        self.assertEqual(citations[0]["numero"], 1)

        raw_boxed = " ".join(str(self.retriever._ficha_by_atc.loc["L04AX02"]["fda_boxed_warning"]).split())
        emb = next(c for c in citations if c["categoria"] == "Embarazo")
        core_quote = str(emb["cita"]).strip(".")
        self.assertIn(core_quote, raw_boxed)
        self.assertTrue(str(emb["url"]).startswith("https://dailymed.nlm.nih.gov/"))

        ctx = format_clinical_context(analysis, patient, citations=citations)
        self.assertIn('CITAS TEXTUALES VERIFICADAS', ctx)
        self.assertIn(f'[C1] {citations[0]["fuente"]}', ctx)
        self.assertIn(f'"{citations[0]["cita"]}"', ctx)

    def test_no_emojis_in_src_and_strip_emojis_helper(self) -> None:
        import re

        emoji_re = re.compile(
            "["
            "\U0001F300-\U0001FAFF"
            "\U00002600-\U000027BF"
            "\U0001F1E6-\U0001F1FF"
            "\U00002B00-\U00002BFF"
            "\U0000FE0F"
            "\U0000200D"
            "]"
        )
        self.assertEqual(
            strip_emojis("Hola 👋 alerta ⚠️ segura ✅ [C1]"),
            "Hola  alerta  segura  [C1]",
        )
        for p in (BASE_DIR / "src").rglob("*"):
            if p.is_file() and p.suffix in {".py", ".html", ".js", ".css"}:
                content = p.read_text(encoding="utf-8")
                self.assertIsNone(
                    emoji_re.search(content),
                    f"Emoji encontrado en {p}",
                )

        html = (BASE_DIR / "src" / "med" / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn("renderCitationsBlock", html)
        self.assertIn("renderMessageWithCitations", html)
        self.assertIn("cite-bubble", html)
        self.assertIn('rel="noopener noreferrer"', html)

    def test_dci_search_and_presentaciones_picker(self) -> None:
        ac = self.retriever.search_principios("acetaminofen", limit=5)
        self.assertTrue(ac)
        self.assertEqual(ac[0]["principioactivo"], "ACETAMINOFEN")
        self.assertEqual(ac[0]["atc"], "N02BE01")
        self.assertGreater(ac[0]["num_presentaciones"], 1)

        para = self.retriever.search_principios("paracetamol", limit=5)
        self.assertTrue(any(r["atc"] == "N02BE01" for r in para))

        ibu = self.retriever.search_principios("ibuprofeno", limit=5)
        ibu_atcs = {r["atc"] for r in ibu}
        self.assertIn("M01AE01", ibu_atcs)
        self.assertIn("M02AA13", ibu_atcs)

        pres_ac = self.retriever.get_presentaciones("N02BE01", "ACETAMINOFEN", limit=40)
        self.assertTrue(pres_ac)
        self.assertTrue(any("500" in p["composicion"] and "TABLETA" in p["formafarmaceutica"] for p in pres_ac))
        for p in pres_ac:
            self.assertEqual(p["atc"], "N02BE01")
            self.assertGreaterEqual(p["num_marcas"], 1)

        pres_tal = self.retriever.get_presentaciones("L04AX02", "TALIDOMIDA")
        self.assertTrue(pres_tal)
        self.assertEqual(pres_tal[0]["principioactivo"], "TALIDOMIDA")
        self.assertNotIn("INMUNOPRIN", pres_tal[0]["label"])

    def test_prefer_dci_hides_commercial_brand_in_alerts_and_citations(self) -> None:
        pres_tal = self.retriever.get_presentaciones("L04AX02", "TALIDOMIDA")[0]
        cum = tuple(pres_tal["cum"].rsplit("-", 1))
        patient = PatientContext(edad=28, embarazo=True)
        analysis = self.retriever.analyze_prescription([cum], patient=patient, prefer_dci=True)

        self.assertEqual(analysis.medicamentos[0]["label"], "TALIDOMIDA (L04AX02)")
        self.assertEqual(analysis.alertas_embarazo[0]["medicamento"], "TALIDOMIDA (L04AX02)")
        self.assertEqual(analysis.fuentes[0]["titulo"], "TALIDOMIDA")
        citations = build_citations_from_analysis(analysis)
        self.assertTrue(citations)
        self.assertEqual(citations[0]["medicamento"], "TALIDOMIDA (L04AX02)")
        self.assertNotIn("INMUNOPRIN", citations[0]["medicamento"])

    def test_p0_hidden_acetaminophen_and_high_risk_duplicities(self) -> None:
        apap = self._first_vigente_cum_for_atc("N02BE01")
        for combo_atc in ("N02AJ06", "N02AJ13", "R01BA53"):
            with self.subTest(combo_atc=combo_atc):
                # For R01BA53 pick a presentation that explicitly contains acetaminophen
                hits = self.retriever._vigente[
                    (self.retriever._vigente["atc"] == combo_atc)
                    & self.retriever._vigente["principioactivo_norm"].fillna("").str.contains(
                        "ACETAMINOFEN|PARACETAMOL", regex=True
                    )
                ]
                self.assertFalse(hits.empty)
                combo_cum = (str(hits.iloc[0]["expedientecum"]), str(hits.iloc[0]["consecutivocum"]))
                analysis = self.retriever.analyze_prescription([apap, combo_cum], prefer_dci=True)
                self.assertTrue(analysis.duplicidades, f"Faltó duplicidad N02BE01 + {combo_atc}")
                dgh = _build_dgh_notifications(analysis)
                self.assertEqual(dgh["nivel"], "CRITICA")

        # Dual parenteral anticoagulation: Heparina + Enoxaparina
        hep = self._first_vigente_cum_for_atc("B01AB01")
        enox = self._first_vigente_cum_for_atc("B01AB05")
        a_anti = self.retriever.analyze_prescription([hep, enox], prefer_dci=True)
        self.assertTrue(any(d.get("severidad") == "CRITICA" for d in a_anti.duplicidades))

        # Dual opioids: Morfina + Fentanilo / Hidromorfona / Tramadol
        morf = self._first_vigente_cum_for_atc("N02AA01")
        for op_atc in ("N02AB03", "N02AA03", "N02AX02"):
            with self.subTest(op_atc=op_atc):
                op2 = self._first_vigente_cum_for_atc(op_atc)
                a_op = self.retriever.analyze_prescription([morf, op2], prefer_dci=True)
                self.assertTrue(
                    any(d.get("severidad") == "CRITICA" for d in a_op.duplicidades),
                    f"Faltó duplicidad crítica opioide N02AA01 + {op_atc}",
                )

    def test_p0_curated_ismp_interactions_and_fda_context(self) -> None:
        pairs = [
            ("N02AA01", "N05BA12", "CRITICA"),   # Morfina + Alprazolam
            ("B01AB01", "B01AA03", "CRITICA"),   # Heparina + Warfarina
            ("B05XA01", "C09CA01", "CRITICA"),   # KCl + Losartán
            ("L04AX03", "J01EE01", "CRITICA"),   # Metotrexato + TMP-SMX
            ("J01XA01", "J01CR05", "PRECAUCION"),  # Vancomicina + Pip-Tazo
        ]
        for atc_a, atc_b, expected_sev in pairs:
            with self.subTest(pair=(atc_a, atc_b)):
                ca = self._first_vigente_cum_for_atc(atc_a)
                cb = self._first_vigente_cum_for_atc(atc_b)
                analysis = self.retriever.analyze_prescription([ca, cb], prefer_dci=True)
                self.assertTrue(analysis.interacciones, f"Faltó interacción {atc_a} + {atc_b}")
                self.assertTrue(any(it.get("severidad") == expected_sev for it in analysis.interacciones))

        # Topical diclofenac gel should not trigger curated ISMP systemic heparin+NSAID interaction
        hep = self._first_vigente_cum_for_atc("B01AB01")
        gel_hits = self.retriever._vigente[
            (self.retriever._vigente["atc"] == "M01AB05")
            & self.retriever._vigente["viaadministracion"].fillna("").str.contains("TOPICA", case=False)
        ]
        if not gel_hits.empty:
            gel_cum = (str(gel_hits.iloc[0]["expedientecum"]), str(gel_hits.iloc[0]["consecutivocum"]))
            a_gel = self.retriever.analyze_prescription([hep, gel_cum], prefer_dci=True)
            self.assertFalse(
                any(it.get("fuente") == "Guía ISMP/FDA (alto riesgo)" for it in a_gel.interacciones)
            )

        # fda_drug_interactions appears in MedGemma context for fentanyl
        fent = self._first_vigente_cum_for_atc("N02AB03")
        af = self.retriever.analyze_prescription([fent], prefer_dci=True)
        ctx = format_clinical_context(af, PatientContext())
        self.assertIn("INTERACCIONES EN ETIQUETA (openFDA):", ctx)

    def test_p0_allergies_synonyms_atc_and_cross_reactivity(self) -> None:
        asa = self._first_vigente_cum_for_atc("N02BA01")
        for al in ("AINE", "AAS", "ASA"):
            with self.subTest(alergia=al):
                analysis = self.retriever.analyze_prescription([asa], patient=PatientContext(alergias=(al,)))
                self.assertTrue(analysis.alertas_alergias)
                self.assertEqual(analysis.alertas_alergias[0]["severidad"], "CRITICA")

        cef = self._first_vigente_cum_for_atc("J01DB01")
        a_cef = self.retriever.analyze_prescription([cef], patient=PatientContext(alergias=("PENICILINA",)))
        self.assertTrue(a_cef.alertas_alergias)
        self.assertEqual(a_cef.alertas_alergias[0]["severidad"], "PRECAUCION")

        furo = self._first_vigente_cum_for_atc("C03CA01")
        a_furo = self.retriever.analyze_prescription([furo], patient=PatientContext(alergias=("SULFA",)))
        self.assertTrue(a_furo.alertas_alergias)
        self.assertEqual(a_furo.alertas_alergias[0]["severidad"], "PRECAUCION")

    def test_p0_high_risk_lactation_alerts(self) -> None:
        patient = PatientContext(edad=30, lactancia=True)
        for atc in ("C01BD01", "N05AN01", "R05DA04", "N02AX02", "L04AX03", "V10XA01", "L04AX02"):
            with self.subTest(atc=atc):
                if (self.retriever._vigente["atc"] == atc).any():
                    cum = self._first_vigente_cum_for_atc(atc)
                    analysis = self.retriever.analyze_prescription([cum], patient=patient, prefer_dci=True)
                    self.assertTrue(analysis.alertas_lactancia, f"Faltó alerta de lactancia para {atc}")
                    self.assertEqual(analysis.alertas_lactancia[0]["severidad"], "CRITICA")
                    dgh = _build_dgh_notifications(analysis)
                    self.assertEqual(dgh["nivel"], "CRITICA")

    def test_p0_regulatory_alerts_and_dispensable_priority(self) -> None:
        # Negado
        a_neg = self.retriever.analyze_prescription([("1.980.015", "1")])
        dgh_neg = _build_dgh_notifications(a_neg)
        self.assertEqual(dgh_neg["nivel"], "CRITICA")
        self.assertTrue(any("Registro Negado" in str(n["titulo"]) for n in dgh_neg["notificaciones"]))

        # Vigente pero CUM Inactivo
        a_inac = self.retriever.analyze_prescription([("104739", "1")])
        dgh_inac = _build_dgh_notifications(a_inac)
        self.assertTrue(any("CUM Inactivo" in str(n["titulo"]) for n in dgh_inac["notificaciones"]))

        # Muestra médica
        a_mu = self.retriever.analyze_prescription([("19934178", "1")])
        dgh_mu = _build_dgh_notifications(a_mu)
        self.assertTrue(any("Muestra médica" in str(n["titulo"]) for n in dgh_mu["notificaciones"]))

        # Search/presentation prefers dispensable records when available
        pres_ac = self.retriever.get_presentaciones("N02BE01", "ACETAMINOFEN", limit=10)
        self.assertTrue(any(p["dispensable"] for p in pres_ac))
        top_search = self.retriever.search_vigente("ibuprofeno", limit=5)
        row = self.retriever.find_by_cum(*top_search[0]["cum"].rsplit("-", 1))
        self.assertEqual(str(row["estadocum"]), "Activo")
        self.assertFalse(bool(row["muestramedica"]))

    def test_chat_does_not_auto_add_mentioned_drugs_to_patient_order(self) -> None:
        import threading
        import urllib.request
        from http.server import ThreadingHTTPServer
        from med.web.app import _make_handler

        server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.retriever))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # 1) Empty order mentioning drugs in chat -> order must stay empty
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=json.dumps(
                    {
                        "message": "El paciente NO toma warfarina ni ibuprofeno",
                        "cums": [],
                        "patient": {"edad": 60},
                        "use_ai": False,
                        "prefer_dci": True,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                raw = resp.read().decode("utf-8")
            events = [
                json.loads(block[6:])
                for block in raw.split("\n\n")
                if block.startswith("data: ")
            ]
            ev = next(e for e in events if e["type"] == "analysis")
            self.assertFalse(ev["auto_added"])
            self.assertEqual(ev["patient_cums"], [])
            self.assertEqual(ev["cums"], [])
            self.assertEqual(ev["patient_analysis"]["medicamentos"], [])
            self.assertTrue(ev["detected_items"])
            self.assertTrue(ev["analysis"]["medicamentos"])

            # 2) Existing order (Losartan) + hypothetical mention (Ibuprofeno)
            req2 = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=json.dumps(
                    {
                        "message": "¿Qué pasa si toma ibuprofeno?",
                        "cums": ["19929989-1"],
                        "patient": {"edad": 60},
                        "use_ai": False,
                        "prefer_dci": True,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req2) as resp:
                raw2 = resp.read().decode("utf-8")
            events2 = [
                json.loads(block[6:])
                for block in raw2.split("\n\n")
                if block.startswith("data: ")
            ]
            ev2 = next(e for e in events2 if e["type"] == "analysis")
            self.assertEqual(ev2["patient_cums"], ["19929989-1"])
            self.assertEqual(len(ev2["patient_analysis"]["medicamentos"]), 1)
            self.assertGreaterEqual(len(ev2["analysis"]["medicamentos"]), 2)
            self.assertTrue(ev2["detected_items"])
        finally:
            server.shutdown()
            server.server_close()

    def test_unknown_drug_permatrago_and_citation_sanitization(self) -> None:
        import threading
        import urllib.request
        from http.server import ThreadingHTTPServer
        from med.ai.gold_retriever import PrescriptionAnalysis
        from med.web.app import _make_handler

        # Unit checks on detector, fuzzy suggestions, empty context, and sanitizer
        self.assertEqual(
            self.retriever.find_unknown_drug_terms("Para que sirve el permatrago"),
            ["PERMATRAGO"],
        )
        self.assertEqual(
            self.retriever.find_unknown_drug_terms("¿Para qué sirve este tratamiento?"),
            [],
        )
        self.assertEqual(
            self.retriever.find_unknown_drug_terms("¿Cuál es el riesgo principal de esta orden?"),
            [],
        )
        self.assertEqual(
            self.retriever.find_unknown_drug_terms("¿Puedo mezclar estos medicamentos?"),
            [],
        )
        suggestions = self.retriever.suggest_similar_principios("acetminofem")
        self.assertIn("ACETAMINOFEN", suggestions)

        empty_ctx = format_clinical_context(PrescriptionAnalysis(), PatientContext())
        self.assertIn("PROHIBIDO USAR CITAS ENTRE CORCHETES", empty_ctx)
        self.assertNotIn("[C#]", empty_ctx)

        filtered = _filter_ollama_history(
            [
                {"role": "user", "content": "ibuprofen"},
                {
                    "role": "assistant",
                    "content": "No se encontró 'ibuprofen' en la base verificada. ¿Quisiste decir: IBUPROFENO?",
                },
                {"role": "user", "content": "talidomida"},
                {"role": "assistant", "content": "TALIDOMIDA (L04AX02) es inmunomodulador."},
            ]
        )
        self.assertEqual(
            filtered,
            [
                {"role": "user", "content": "talidomida"},
                {"role": "assistant", "content": "TALIDOMIDA (L04AX02) es inmunomodulador."},
            ],
        )

        self.assertEqual(
            sanitize_unverified_citations("El permatrago es para Parkinson. [C1]", []),
            "El permatrago es para Parkinson.",
        )
        self.assertEqual(
            sanitize_unverified_citations("Es de venta libre. [C#]", [{"id": "C1"}]),
            "Es de venta libre.",
        )
        self.assertEqual(
            sanitize_unverified_citations("Alerta [C1, C#] y fantasma [C99]", [{"id": "C1"}]),
            "Alerta [C1] y fantasma",
        )
        self.assertEqual(
            sanitize_unverified_citations("Alerta [C1] y fantasma [C99]", [{"id": "C1"}]),
            "Alerta [C1] y fantasma",
        )
        self.assertEqual(
            sanitize_unverified_citations("Riesgo [C1, C2, C99].", [{"id": "C1"}, {"id": "C2"}]),
            "Riesgo [C1] [C2].",
        )
        self.assertEqual(
            strip_markdown("* **Principio activo:** Ibuprofeno."),
            "- Principio activo: Ibuprofeno.",
        )

        # HTTP integration test: even with use_ai=True, fake drug must short-circuit without Ollama
        server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.retriever))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def _post_chat(message: str, cums: list[str]) -> list[dict]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/chat",
                    data=json.dumps(
                        {
                            "message": message,
                            "cums": cums,
                            "patient": {"edad": 60},
                            "use_ai": True,
                            "prefer_dci": True,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as resp:
                    raw = resp.read().decode("utf-8")
                return [
                    json.loads(block[6:])
                    for block in raw.split("\n\n")
                    if block.startswith("data: ")
                ]

            # Empty order + permatrago
            evs1 = _post_chat("Para que sirve el permatrago", [])
            src1 = next(e for e in evs1 if e["type"] == "sources")
            tok1 = "".join(e["text"] for e in evs1 if e["type"] == "token")
            self.assertTrue(src1.get("blocked_unknown"))
            self.assertEqual(src1["citations"], [])
            self.assertEqual(src1["sources"], [])
            self.assertIn("permatrago", tok1.lower())
            self.assertNotIn("[C1]", tok1)

            # Active order (Losartan) + permatrago -> must NOT attach Losartan's [C1]
            evs2 = _post_chat("Para que sirve el permatrago", ["19929989-1"])
            src2 = next(e for e in evs2 if e["type"] == "sources")
            tok2 = "".join(e["text"] for e in evs2 if e["type"] == "token")
            self.assertTrue(src2.get("blocked_unknown"))
            self.assertEqual(src2["citations"], [])
            self.assertIn("no se asoció", tok2.lower())

        # Typo -> suggests ACETAMINOFEN
            evs3 = _post_chat("Para que sirve el acetminofem", [])
            tok3 = "".join(e["text"] for e in evs3 if e["type"] == "token")
            self.assertIn("ACETAMINOFEN", tok3)

            # Bare single-word typos -> suggest IBUPROFENO cleanly (no *IBUPROFENO)
            for typo in ("inuprofn", "ibuprofen"):
                with self.subTest(typo=typo):
                    evs_t = _post_chat(typo, [])
                    src_t = next(e for e in evs_t if e["type"] == "sources")
                    tok_t = "".join(e["text"] for e in evs_t if e["type"] == "token")
                    self.assertTrue(src_t.get("blocked_unknown"))
                    self.assertIn("IBUPROFENO", tok_t)
                    self.assertNotIn("*IBUPROFENO", tok_t)

            # Greeting / thanks without active order -> warm deterministic reply (not 'No se encontró')
            for greeting, expected_word in (("hola", "hola"), ("gracias", "con gusto")):
                with self.subTest(greeting=greeting):
                    evs_g = _post_chat(greeting, [])
                    tok_g = "".join(e["text"] for e in evs_g if e["type"] == "token")
                    self.assertIn(expected_word, tok_g.lower())
                    self.assertNotIn("no se encontró", tok_g.lower())

            # Off-topic query -> domain-scoped reply (not 'No se encontró ningún medicamento')
            evs_off = _post_chat("Qeu dia es hoy", [])
            tok_off = "".join(e["text"] for e in evs_off if e["type"] == "token")
            self.assertIn("consultas farmacológicas verificadas", tok_off.lower())
            self.assertNotIn("no se encontró", tok_off.lower())

            # Patient status query without active order -> truthful summary of profile (empty vs configured)
            req_pat_empty = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=json.dumps(
                    {
                        "message": "El estado del paciente que tal",
                        "cums": [],
                        "patient": {},
                        "use_ai": False,
                        "prefer_dci": True,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_pat_empty) as resp:
                raw_pat_empty = resp.read().decode("utf-8")
            evs_pat_empty = [
                json.loads(block[6:])
                for block in raw_pat_empty.split("\n\n")
                if block.startswith("data: ")
            ]
            tok_pat_empty = "".join(e["text"] for e in evs_pat_empty if e["type"] == "token")
            self.assertIn("no tiene perfil clínico", tok_pat_empty.lower())
            self.assertNotIn("no se encontró", tok_pat_empty.lower())

            req_pat_cfg = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=json.dumps(
                    {
                        "message": "El estado del paciente que tal",
                        "cums": [],
                        "patient": {"edad": 72, "alergias": ["PENICILINA"], "antecedentes": ["ERC"]},
                        "use_ai": False,
                        "prefer_dci": True,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_pat_cfg) as resp:
                raw_pat_cfg = resp.read().decode("utf-8")
            evs_pat_cfg = [
                json.loads(block[6:])
                for block in raw_pat_cfg.split("\n\n")
                if block.startswith("data: ")
            ]
            tok_pat_cfg = "".join(e["text"] for e in evs_pat_cfg if e["type"] == "token")
            self.assertIn("72 años", tok_pat_cfg)
            self.assertIn("PENICILINA", tok_pat_cfg)
            self.assertIn("ERC", tok_pat_cfg)
            self.assertIn("no hay medicamentos activos", tok_pat_cfg.lower())

            # Confirming with "si" after a suggestion resolves to the first suggested drug
            req_si = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=json.dumps(
                    {
                        "message": "si",
                        "history": [
                            {"role": "user", "content": "ibuprofen"},
                            {
                                "role": "assistant",
                                "content": "No se encontró 'ibuprofen'. ¿Quisiste decir: IBUPROFENO, DEXIBUPROFENO?",
                            },
                        ],
                        "cums": [],
                        "patient": {"edad": 35, "embarazo": False},
                        "use_ai": False,
                        "prefer_dci": True,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_si) as resp:
                raw_si = resp.read().decode("utf-8")
            evs_si = [
                json.loads(block[6:])
                for block in raw_si.split("\n\n")
                if block.startswith("data: ")
            ]
            ev_an = next(e for e in evs_si if e["type"] == "analysis")
            self.assertTrue(
                any("IBUPROFENO" in str(d["label"]) for d in ev_an["detected_items"])
            )
            self.assertEqual(ev_an["citations"][0]["categoria"], "Indicaciones")
        finally:
            server.shutdown()
            server.server_close()

    def test_bare_drug_lookup_prioritizes_indications_when_no_alerts(self) -> None:
        ibu = self._first_vigente_cum_for_atc("M01AE01")
        patient = PatientContext(edad=35, embarazo=False)
        analysis = self.retriever.analyze_prescription([ibu], patient=patient, prefer_dci=True)
        citations = build_citations_from_analysis(analysis)
        self.assertTrue(citations)
        self.assertEqual(citations[0]["categoria"], "Indicaciones")
        self.assertEqual(citations[0]["fuente"], "openFDA Indicaciones")
        ctx = format_clinical_context(analysis, patient, citations=citations)
        self.assertIn("IBUPROFENO (ATC M01AE01)", ctx)
        self.assertNotIn("1985022-1", ctx)
        self.assertNotIn("IBUPROFENO SUSPENSION", ctx)
        self.assertLess(
            ctx.index("INDICACIONES PRINCIPALES (openFDA):"),
            ctx.index("ADVERTENCIAS EN RECUADRO / BOXED WARNING (openFDA):"),
        )

        # When route was not specified (bare chat mention), omit arbitrary route
        analysis.medicamentos[0]["via_no_especificada"] = True
        ctx_no_via = format_clinical_context(analysis, patient, citations=citations)
        self.assertIn("vía no especificada en la consulta", ctx_no_via)
        self.assertNotIn("vía ORAL", ctx_no_via)

    def test_decoupled_data_api_and_remote_ai_web_service(self) -> None:
        import subprocess
        import sys
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer
        from med.data_api.client import RemoteClinicalDataClient
        from med.data_api.server import make_data_handler
        from med.web.app import _make_handler

        # 1) Verify AI/web imports do NOT pull pandas or pyarrow
        check = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "import med.contracts, med.data_api.client, med.ai.medgemma_client, med.web.app; "
                    "assert 'pandas' not in sys.modules, 'pandas leaked into AI/web'; "
                    "assert 'pyarrow' not in sys.modules, 'pyarrow leaked into AI/web'"
                ),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(check.returncode, 0)

        # 2) Start standalone Data API with API key protection + Web/AI in remote mode
        api_key = "test-secret-key"
        data_srv = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_data_handler(self.retriever, api_key=api_key),
        )
        data_port = data_srv.server_address[1]
        data_url = f"http://127.0.0.1:{data_port}"
        t_data = threading.Thread(target=data_srv.serve_forever, daemon=True)
        t_data.start()

        remote_client = RemoteClinicalDataClient(data_url, api_key=api_key)
        web_srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(remote_client))
        web_port = web_srv.server_address[1]
        web_url = f"http://127.0.0.1:{web_port}"
        t_web = threading.Thread(target=web_srv.serve_forever, daemon=True)
        t_web.start()

        try:
            # Data API health works without key; protected routes reject missing key with 401
            with urllib.request.urlopen(f"{data_url}/health") as resp:
                dh = json.loads(resp.read())
            self.assertEqual(dh["status"], "ok")
            self.assertEqual(dh["service"], "med-data-api")
            with self.assertRaises(urllib.error.HTTPError) as ctx_401:
                urllib.request.urlopen(f"{data_url}/v1/principios?q=acetaminofen")
            self.assertEqual(ctx_401.exception.code, 401)

            # Web health confirms remote mode
            with urllib.request.urlopen(f"{web_url}/health") as resp:
                wh = json.loads(resp.read())
            self.assertEqual(wh["data_mode"], "remote")
            self.assertEqual(wh["data_api_url"], data_url)

            # DCI + presentaciones work end-to-end through remote client
            with urllib.request.urlopen(f"{web_url}/api/principios?q=acetaminofen") as resp:
                dci = json.loads(resp.read())["results"]
            self.assertEqual(dci[0]["principioactivo"], "ACETAMINOFEN")
            with urllib.request.urlopen(
                f"{web_url}/api/presentaciones?atc=L04AX02&principio=TALIDOMIDA"
            ) as resp:
                pres = json.loads(resp.read())["presentations"]
            self.assertTrue(pres)

            # DGH validation over remote HTTP catches thalidomide + pregnancy
            req_dgh = urllib.request.Request(
                f"{web_url}/api/dgh/validar-orden",
                data=json.dumps(
                    {
                        "cums": [pres[0]["cum"]],
                        "patient": {"edad": 28, "embarazo": True},
                        "prefer_dci": True,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_dgh) as resp:
                dgh_out = json.loads(resp.read())
            self.assertEqual(dgh_out["nivel"], "CRITICA")
            self.assertEqual(dgh_out["analysis"]["medicamentos"][0]["label"], "TALIDOMIDA (L04AX02)")
            self.assertTrue(dgh_out["citations"])

            # Fake drug gate works over remote client too
            req_fake = urllib.request.Request(
                f"{web_url}/api/chat",
                data=json.dumps(
                    {
                        "message": "Para que sirve el permatrago",
                        "cums": [pres[0]["cum"]],
                        "patient": {"edad": 28},
                        "use_ai": True,
                        "prefer_dci": True,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_fake) as resp:
                raw_fake = resp.read().decode("utf-8")
            fake_events = [
                json.loads(block[6:])
                for block in raw_fake.split("\n\n")
                if block.startswith("data: ")
            ]
            src_fake = next(e for e in fake_events if e["type"] == "sources")
            self.assertTrue(src_fake.get("blocked_unknown"))
            self.assertEqual(src_fake["citations"], [])
        finally:
            web_srv.shutdown()
            web_srv.server_close()
            data_srv.shutdown()
            data_srv.server_close()

    def test_presentation_guidance_multiple_single_and_selection(self) -> None:
        import threading
        import urllib.request
        from http.server import ThreadingHTTPServer
        from unittest.mock import patch
        from med.ai.gold_retriever import PrescriptionAnalysis
        from med.web.app import _make_handler

        server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.retriever))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def _post_chat(payload: dict) -> list[dict]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/chat",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as resp:
                    raw = resp.read().decode("utf-8")
                return [
                    json.loads(block[6:])
                    for block in raw.split("\n\n")
                    if block.startswith("data: ")
                ]

            # 1) Multiple presentations (Acetaminofen): AI explanation first, follow-up question after
            with patch(
                "med.web.app.stream_medgemma_chat",
                return_value=iter(["EXPLICACION_BASICA_ACETAMINOFEN"]),
            ):
                evs_multi = _post_chat(
                    {
                        "message": "Acetaminofen",
                        "cums": [],
                        "patient": {"edad": 35, "embarazo": False},
                        "use_ai": True,
                        "prefer_dci": True,
                    }
                )
            an_multi = next(e for e in evs_multi if e["type"] == "analysis")
            info_multi = an_multi["presentations_info"]
            self.assertIsNotNone(info_multi)
            self.assertEqual(info_multi["mode"], "multiple")
            self.assertGreater(info_multi["total"], 1)
            self.assertLessEqual(len(info_multi["options"]), 5)
            txt_multi = "".join(e["text"] for e in evs_multi if e["type"] == "token")
            self.assertIn("EXPLICACION_BASICA_ACETAMINOFEN", txt_multi)
            self.assertIn("¿Quieres información de alguna presentación en específico?", txt_multi)
            self.assertLess(
                txt_multi.index("EXPLICACION_BASICA_ACETAMINOFEN"),
                txt_multi.index("¿Quieres información de alguna presentación en específico?"),
            )
            self.assertNotIn(f"- {info_multi['options'][0]['label']}", txt_multi)

            # 2) Single presentation (Talidomida): explicitly note only 1 exists before ficha explanation
            with patch(
                "med.web.app.stream_medgemma_chat",
                return_value=iter(["EXPLICACION_FICHA_TALIDOMIDA"]),
            ):
                evs_single = _post_chat(
                    {
                        "message": "Talidomida",
                        "cums": [],
                        "patient": {"edad": 35, "embarazo": False},
                        "use_ai": True,
                        "prefer_dci": True,
                    }
                )
            an_single = next(e for e in evs_single if e["type"] == "analysis")
            info_single = an_single["presentations_info"]
            self.assertIsNotNone(info_single)
            self.assertEqual(info_single["mode"], "single")
            self.assertEqual(info_single["total"], 1)
            txt_single = "".join(e["text"] for e in evs_single if e["type"] == "token")
            self.assertIn("solo hay información de una presentación de TALIDOMIDA (L04AX02)", txt_single)
            self.assertLess(
                txt_single.index("solo hay información de una presentación"),
                txt_single.index("EXPLICACION_FICHA_TALIDOMIDA"),
            )

            # 3) Selecting a specific presentation via selected_cum keeps order empty and omits repeat prompt
            chosen = info_multi["options"][0]
            evs_sel = _post_chat(
                {
                    "message": f"Dame información de la presentación específica: {chosen['principioactivo']} ({chosen['label']})",
                    "selected_cum": chosen["cum"],
                    "cums": [],
                    "patient": {"edad": 35, "embarazo": False},
                    "use_ai": False,
                    "prefer_dci": True,
                }
            )
            an_sel = next(e for e in evs_sel if e["type"] == "analysis")
            self.assertIsNone(an_sel["presentations_info"])
            self.assertEqual(an_sel["patient_cums"], [])
            med_sel = an_sel["analysis"]["medicamentos"][0]
            self.assertTrue(med_sel.get("presentacion_seleccionada"))
            self.assertFalse(med_sel.get("via_no_especificada", False))
            ctx_sel = format_clinical_context(
                PrescriptionAnalysis.from_dict(an_sel["analysis"]),
                PatientContext(edad=35, embarazo=False),
            )
            self.assertIn(f"presentación {chosen['formafarmaceutica']}", ctx_sel)
            self.assertNotIn(chosen["cum"], ctx_sel)

            # 4) Explicit form hint in text skips the multi-presentation prompt
            evs_hint = _post_chat(
                {
                    "message": "acetaminofen jarabe",
                    "cums": [],
                    "patient": {"edad": 35, "embarazo": False},
                    "use_ai": False,
                    "prefer_dci": True,
                }
            )
            an_hint = next(e for e in evs_hint if e["type"] == "analysis")
            self.assertIsNone(an_hint["presentations_info"])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
