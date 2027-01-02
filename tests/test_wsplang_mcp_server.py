"""Tests del servidor MCP activo (engine/wsplang_mcp_server.py).

El servidor viejo tiene tests/test_mcp_server.py; el activo no tenía ninguno
(lateral MCP 2026-12-20). Sin GPU ni modelos: preflight, manifiesto y spec
son locales; validate_syntax/check usan el motor sobre programas del repo.
Ningún test debe consumir presupuesto del journal: las rutas ausentes se
rechazan antes de lanzar wsp.py, y budget_status lee sin journalizar.
"""
import asyncio
import http.server
import json
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))

import wsplang_mcp_server as server  # noqa: E402


def _journal_lines():
    journal = ROOT / "journal" / "journal.jsonl"
    return len(journal.read_text(encoding="utf-8").splitlines()) if journal.exists() else 0


class TestToolRegistry(unittest.TestCase):
    def test_promised_tools_exist(self):
        names = {t.name for t in asyncio.run(server.mcp.list_tools())}
        for expected in ("compile_program", "check_program", "validate_syntax",
                         "list_programs", "get_program_source", "get_manifest",
                         "get_spec", "server_info", "budget_status",
                         "wsp_info", "wsp_tensors", "wsp_sha", "compare_runs",
                         "list_rig_runs", "apply_edit", "serve_model", "eval_alias",
                         "round_status", "validate_plan",
                         "model_summary", "model_diff"):
            self.assertIn(expected, names)
        self.assertEqual(len(names), 27)


class TestPreflightNoBudget(unittest.TestCase):
    def test_missing_gguf_is_clean_error_and_free(self):
        before = _journal_lines()
        res = server.wsp_sha("no/existe.gguf")
        self.assertFalse(res["ok"])
        self.assertIn("no existe", res["error"])
        self.assertNotIn("Traceback", json.dumps(res))
        self.assertEqual(_journal_lines(), before)

    def test_default_gguf_absent_is_clean_error(self):
        if server.DEFAULT_GGUF.exists():
            self.skipTest("el GGUF por defecto sí está en esta máquina")
        res = server.wsp_info()
        self.assertFalse(res["ok"])
        self.assertIn("gguf=", res["hint"])

    def test_missing_program_and_edit_inputs(self):
        self.assertFalse(server.check_program("no/existe.wspl")["ok"])
        self.assertFalse(server.run_program("no/existe.wspl")["ok"])
        self.assertFalse(server.apply_edit("no.gguf", "no.json")["ok"])
        self.assertFalse(server.serve_model("no.gguf", 1)["ok"])

    def test_budget_status_does_not_consume(self):
        before = _journal_lines()
        res = server.budget_status()
        self.assertTrue(res["ok"])
        self.assertEqual(set(res["counts"]), {"read", "write", "fwd"})
        self.assertEqual(res["limits"], {"read": 200, "write": 20, "fwd": 6})
        self.assertEqual(_journal_lines(), before)


class TestProgramsAndManifests(unittest.TestCase):
    def test_list_programs_finds_manifests(self):
        res = server.list_programs()
        self.assertTrue(res["ok"])
        self.assertGreaterEqual(res["_total"], 91)
        self.assertGreaterEqual(len(res["_manifests"]), 26)
        self.assertTrue(all(m.endswith(".manifest.json") for m in res["_manifests"]))

    def test_get_manifest_roundtrip_and_missing(self):
        res = server.get_manifest("blog_exp1_reading_weights")
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["manifest"]["programa"], "blog_exp1_reading_weights")
        self.assertTrue(server.get_manifest("blog_exp1_reading_weights.manifest.json")["ok"])
        missing = server.get_manifest("no_existe")
        self.assertFalse(missing["ok"])
        self.assertGreaterEqual(missing["available_count"], 26)

    def test_get_program_source_confined(self):
        self.assertTrue(server.get_program_source("cc_vector")["ok"])
        self.assertTrue(server.get_program_source("cc_vector.wspl")["ok"])
        for escape in ("../../WSP-LANG", "../wsplang", "/etc/passwd"):
            self.assertFalse(server.get_program_source(escape)["ok"], escape)
            self.assertFalse(server.get_manifest(escape)["ok"], escape)


class TestSpec(unittest.TestCase):
    def test_index_is_small_and_section_bounded(self):
        index = server.get_spec()
        self.assertTrue(index["ok"])
        self.assertGreater(index["bytes"], 100_000)
        self.assertLess(len(json.dumps(index)), 5_000)
        self.assertGreaterEqual(len(index["sections"]), 7)
        self.assertEqual(index["doc"], "wsp-lang")
        self.assertEqual(index["path"], "WSPLang.md")
        self.assertGreaterEqual(index["spec07"]["notes_total"], 100)
        section = server.get_spec(section="2")
        self.assertTrue(section["ok"], section)
        self.assertIn("Syntax", section["section"])
        self.assertFalse(server.get_spec(section="no-existe-esto")["ok"])

    def test_round_note_routes_to_spec07(self):
        # Ronda 151: get_spec('9.114') no encontraba la nota porque
        # solo indexaba WSPLang.md; las notas §9.N viven en la spec 0.7.
        note = server.get_spec(section="9.114")
        self.assertTrue(note["ok"], note)
        self.assertEqual(note["doc"], "0.7")
        self.assertEqual(note["path"], "docs/wsplang_0.7_spec.md")
        self.assertTrue(note["section"].startswith("9.114 "))
        self.assertIn("round 150", note["content"])
        forced = server.get_spec(section="9.113", doc="0.7")
        self.assertTrue(forced["ok"], forced)
        self.assertTrue(forced["section"].startswith("9.113 "))
        index07 = server.get_spec(doc="0.7")
        self.assertTrue(index07["ok"], index07)
        self.assertTrue(any(s["section"].startswith("9.114 ")
                            for s in index07["sections"]))
        self.assertFalse(server.get_spec(doc="no-existe")["ok"])

    def test_missing_section_error_is_bounded(self):
        # Ronda 153: pedir la nota siguiente, aún no escrita,
        # devolvía el índice entero de la spec 0.7 (8.793 bytes).
        res = server.get_spec(section="9.999")
        self.assertFalse(res["ok"])
        self.assertNotIn("sections", res)
        self.assertLess(len(json.dumps(res)), 2_000)
        self.assertGreater(res["sections_total"], 100)
        self.assertLessEqual(len(res["last_sections"]), 5)
        self.assertTrue(res["previous_note"].startswith("9."))
        thin = server.get_spec(section="no-existe-esto")
        self.assertFalse(thin["ok"])
        self.assertLess(len(json.dumps(thin)), 2_000)

    def test_spec_hint_names_last_note(self):
        # Ronda 154: las pistas nombraban 9.114, ya vieja;
        # deben seguir a la última nota §9.N existente.
        last = server.get_spec()["spec07"]["last_note"]
        self.assertIn(f"section='{last}'",
                      server.get_spec()["hint"])
        self.assertIn(f"section='{last}'",
                      server.get_spec(
                          section="9.999")["hint"])


class TestValidateAndCheck(unittest.TestCase):
    def test_validate_syntax_invalid_has_errors(self):
        res = server.validate_syntax("esto no es un programa\n")
        self.assertFalse(res["valid"])
        self.assertTrue(res["errors"])

    def test_validate_syntax_empty(self):
        self.assertFalse(server.validate_syntax("  \n")["valid"])

    def test_check_real_program_valid(self):
        res = server.check_program("programs/cc_vector.wspl")
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["valid"])
        self.assertIn("[PASS]", res["output"])

    def test_example_program_passes_check_and_compile(self):
        # retos/wsplang/example.wspl era sintaxis 0.1 y el motor 1.0.0 lo
        # rechazaba; actualizado 2026-12-20 a un ejemplo mínimo válido.
        res = server.check_program("retos/wsplang/example.wspl")
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["valid"])
        compiled = server.compile_program("retos/wsplang/example.wspl")
        self.assertTrue(compiled["ok"], compiled)
        self.assertEqual(compiled["pasos"][0]["op"], "semantic_map")


class TestCompareRuns(unittest.TestCase):
    def test_missing_run_is_clean_error(self):
        res = server.compare_runs("rig_runs/no-existe.json", "tampoco")
        self.assertFalse(res["ok"])
        self.assertIn("list_rig_runs", res["hint"])

    def test_rig_stem_normalizes_paths(self):
        runs = server.list_rig_runs()["runs"]
        self.assertTrue(runs)
        stem = runs[0]
        self.assertEqual(server._rig_stem(stem), stem)
        self.assertEqual(server._rig_stem(f"rig_runs/{stem}.json"), stem)
        self.assertIsNone(server._rig_stem("no-existe"))


class TestRoundWork(unittest.TestCase):
    def test_round_status_reads_spec_and_tests(self):
        before = _journal_lines()
        res = server.round_status()
        self.assertTrue(res["ok"], res)
        self.assertGreaterEqual(res["spec_notes_total"], 100)
        self.assertTrue(res["last_spec_note"]["section"].startswith("9."))
        self.assertGreaterEqual(res["last_round_test"]["round"], 149)
        n = int(res["last_spec_note"]["section"].split(".")[1])
        self.assertEqual(res["next_spec_section"], f"9.{n + 1}")
        self.assertEqual(res["last_note_round"],
                         res["last_round_test"]["round"])
        self.assertTrue(res["consistent"])
        self.assertEqual(res["next_round"],
                         res["last_round_test"]["round"] + 1)
        self.assertEqual(_journal_lines(), before)

    def test_validate_plan_complete_and_missing(self):
        plan = ("Puerta declarada antes de medir, sin mover: deriva >=90%. "
                "Atribuciones completas de controles y brazos. "
                "Controles sin_clase, clase_revuelta, pieza_apagada. "
                "Base apagada reproduce la ronda anterior cifra a cifra. "
                "Veredicto honesto, negativo si no cruza. "
                "MCP usado y mejorado en la ronda. "
                "Sin commit ni push; excluir data/nanowsp_key.npz. "
                "Humo previo de 20 semillas sin puerta medida; "
                "riesgos declarados. Nada encolado; la cadena elige. "
                "Suite completa, ruff limpio, nota fechada en spec "
                "0.7 §9.119 y entrada en WSPLang.md "
                "preservando el historico. "
                "HEAD remoto verificado al empezar y al cerrar; "
                "tests nuevos; git diff --check limpio. "
                "Heredero y fresh; bytes entrenados ≤ 4096. "
                "Nivel 5 ≥ 90; deriva larga 350-650; invertido "
                "entero; puerta de la 77 entera. "
                "Herencia entera valor200 comidas200 dolores200; "
                "nivel 4 ≥ 100; clase x lado; "
                "ley cambiante; dos veces; deriva vieja 400-600. "
                "Bayas; base107; ley que nace invertida. "
                "Gradiente solo; dosis contada; sin op nuevo "
                "y sin bytes nuevos; clases anteriores "
                "intactas. Supervivencia ≥ 90 %; comidas "
                "≥ 60; dolores ≤ 10. Protocolo: 60 semillas, "
                "1000 latidos por mundo, entrenamiento mixto "
                "2/bayas/3/bayas/4/5, heredero de bytes, "
                "epsilon 0,1 entrenando y epsilon 0,02 "
                "heredero y fresh, con "
                "aptitud sobre el gradiente. "
                "Inversion en 500; cambios 333 y 666. "
                "Sin clase inerte; congelado no entra; "
                "nada nuevo viaja en los bytes. "
                "Demo con checkpoint; False es la ronda anterior "
                "con bytes identicos; entrenando igual que la base. "
                "Signos contados; fresh en bayas declarado. "
                "Dosis contada en latidos. "
                "Puerta vieja entera como no-regresion; "
                "demo de 7080 pruebas. Variantes solo en "
                "evaluacion; candidato entero en el humo. "
                "Fichero ajeno que no se toca.")
        res = server.validate_plan(plan)
        self.assertTrue(res["valid"], res)
        self.assertEqual(res["missing"], [])
        thin = server.validate_plan("# Plan\n\nHacer cosas y medir.\n")
        self.assertFalse(thin["valid"])
        self.assertEqual({m["check"] for m in thin["missing"]},
                         {"puerta", "controles_sin_clase",
                          "controles_clase_revuelta",
                          "controles_pieza_apagada", "base",
                          "base_cifra", "veredicto",
                          "mcp", "sin_push", "exclusion", "humo",
                          "riesgos", "suite", "ruff", "nota_spec",
                          "nota_wsp", "head_remoto", "tests_nuevos",
                          "diff_check", "fresh", "bytes", "nivel_5",
                          "deriva_larga", "invertido", "puerta_77",
                          "herencia", "nivel_4", "clase_x_lado",
                          "ley_cambiante", "dos_veces",
                          "deriva_vieja", "bayas", "base107",
                          "nace_invertida", "gradiente", "dosis",
                          "sin_op_bytes", "clases_intactas",
                          "supervivencia_90", "comidas_60",
                          "dolores_10", "semillas_60",
                          "latidos_1000", "nivel_4_100",
                          "nivel_5_90", "sin_bytes_nuevos",
                          "bytes_4096", "herencia_valor200",
                          "herencia_comidas200",
                          "herencia_dolores200",
                          "epsilon_protocolo",
                          "aptitud_invertido",
                          "epsilon_nacer",
                          "entrenamiento_mixto",
                          "inversion_500",
                          "cambios_333_666",
                          "deriva_larga_rango",
                          "deriva_vieja_rango",
                          "entrenamiento_secuencia",
                          "heredero_bytes",
                          "nada_encolado_cadena",
                          "humo_20_semillas",
                          "humo_sin_puerta",
                          "historico_preservado",
                          "sin_clase_inerte",
                          "congelado_no_entra",
                          "nada_nuevo_viaja",
                          "puerta_sin_mover",
                          "declarada_antes",
                          "atribuciones_completas",
                          "checkpoint_demo",
                          "parametro_apagado",
                          "bytes_identicos",
                          "entrenando_base", "signos",
                          "fresh_bayas", "dosis_latidos",
                          "head_empezar_cerrar",
                          "no_regresion", "demo_7080",
                          "variantes_evaluacion",
                          "candidato_entero",
                          "no_tocar_ajeno"})
        self.assertFalse(server.validate_plan("  ")["valid"])
        # Ronda 156: mencionar «spec» o «ruff» a secas ya no da
        # por declaradas la nota, la entrada ni la suite.
        loose = server.validate_plan(
            plan.replace("Suite completa, ruff limpio, nota fechada "
                         "en spec 0.7 §9.119 y entrada en WSPLang.md "
                         "preservando el historico.",
                         "Ruff y spec. preservando el historico."))
        self.assertFalse(loose["valid"])
        self.assertEqual({m["check"] for m in loose["missing"]},
                         {"suite", "nota_spec", "nota_wsp"})
        # Ronda 157: decir «controles» y «base» a secas ya no
        # da por declarados los tres controles ni la
        # reproducción cifra a cifra.
        vague = server.validate_plan(
            plan.replace("Controles sin_clase, clase_revuelta, "
                         "pieza_apagada. Base apagada reproduce la "
                         "ronda anterior cifra a cifra.",
                         "Controles y base."))
        self.assertFalse(vague["valid"])
        self.assertEqual({m["check"] for m in vague["missing"]},
                         {"controles_sin_clase",
                          "controles_clase_revuelta",
                          "controles_pieza_apagada", "base_cifra"})
        # Ronda 158: HEAD remoto, tests nuevos y diff --check
        # también se exigen; sin ellos el plan no es válido.
        no_close = server.validate_plan(plan.replace(
            " HEAD remoto verificado al empezar y al cerrar; "
            "tests nuevos; git diff --check limpio.", ""))
        self.assertFalse(no_close["valid"])
        self.assertEqual({m["check"] for m in no_close["missing"]},
                         {"head_remoto", "tests_nuevos",
                          "diff_check",
                          "head_empezar_cerrar"})
        # Ronda 159: el brazo fresh y el presupuesto de
        # bytes 4096 tambien se exigen; sin ellos el plan
        # no es valido aunque declare todo lo demas.
        no_fresh = server.validate_plan(plan.replace(
            " Heredero y fresh; bytes entrenados ≤ 4096.", ""))
        self.assertFalse(no_fresh["valid"])
        # (desde la 171 «fresh» tambien vive en el epsilon
        # 0,02 heredero y fresh, y sobrevive a este recorte)
        self.assertEqual({m["check"] for m in no_fresh["missing"]},
                         {"bytes", "bytes_4096"})
        # Ronda 160: nivel 5, deriva larga, invertido y la
        # puerta de la 77 tambien se exigen; sin ellos el plan
        # no es valido aunque declare todo lo demas.
        no_gate = server.validate_plan(plan.replace(
            " Nivel 5 ≥ 90; deriva larga 350-650; invertido "
            "entero; puerta de la 77 entera.", ""))
        self.assertFalse(no_gate["valid"])
        self.assertEqual({m["check"] for m in no_gate["missing"]},
                         {"nivel_5", "deriva_larga", "invertido",
                          "puerta_77", "nivel_5_90",
                          "deriva_larga_rango"})
        # Ronda 162: bayas, base107 y ley que nace invertida
        # tambien se exigen; sin ellos el plan no es valido.
        no_old = server.validate_plan(plan.replace(
            " Bayas; base107; ley que nace invertida.", ""))
        self.assertFalse(no_old["valid"])
        # (desde la 174 «bayas» tambien vive en la secuencia
        # de entrenamiento y sobrevive a este recorte)
        self.assertEqual({m["check"] for m in no_old["missing"]},
                         {"base107", "nace_invertida"})
        # Ronda 162: una frase partida entre dos lineas del
        # plan sigue declarada; el blanco se normaliza.
        wrapped = server.validate_plan(plan.replace(
            "ley que nace invertida", "ley que nace\ninvertida"))
        self.assertTrue(wrapped["valid"], wrapped)
        # Ronda 163: gradiente solo, dosis contada, sin op
        # nuevo y clases anteriores intactas tambien se
        # exigen; sin ellos el plan no es valido.
        no_piece = server.validate_plan(plan.replace(
            " Gradiente solo; dosis contada; sin op nuevo "
            "y sin bytes nuevos; clases anteriores "
            "intactas.", "").replace(
            " Dosis contada en latidos.", ""))
        self.assertFalse(no_piece["valid"])
        self.assertEqual({m["check"] for m in no_piece["missing"]},
                         {"gradiente", "dosis", "sin_op_bytes",
                          "clases_intactas",
                          "sin_bytes_nuevos",
                          "dosis_latidos"})
        # Ronda 164: los umbrales numericos de la puerta
        # tambien se exigen; declarar la puerta sin numeros
        # no es valido aunque declare todo lo demas.
        no_numbers = server.validate_plan(plan.replace(
            " Supervivencia ≥ 90 %; comidas "
            "≥ 60; dolores ≤ 10.", "").replace(
            "deriva >=90%", "deriva").replace(
            "Nivel 5 ≥ 90", "Nivel 5").replace(
            "nivel 4 ≥ 100", "nivel 4"))
        self.assertFalse(no_numbers["valid"])
        self.assertEqual(
            {m["check"] for m in no_numbers["missing"]},
            {"supervivencia_90", "comidas_60", "dolores_10",
             "nivel_4_100", "nivel_5_90"})
        # Ronda 165: el protocolo 60 semillas y 1000
        # latidos tambien se exige; sin el, plan no valido.
        no_protocol = server.validate_plan(plan.replace(
            " Protocolo: 60 semillas, "
            "1000 latidos por mundo, entrenamiento mixto "
                "2/bayas/3/bayas/4/5, heredero de bytes, "
            "epsilon 0,1 entrenando y epsilon 0,02 "
            "heredero y fresh, con "
            "aptitud sobre el gradiente.",
            ""))
        self.assertFalse(no_protocol["valid"])
        self.assertEqual(
            {m["check"] for m in no_protocol["missing"]},
            {"semillas_60", "latidos_1000",
             "epsilon_protocolo", "aptitud_invertido",
             "epsilon_nacer", "entrenamiento_mixto",
             "entrenamiento_secuencia", "heredero_bytes"})
        # Ronda 171: el epsilon 0,02 de heredero y fresh
        # y el entrenamiento mixto tambien se exigen;
        # declarar el epsilon 0,1 a secas no basta.
        no_birth = server.validate_plan(plan.replace(
            "entrenamiento mixto ", "").replace(
            "epsilon 0,02 heredero y fresh", "0,02 al nacer"))
        self.assertFalse(no_birth["valid"])
        self.assertEqual(
            {m["check"] for m in no_birth["missing"]},
            {"epsilon_nacer", "entrenamiento_mixto"})
        # Ronda 172: la inversion en 500 y los cambios
        # 333 y 666 tambien se exigen; declarar los
        # mundos sin sus pasos no basta.
        no_steps = server.validate_plan(plan.replace(
            " Inversion en 500; cambios 333 y 666.", ""))
        self.assertFalse(no_steps["valid"])
        self.assertEqual(
            {m["check"] for m in no_steps["missing"]},
            {"inversion_500", "cambios_333_666"})
        # Ronda 173: los rangos de deriva tambien se
        # exigen; nombrar las derivas sin rango no basta.
        no_ranges = server.validate_plan(plan.replace(
            "deriva larga 350-650", "deriva larga").replace(
            "deriva vieja 400-600", "deriva vieja"))
        self.assertFalse(no_ranges["valid"])
        self.assertEqual(
            {m["check"] for m in no_ranges["missing"]},
            {"deriva_larga_rango", "deriva_vieja_rango"})
        # Ronda 174: la secuencia de entrenamiento y el
        # heredero de bytes tambien se exigen; decir
        # «entrenamiento mixto» o «heredero» a secas no basta.
        no_seq = server.validate_plan(plan.replace(
            "2/bayas/3/bayas/4/5, heredero de bytes, ", ""))
        self.assertFalse(no_seq["valid"])
        self.assertEqual(
            {m["check"] for m in no_seq["missing"]},
            {"entrenamiento_secuencia", "heredero_bytes"})
        # Ronda 175: nada encolado y el humo de 20
        # semillas tambien se exigen; decir «humo» a
        # secas no basta.
        no_chain = server.validate_plan(plan.replace(
            "Humo previo de 20 semillas", "Humo previo").replace(
            " Nada encolado; la cadena elige.", ""))
        self.assertFalse(no_chain["valid"])
        self.assertEqual(
            {m["check"] for m in no_chain["missing"]},
            {"nada_encolado_cadena", "humo_20_semillas"})
        # Ronda 176: el humo sin puerta medida y el
        # historico preservado tambien se exigen; decir
        # «humo de 20 semillas» o «entrada» a secas no basta.
        no_smoke_gate = server.validate_plan(plan.replace(
            " sin puerta medida", "").replace(
            " preservando el historico", ""))
        self.assertFalse(no_smoke_gate["valid"])
        self.assertEqual(
            {m["check"] for m in no_smoke_gate["missing"]},
            {"humo_sin_puerta", "historico_preservado"})
        # Ronda 177: sin clase inerte, congelado no
        # entra y nada nuevo viaja tambien se exigen;
        # decir «sin op nuevo» a secas no basta.
        no_inert = server.validate_plan(plan.replace(
            "Sin clase inerte; congelado no entra; "
            "nada nuevo viaja en los bytes.", ""))
        self.assertFalse(no_inert["valid"])
        self.assertEqual(
            {m["check"] for m in no_inert["missing"]},
            {"sin_clase_inerte", "congelado_no_entra",
             "nada_nuevo_viaja"})
        # Ronda 178: la puerta sin mover, declarada
        # antes de medir y las atribuciones completas
        # tambien se exigen; decir «puerta» a secas no basta.
        no_gate = server.validate_plan(plan.replace(
            "Puerta declarada antes de medir, sin mover: ",
            "Puerta: ").replace(
            "Atribuciones completas de controles y brazos. ",
            ""))
        self.assertFalse(no_gate["valid"])
        self.assertEqual(
            {m["check"] for m in no_gate["missing"]},
            {"puerta_sin_mover", "declarada_antes",
             "atribuciones_completas"})
        # Ronda 179: el checkpoint de la demo y el
        # parametro apagado tambien se exigen; decir
        # «base» a secas no basta.
        no_ckpt = server.validate_plan(plan.replace(
            "Demo con checkpoint; False es la ronda anterior "
            "con bytes identicos; entrenando igual que la base.",
            ""))
        self.assertFalse(no_ckpt["valid"])
        self.assertEqual(
            {m["check"] for m in no_ckpt["missing"]},
            {"checkpoint_demo", "parametro_apagado",
             "bytes_identicos", "entrenando_base"})
        # Ronda 180: los bytes identicos del parametro
        # apagado y entrenando igual que la base tambien se
        # exigen; decir «False es la anterior» no basta.
        no_bytes_id = server.validate_plan(plan.replace(
            "con bytes identicos; entrenando igual que la base.",
            ""))
        self.assertFalse(no_bytes_id["valid"])
        self.assertEqual(
            {m["check"] for m in no_bytes_id["missing"]},
            {"bytes_identicos", "entrenando_base"})
        # Ronda 181: los signos de clase x lado y el
        # fresh en bayas tambien se exigen; decir
        # «clase x lado» o «bayas» a secas no basta.
        no_signos = server.validate_plan(plan.replace(
            " Signos contados; fresh en bayas declarado.",
            ""))
        self.assertFalse(no_signos["valid"])
        self.assertEqual(
            {m["check"] for m in no_signos["missing"]},
            {"signos", "fresh_bayas"})
        # Ronda 182: la dosis contada en latidos y el
        # HEAD remoto al empezar y al cerrar tambien se
        # exigen; decir «dosis» o «head remoto» no basta.
        no_dosis = server.validate_plan(plan.replace(
            " Dosis contada en latidos.", "").replace(
            "al empezar y al cerrar", "al empezar"))
        self.assertFalse(no_dosis["valid"])
        self.assertEqual(
            {m["check"] for m in no_dosis["missing"]},
            {"dosis_latidos", "head_empezar_cerrar"})
        # Ronda 183: la puerta vieja entera como
        # no-regresion y la demo de 7080 pruebas tambien
        # se exigen; decir «puerta» o «demo» no basta.
        no_reg = server.validate_plan(plan.replace(
            " Puerta vieja entera como no-regresion; "
            "demo de 7080 pruebas.", ""))
        self.assertFalse(no_reg["valid"])
        self.assertEqual(
            {m["check"] for m in no_reg["missing"]},
            {"no_regresion", "demo_7080"})
        # Ronda 184: las variantes solo en evaluacion y
        # el candidato entero del humo tambien se
        # exigen; decir «humo» a secas no basta.
        no_var = server.validate_plan(plan.replace(
            " Variantes solo en evaluacion; candidato "
            "entero en el humo.", ""))
        self.assertFalse(no_var["valid"])
        self.assertEqual(
            {m["check"] for m in no_var["missing"]},
            {"variantes_evaluacion", "candidato_entero"})
        # Ronda 187: el fichero ajeno que no se toca
        # tambien se exige cuando hay un PR pendiente.
        no_ajeno = server.validate_plan(plan.replace(
            " Fichero ajeno que no se toca.", ""))
        self.assertFalse(no_ajeno["valid"])
        self.assertEqual(
            {m["check"] for m in no_ajeno["missing"]},
            {"no_tocar_ajeno"})
        # Ronda 167: el umbral nivel 5 ≥ 90 y «sin bytes
        # nuevos» por separado tambien se exigen.
        no_level5 = server.validate_plan(plan.replace(
            "Nivel 5 ≥ 90", "Nivel 5"))
        self.assertFalse(no_level5["valid"])
        self.assertEqual(
            {m["check"] for m in no_level5["missing"]},
            {"nivel_5_90"})
        no_bytes = server.validate_plan(plan.replace(
            "sin op nuevo y sin bytes nuevos",
            "sin op nuevo"))
        self.assertFalse(no_bytes["valid"])
        self.assertEqual(
            {m["check"] for m in no_bytes["missing"]},
            {"sin_bytes_nuevos"})
        # Ronda 168: el umbral bytes ≤ 4096 y el
        # valor200 de la herencia tambien se exigen;
        # decir «4096» o «herencia» a secas no basta.
        no_budget = server.validate_plan(plan.replace(
            "bytes entrenados ≤ 4096", "bytes entrenados 4096"))
        self.assertFalse(no_budget["valid"])
        self.assertEqual(
            {m["check"] for m in no_budget["missing"]},
            {"bytes_4096"})
        no_value = server.validate_plan(plan.replace(
            "Herencia entera valor200", "Herencia entera"))
        self.assertFalse(no_value["valid"])
        self.assertEqual(
            {m["check"] for m in no_value["missing"]},
            {"herencia_valor200"})
        # Ronda 169: las guardas comidas200 y dolores200
        # de la herencia tambien se exigen; declarar el
        # valor200 a secas no basta.
        no_guards = server.validate_plan(plan.replace(
            "valor200 comidas200 dolores200", "valor200"))
        self.assertFalse(no_guards["valid"])
        self.assertEqual(
            {m["check"] for m in no_guards["missing"]},
            {"herencia_comidas200", "herencia_dolores200"})
        # Ronda 166: un plan lateral completo es valido en
        # modo lateral e invalido en modo round, y un plan
        # de ronda sigue valido en modo round. Cinco
        # laterales seguidas salian invalidas con decenas
        # de comprobaciones de cadena ausentes.
        lateral = ("Puerta declarada antes de medir a igual "
                   "presupuesto de bytes 4096, exactitud "
                   "100 % en retenido. Brazos: compilado y "
                   "store. Controles: "
                   "control revuelto que no debe cruzar. "
                   "Riesgos declarados; parada declarada si "
                   "no cruza. Veredicto honesto, parcial si "
                   "cruza un subconjunto. MCP usado y "
                   "mejorado. Sin commit ni push. Nada "
                   "encolado. Sin tocar la ronda en curso "
                   "ni la cadena. Control constante, "
                   "checkpoint y metrica secundaria "
                   "correlacion ≥ 0,8.")
        res_lat = server.validate_plan(lateral, kind="lateral")
        self.assertTrue(res_lat["valid"], res_lat)
        self.assertEqual(res_lat["kind"], "lateral")
        self.assertFalse(server.validate_plan(lateral)["valid"])
        self.assertTrue(server.validate_plan(plan)["valid"])
        thin_lat = server.validate_plan(
            "Puerta y medir.", kind="lateral")
        self.assertFalse(thin_lat["valid"])
        self.assertIn("parada",
                      {m["check"] for m in thin_lat["missing"]})
        # Ronda 185: un plan lateral hueco de solo
        # palabras clave ya no valida; faltan umbral
        # numerico y retenido/OOD.
        hollow = server.validate_plan(
            "# Plan lateral de sonda\n\nPuerta: ya veremos. "
            "Control revuelto declarado. Presupuesto 4096 "
            "bytes. Riesgo: ninguno. Parada si no cruza. "
            "Veredicto honesto. MCP usado. Sin commit ni "
            "push. Nada encolado. Sin tocar la ronda en "
            "curso.\n", kind="lateral")
        self.assertFalse(hollow["valid"])
        self.assertTrue(
            {"umbral_numerico", "retenido_ood",
             "constante", "checkpoint",
             "metrica_secundaria"}
            <= {m["check"] for m in hollow["missing"]})
        bad_kind = server.validate_plan(lateral, kind="otro")
        self.assertFalse(bad_kind["valid"])
        self.assertIn("kind", bad_kind["error"])
        # Equivalentes reales (planes FWEM y weight-xray,
        # 2026-12-22): «no toca la ronda 164», control sin
        # perturbar, bytes contados/leídos y «Negativa si…»
        # declaran el núcleo lateral; las agujas literales los
        # dejaban fuera con el plan completo.
        real = ("Puerta, declarada antes de medir. No toca la "
                "ronda 164 ni ficheros de rondas. Sin commit ni "
                "push. Controles obligatorios: el control sin "
                "perturbar no debe marcar nada. Bytes contados y "
                "declarados: bytes leídos de disco o transferidos, "
                "con --max-gb acotado. Riesgos declarados. "
                "Negativa si no detecta ningún hallazgo: no se "
                "pasa al paso 2. Veredicto honesto, parcial si "
                "cruza parte. MCP usado de verdad. Nada encolado "
                "a la cadena, la cadena elige. Umbral: "
                "exactitud en retenido, brazo control. "
                "Constante, checkpoint y dolores ≤ 10.")
        res_real = server.validate_plan(real, kind="lateral")
        self.assertTrue(res_real["valid"], res_real)
        self.assertFalse(server.validate_plan(real)["valid"])
        # Y el núcleo sigue exigiendo: sin parada ni bytes, no.
        thin_real = server.validate_plan(
            real.replace("Negativa si no detecta ningún hallazgo: "
                         "no se pasa al paso 2.", "")
                .replace("Bytes contados y declarados: bytes "
                         "leídos de disco o transferidos, con "
                         "--max-gb acotado.", ""),
            kind="lateral")
        self.assertFalse(thin_real["valid"])
        self.assertEqual({m["check"] for m in thin_real["missing"]},
                         {"parada", "bytes"})


class TestRunContract(unittest.TestCase):
    def test_bounded_keeps_head_and_tail(self):
        text, truncated = server._bounded("a" * 100 + "b" * 100, limit=50)
        self.assertTrue(truncated)
        self.assertTrue(text.startswith("a"))
        self.assertTrue(text.endswith("b"))

    def test_server_info(self):
        res = server.server_info()
        self.assertTrue(res["ok"])
        self.assertGreaterEqual(res["manifests_total"], 26)
        self.assertIn("default_gguf_exists", res)


def _write_safetensors(path, tensors):
    """tensors: {nombre: (shape, [floats])} en F32, formato real."""
    header = {}
    blob = b""
    for name, (shape, values) in tensors.items():
        raw = struct.pack(f"<{len(values)}f", *values)
        header[name] = {"dtype": "F32", "shape": shape,
                        "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    head = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(head)) + head + blob)


class TestModelReview(unittest.TestCase):
    """Lateral MCP modelos 2026-12-21: los modelos reales son
    safetensors y wsp_* solo leía GGUF (traceback incluido)."""

    def _model(self, tmp, scale=1.0):
        tensors = {"model.embed_tokens.weight": ([4, 2], [0.5] * 8)}
        for i in range(4):
            tensors[f"model.layers.{i}.input_layernorm.weight"] = (
                [2], [scale * (i + 1), 0.0])
            tensors[f"model.layers.{i}.mlp.down_proj.weight"] = (
                [2, 2], [0.25, 0.0, 0.0, 0.0])
        path = Path(tmp) / "model.safetensors"
        _write_safetensors(path, tensors)
        (Path(tmp) / "config.json").write_text(json.dumps(
            {"model_type": "qwen2", "hidden_size": 2,
             "num_hidden_layers": 4}), encoding="utf-8")
        return str(path)

    def test_summary_patterns_and_no_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._model(tmp)
            before = _journal_lines()
            res = server.model_summary(tmp)  # directorio HF
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["format"], "safetensors")
            self.assertEqual(res["tensors_total"], 9)
            self.assertEqual(res["params_total"], 8 + 4 * 2 + 4 * 4)
            self.assertEqual(res["config"]["num_hidden_layers"], 4)
            self.assertEqual(res["layer_norms"]["input_layernorm.weight"],
                             [1.0, 2.0, 3.0, 4.0])
            joined = " | ".join(res["patterns"])
            self.assertIn("idénticos", joined)       # down_proj repetido
            self.assertIn("normas uniformes", joined)
            self.assertIn("x4.00 con la profundidad", joined)
            self.assertEqual(_journal_lines(), before)

    def test_diff_localizes_one_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self._model(tmp)
            other = Path(tmp) / "b.safetensors"
            tensors = {"model.embed_tokens.weight": ([4, 2], [0.5] * 8)}
            for i in range(4):
                tensors[f"model.layers.{i}.input_layernorm.weight"] = (
                    [2], [float(i + 1), 0.0])
                tensors[f"model.layers.{i}.mlp.down_proj.weight"] = (
                    [2, 2], [0.25, 0.0, 0.0, 0.0])
            tensors["model.layers.2.mlp.down_proj.weight"] = (
                [2, 2], [0.5, 0.0, 0.0, 0.0])
            _write_safetensors(other, tensors)
            res = server.model_diff(a, str(other))
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["changed_total"], 1)
            self.assertEqual(res["changed"][0]["tensor"],
                             "model.layers.2.mlp.down_proj.weight")
            self.assertEqual(res["changed"][0]["changed"], 1)
            self.assertAlmostEqual(res["changed"][0]["rel_norm"], 1.0)

    def test_wsp_tools_reject_safetensors_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._model(tmp)
            before = _journal_lines()
            for res in (server.wsp_info(path), server.wsp_tensors(path),
                        server.wsp_sha(path),
                        server.wsp_diff(path, path)):
                self.assertFalse(res["ok"])
                self.assertIn("model_summary", res["hint"])
                self.assertNotIn("Traceback", json.dumps(res))
            self.assertEqual(_journal_lines(), before)
            self.assertFalse(server.model_summary("no/existe")["ok"])
            self.assertFalse(server.model_diff(path, "no/existe")["ok"])

    def test_outliers_kurtosis_dead_columns_exact(self):
        # Lateral-xray 2026-12-22: spike por canal (max|w| del canal
        # / mediana del RMS de canales no nulos, mejor eje, definición
        # weight-xray), curtosis en exceso y columnas muertas exactas.
        # Fixture con valores conocidos:
        #   filas RMS .5, √5/2, √5/2, .5 -> mediana .809017;
        #   spike filas 2/.809017 = 2.472; columnas dan 1.657.
        #   curtosis: media .25, var .6875 -> exceso 1.8017.
        #   columnas 1 (+0.0 y -0.0) y 3 enteras a cero: 2 muertas.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            _write_safetensors(path, {
                "model.layers.0.self_attn.o_proj.weight": ([4, 4], [
                    1.0, 0.0, 0.0, 0.0,
                    1.0, -0.0, 2.0, 0.0,
                    1.0, 0.0, -2.0, 0.0,
                    1.0, -0.0, 0.0, 0.0]),
                "model.layers.0.input_layernorm.weight": ([4],
                                                         [1.0] * 4)})
            res = server.model_summary(str(path))
            self.assertTrue(res["ok"], res)
            top = res["outliers"][0]
            self.assertEqual(top["tensor"],
                             "model.layers.0.self_attn.o_proj.weight")
            self.assertAlmostEqual(top["spike_ratio"], 2.472, places=3)
            self.assertEqual(top["spike_axis"], "out_channel")
            self.assertAlmostEqual(top["excess_kurtosis"], 1.8017,
                                   places=4)
            self.assertEqual(top["dead_columns"], 2)
            self.assertEqual(top["dead_rows"], 0)
            self.assertEqual(res["dead_columns_total"], 2)
            self.assertEqual(res["columns_total"], 4)
            self.assertEqual(res["nonfinite_total"], 0)
            self.assertTrue(any("columnas muertas exactas" in p
                                for p in res["patterns"]))

    def test_remote_summary_by_http_ranges(self):
        # model_summary remoto por rangos: inventario completo desde
        # la cabecera, métricas de tensores muestreados dentro del
        # presupuesto, sin descargar el fichero entero. Servidor
        # local simulado con Range, redirección (como resolve de HF)
        # y una ruta que ignora Range.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            tensors = {}
            for i in range(10):
                tensors[f"model.layers.{i}.mlp.down_proj.weight"] = (
                    [64, 64], [0.25] * 4096)
            _write_safetensors(path, tensors)
            blob = path.read_bytes()
            config = json.dumps({"model_type": "qwen2",
                                 "num_hidden_layers": 10}).encode()

            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_GET(self):
                    if self.path == "/redir/model.safetensors":
                        self.send_response(302)
                        self.send_header(
                            "Location", "/repo/model.safetensors")
                        self.end_headers()
                        return
                    if self.path.endswith("/config.json"):
                        body = config
                    elif self.path.endswith("model.safetensors"):
                        body = blob
                    else:
                        self.send_response(404)
                        self.end_headers()
                        return
                    rng = self.headers.get("Range")
                    if rng and not self.path.startswith("/norange"):
                        start, end = (int(x) for x in
                                      rng.removeprefix("bytes=")
                                      .split("-"))
                        chunk = body[start:end + 1]
                        self.send_response(206)
                        self.send_header(
                            "Content-Range",
                            f"bytes {start}-{end}/{len(body)}")
                        self.send_header("Content-Length",
                                         str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                    else:  # ignora Range: 200 con el cuerpo entero
                        self.send_response(200)
                        self.send_header("Content-Length",
                                         str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)

            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0),
                                                    Handler)
            threading.Thread(target=httpd.serve_forever,
                             daemon=True).start()
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                res = server.model_summary(
                    f"{base}/redir/model.safetensors",
                    max_bytes=64 * 1024, sample_tensors=2)
                self.assertTrue(res["ok"], res)
                self.assertEqual(res["format"], "safetensors-remote")
                self.assertEqual(res["tensors_total"], 10)
                self.assertEqual(res["params_total"], 10 * 4096)
                self.assertEqual(len(res["sampled_tensors"]), 2)
                self.assertLess(res["bytes_transferred"], len(blob))
                self.assertEqual(res["config"]["num_hidden_layers"], 10)
                self.assertEqual(res["dead_columns_total"], 0)
                # Presupuesto que no deja caber ningún tensor:
                # inventario sí, muestra vacía, sin fingir métricas.
                tight = server.model_summary(
                    f"{base}/repo/model.safetensors",
                    max_bytes=4096, sample_tensors=2)
                self.assertTrue(tight["ok"], tight)
                self.assertEqual(tight["sampled_tensors"], [])
                self.assertEqual(tight["outliers"], [])
                # Servidor que ignora Range: error limpio, sin
                # descargar el fichero entero.
                no_range = server.model_summary(
                    f"{base}/norange/model.safetensors")
                self.assertFalse(no_range["ok"])
                self.assertIn("Range", no_range["error"])
                self.assertEqual(no_range["bytes_transferred"], 0)
            finally:
                httpd.shutdown()


if __name__ == "__main__":
    unittest.main()
