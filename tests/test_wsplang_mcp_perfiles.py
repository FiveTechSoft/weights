"""Tests de la mejora MCP de lateral-mcp-looped (2026-12-26),
integrada en el cierre 1.0: perfiles opt-in de validate_plan,
warnings, base_note y errores limpios de wsp_stats/rows/delta.
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))

import wsplang_mcp_server as server  # noqa: E402

# Plan lateral completo según el núcleo vigente (17 comprobaciones),
# el mismo que la suite del repo da por válido.
BASE = ("Puerta declarada antes de medir a igual "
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

EXTRAS = {
    "externo": (" Licencia y procedencia declaradas; el codigo de "
                "terceros solo se lee, no se ejecuta. Afirmacion del "
                "autor frente a medido propio y no reproducido. "
                "Escala del ruido en la perturbacion. Coste de "
                "inferencia por bucle y bucles hasta punto fijo. "
                "Mecanismo dado o descubierto declarado."),
    "formula": (" Descripcion que viaja frente a artefacto "
                "materializado. Coste de reloj frente a entrenar. "
                "Estado del optimizador y sus bits. Descripcion "
                "incremental dado checkpoint. Simula el optimizador "
                "sobre linealizado, no forma cerrada. Suelo de "
                "descripcion: checkpoint comprimido, no FP32 crudo. "
                "Se linealiza logits frente a probabilidades. "
                "Hiperparametros libres: lr y semillas. Exacta bajo "
                "supuestos declarados. Historial en bytes de pesos "
                "pasados."),
    "entrenamiento": (" Estado del optimizador contado. Semilla y "
                      "orden de datos como estado; control de semilla "
                      "alterada. Retenido OOD compositivo, no iid. "
                      "Suelo del brazo de referencia y alias de la "
                      "particion. Curva OOD intermedia por tramos. "
                      "Receta justificada frente a la literatura, "
                      "regimen grokking. Etapa B bloqueada si la A "
                      "no cruza, veredicto propio."),
    "comparacion": (" Descripcion que viaja declarada. Bytes por "
                    "brazo con serializacion exacta. Tiempo de reloj "
                    "CPU frente a coste en experiencias. Presupuesto "
                    "de computo del brazo backprop de comparacion. "
                    "Masa residual al truncar top-k. Candidatos "
                    "emparejados: misma semilla, mismos bytes, misma "
                    "vida. Horizonte por tramos de vida. Estructura "
                    "dada o descubierta declarada."),
    "edicion": (" Curva hasta colapso al editar en flujo. Escala "
                "del ruido de la perturbacion. Control que retire "
                "la estructura: aditivo sin producto. Representacion "
                "contiene la ley, estructura dada o descubierta, "
                "frecuencias elegidas."),
}


class TestValidatePlanProfiles(unittest.TestCase):
    def test_base_lateral_sigue_valido_sin_perfil(self):
        res = server.validate_plan(BASE, kind="lateral")
        self.assertTrue(res["valid"], res)
        self.assertEqual(res["missing"], [])
        self.assertEqual(res["profile"], [])
        # Las cuatro universales faltan: warnings, no invalidan.
        self.assertEqual(
            {w["check"] for w in res["warnings"]},
            {"descripcion_viaja", "coste_reloj_experiencias",
             "estructura_dada_o_descubierta",
             "suelo_referencia_no_trivial"})

    def test_cada_perfil_exige_y_se_cumple(self):
        for profile, extra in EXTRAS.items():
            with self.subTest(profile=profile):
                thin = server.validate_plan(
                    BASE, kind="lateral", profile=profile)
                self.assertFalse(thin["valid"], thin)
                self.assertTrue(thin["missing"])
                full = server.validate_plan(
                    BASE + extra, kind="lateral", profile=profile)
                self.assertTrue(full["valid"], full)
                self.assertEqual(full["profile"], [profile])

    def test_perfiles_combinados_sin_duplicar(self):
        res = server.validate_plan(
            BASE + EXTRAS["formula"] + EXTRAS["entrenamiento"],
            kind="lateral", profile="formula,entrenamiento")
        self.assertTrue(res["valid"], res)
        self.assertEqual(len(res["present"]), len(set(res["present"])))
        # estado_optimizador está en ambos perfiles: una sola vez.
        self.assertEqual(res["present"].count("estado_optimizador"), 1)

    def test_perfil_desconocido_y_en_ronda(self):
        bad = server.validate_plan(BASE, kind="lateral", profile="magia")
        self.assertFalse(bad["valid"])
        self.assertIn("profile", bad["error"])
        bad2 = server.validate_plan(BASE, profile="externo")
        self.assertFalse(bad2["valid"])
        self.assertIn("lateral", bad2["error"])

    def test_warnings_no_duplican_obligatorias(self):
        res = server.validate_plan(
            BASE + EXTRAS["comparacion"], kind="lateral",
            profile="comparacion")
        self.assertTrue(res["valid"], res)
        warned = {w["check"] for w in res["warnings"]}
        self.assertNotIn("descripcion_viaja", warned)
        self.assertNotIn("estructura_dada_o_descubierta", warned)

    def test_base_note_stale_avisa_sin_invalidar(self):
        with mock.patch.object(server, "_last_spec_note",
                               return_value="9.200"):
            stale = server.validate_plan(
                BASE, kind="lateral", base_note="9.199")
            self.assertTrue(stale["valid"], stale)
            warn = [w for w in stale["warnings"]
                    if w["check"] == "base_note_stale"]
            self.assertEqual(len(warn), 1)
            self.assertEqual(warn[0]["declared"], "9.199")
            self.assertEqual(warn[0]["current"], "9.200")
            fresh = server.validate_plan(
                BASE, kind="lateral", base_note="9.200")
            self.assertNotIn("base_note_stale",
                             {w["check"] for w in fresh["warnings"]})

    def test_round_sin_cambio_de_esquema_esencial(self):
        res = server.validate_plan("Puerta y medir.")
        self.assertFalse(res["valid"])
        self.assertEqual(res["warnings"], [])
        self.assertEqual(res["profile"], [])


class TestWspExactTensor(unittest.TestCase):
    GGUF = "data/loop_control_vector.gguf"

    def test_stats_glob_error_limpio_sin_subproceso(self):
        res = server.wsp_stats(self.GGUF, "*")
        self.assertFalse(res["ok"])
        self.assertIn("nombre exacto", res["error"])
        self.assertNotIn("Traceback", json.dumps(res))
        self.assertNotIn("returncode", res)  # no se lanzó wsp.py

    def test_rows_y_delta_glob(self):
        self.assertFalse(server.wsp_rows(self.GGUF, "blk.*", "0")["ok"])
        self.assertFalse(
            server.wsp_delta(self.GGUF, self.GGUF, "*")["ok"])

    def test_ev_d_k_invalidos(self):
        self.assertIn("ev", server.wsp_stats(self.GGUF, "x", ev="diag")
                      ["error"])
        self.assertIn("k", server.wsp_stats(self.GGUF, "x", k=0)["error"])
        self.assertIn("d", server.wsp_delta(
            self.GGUF, self.GGUF, "x", d="diag")["error"])

    def test_tensor_ausente_sin_traceback(self):
        if not (ROOT / self.GGUF).exists():
            self.skipTest("sin GGUF de prueba en scratch")
        res = server.wsp_stats(self.GGUF, "tensor_que_no_existe")
        self.assertFalse(res["ok"])
        self.assertIn("no encontrado", res["error"])
        self.assertIn("wsp_tensors", res["hint"])
        self.assertNotIn("Traceback", json.dumps(res))


class TestStdio(unittest.TestCase):
    def test_initialize_initialized_tools_call_y_list(self):
        # Incidente diez-pasos: la segunda validación por stdio
        # devolvió solo initialize. Con stdin abierto hasta recibir
        # respuesta, el servidor responde a todo; cerrar stdin al
        # instante pierde la última petición en FastMCP (medido).
        msgs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "probe", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "validate_plan",
                        "arguments": {"text": BASE, "kind": "lateral",
                                      "profile": "externo"}}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        ]
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "engine" / "wsplang_mcp_server.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, cwd=ROOT)
        try:
            for m in msgs:
                proc.stdin.write(json.dumps(m) + "\n")
            proc.stdin.flush()
            ids = []
            while len(ids) < 3:
                line = proc.stdout.readline()
                self.assertTrue(line, "stdio cerró antes de responder")
                ids.append(json.loads(line)["id"])
            self.assertEqual(ids, [1, 2, 3])
        finally:
            proc.stdin.close()
            proc.wait(timeout=20)


if __name__ == "__main__":
    unittest.main()
