"""Tests for the MCP fix found by the barrio 2 lateral (2027-01-01).

Repo documentation is now written in English, but validate_plan's
lateral needles were Spanish-only: a complete English lateral plan
failed six checks (bytes counted, risks, stop rule, nothing queued,
chain untouched, secondary metric). English equivalents were added;
Spanish plans must validate exactly as before.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))

import wsplang_mcp_server as server  # noqa: E402

ENGLISH_PLAN = (
    "Gate declared before measuring, bytes counted against the full "
    "table, accuracy >= 90 % on held-out sealed queries. Arms: "
    "composed model and memorized table baseline. Controls: shuffled "
    "control that must not cross, constant control. Risks declared; "
    "stop rule if it does not cross, negative verdict honest. MCP "
    "used and improved. No commit and no push. Nothing queued. "
    "Chain untouched, round untouched. Checkpoint results.json and "
    "secondary metric bytes per person decreasing. Provenance given "
    "by the designer, endings discovered from episodes.")

SPANISH_PLAN = (
    "Puerta declarada antes de medir a igual presupuesto de bytes "
    "4096, exactitud 100 % en retenido. Brazos: compilado y store. "
    "Controles: control revuelto que no debe cruzar. Riesgos "
    "declarados; parada declarada si no cruza. Veredicto honesto. "
    "MCP usado y mejorado. Sin commit ni push. Nada encolado. Sin "
    "tocar la ronda en curso ni la cadena. Control constante, "
    "checkpoint y metrica secundaria correlacion.")


class EnglishLateralPlanTest(unittest.TestCase):
    def test_english_plan_validates(self):
        res = server.validate_plan(ENGLISH_PLAN, kind="lateral")
        self.assertTrue(res["valid"], res["missing"])
        self.assertEqual(res["missing"], [])

    def test_spanish_plan_still_validates(self):
        res = server.validate_plan(SPANISH_PLAN, kind="lateral")
        self.assertTrue(res["valid"], res["missing"])

    def test_english_plan_without_gate_still_fails(self):
        res = server.validate_plan(
            "Risks and checkpoint only.", kind="lateral")
        self.assertFalse(res["valid"])
        self.assertTrue(res["missing"])

    def test_provenance_warning_clears_in_english(self):
        res = server.validate_plan(ENGLISH_PLAN, kind="lateral")
        warned = {w["check"] for w in res["warnings"]}
        self.assertNotIn("estructura_dada_o_descubierta", warned)


if __name__ == "__main__":
    unittest.main()
