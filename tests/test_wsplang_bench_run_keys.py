"""`control_vector=` / `lora=` de `bench_run` (ronda 26).

La ronda 15 dejó estas dos claves sin comprobar por diseño, con la razón
"el ejecutor local no las abre en la clase LLM". La auditoría de esta ronda
demuestra que esa razón es falsa para `control_vector=` en la clase
llm-logits, y que en la clase de servidor ambas claves nombran ficheros
que el servidor tuvo que cargar al arrancar:

- llm-logits: `run_dist_shift` pasa `control_vector=` a llama-perplexity
  como `--control-vector-scaled <ruta>:<escala>`, y el binario abre el
  fichero. Con el vector ausente, `--run` falla en el binario externo.
  El único programa llm-logits que lo usa, `dist9b_arms`, ya fallaba
  `--check` por `base=`, así que ningún PASS vacío venía por aquí — pero
  el agujero era real: con `base=` presente, `--check` pasaba.
- Servidor: `lora=` nunca se abre en local — se convierte en pares
  por petición `[{"id": 0, "scale": s}]` y el servidor tiene que haber
  cargado el adaptador con `--lora ... --lora-init-without-apply` al
  arrancar; sin el fichero, el servidor no puede servir el adaptador 0.
  `control_vector=` tampoco se abre ni se envía: solo se registra en
  la identidad del run con su sha — con el fichero ausente, el sha es
  None y la identidad afirma un vector que el servidor no puede tener.
  Cuatro programas pasaban `--check` con estos ficheros ausentes en
  checkout limpio (`hf_cache/` no existe): `rank_jack05`,
  `rank_jack05_vec10`, `rank_vec05` y `rank_vec07`.

La corrección es añadir las dos claves a `file_keys` de
`check_feasibility` (rondas 20-21): el filtro de sufijos del bucle
genérico solo comprueba valores con sufijo de fichero, así que el
`lora=` de `compile_control_vector` — un flag (`0`/`1`), no una ruta —
sigue sin comprobarse. Las claves de modelo (`model=`, `base_gguf=`)
siguen fuera por diseño (ronda 15). Los tests usan copias aisladas
(engine + programa) para que el resultado no dependa de los ficheros
locales del checkout que corre la suite.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import wsplang_bench as wb  # noqa: E402

MATRIX = ROOT / "docs" / "wsplang_programs_check_matrix.md"

PPL_LINE = "0.03.732.365 I Final estimate: PPL = 14.8565 +/- 1.58353\n"


def _isolated_copy(tmp_path, program_name):
    """Throwaway copy (engine/ + one repo program) that becomes ROOT."""
    shutil.copytree(
        ROOT / "engine", tmp_path / "engine",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    program_dir = tmp_path / "programs"
    program_dir.mkdir()
    shutil.copyfile(
        ROOT / "programs" / program_name,
        program_dir / program_name,
    )
    return program_dir / program_name


def _check_in_copy(tmp_path, program):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    return subprocess.run(
        [sys.executable, "-m", "engine.wsplang", str(program), "--check"],
        cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=120,
    )


class TestBenchRunKeys(unittest.TestCase):
    def test_rank_jack05_lora_missing_fails(self):
        """Round 26: rank_jack05 FAILs naming its lora= instead of the
        empty PASS it gave with hf_cache/ absent."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-rank-jack05-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, "rank_jack05.wspl")
            proc = _check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 1 validation error(s) found:", proc.stdout)
        self.assertIn(
            "hf_cache/close_lora/demo_jack_r16.gguf", proc.stdout
        )

    def test_rank_vec05_control_vector_missing_fails(self):
        """Round 26: rank_vec05 FAILs naming its control_vector=
        instead of the empty PASS it gave with hf_cache/ absent."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-rank-vec05-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, "rank_vec05.wspl")
            proc = _check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 1 validation error(s) found:", proc.stdout)
        self.assertIn("hf_cache/cc/cc_v2.gguf", proc.stdout)

    def test_rank_jack05_vec10_both_missing_fail(self):
        """Round 26: rank_jack05_vec10 FAILs with exactly 2 errors,
        one per fichero ausente (lora= y control_vector=)."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-rank-vec10-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, "rank_jack05_vec10.wspl")
            proc = _check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 2 validation error(s) found:", proc.stdout)
        self.assertIn(
            "hf_cache/close_lora/demo_jack_r16.gguf", proc.stdout
        )
        self.assertIn("hf_cache/cc/cc_v2.gguf", proc.stdout)

    def test_dist9b_arms_now_flags_both_control_vectors(self):
        """Round 26: dist9b_arms (llm-logits, ya FAIL por base=) ahora
        nombra además sus dos control_vector= ausentes: 7 errores en
        vez de 5, con base= como primer error."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-dist9b-arms-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, "dist9b_arms.wspl")
            proc = _check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 7 validation error(s) found:", proc.stdout)
        self.assertIn("hf_cache/h4/A0-Q6_K.gguf", proc.stdout)
        self.assertIn("hf_cache/cc/cc_v2.gguf", proc.stdout)
        self.assertIn("hf_cache/cc/cc_v2.placebo2026.gguf", proc.stdout)
        self.assertLess(
            proc.stdout.index("hf_cache/h4/A0-Q6_K.gguf"),
            proc.stdout.index("hf_cache/cc/cc_v2.gguf"),
            "base= must still be reported before the control vectors",
        )

    def test_compile_control_vector_lora_flag_not_checked(self):
        """Round 26: el lora= de compile_control_vector es un flag
        ('0'/'1'), no una ruta — el filtro de sufijos lo deja fuera y
        cc_llama_compile sigue con sus 2 errores (vector= y placebo=),
        sin ningún error por lora."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-cc-llama-flag-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, "cc_llama_compile.wspl")
            # calib.jsonl is versioned in the repo; copy it too so the
            # isolated check matches the main tree (2 errors, not 3).
            calib = tmp_path / "lab" / "runs" / "cc_llama"
            calib.mkdir(parents=True)
            shutil.copyfile(
                ROOT / "lab" / "runs" / "cc_llama" / "calib.jsonl",
                calib / "calib.jsonl",
            )
            proc = _check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 2 validation error(s) found:", proc.stdout)
        self.assertNotIn("lora", proc.stdout)

    def test_control_vector_reaches_llama_perplexity_argv(self):
        """Round 26: en la clase llm-logits el ejecutor local entrega
        el control_vector= ausente a llama-perplexity como
        --control-vector-scaled <ruta>:<escala> — el binario externo es
        quien lo abre, y la identidad registra sha None. La razón de la
        ronda 15 ("el ejecutor local no lo abre") no vale aquí."""
        calls = []

        def fake_runner(argv):
            calls.append([str(a) for a in argv])
            return PPL_LINE

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name in ("edit.gguf", "base.gguf", "pp.exe"):
                (d / name).write_bytes(b"x")
            (d / "data.jsonl").write_text("{}\n")
            suite = {
                "name": "demo", "sha256": "a" * 64,
                "model_class": "llm-logits", "decoding": {},
                "root": str(d),
                "components": {
                    "perplexity": {
                        "file": "data.jsonl", "chunks": 1, "ctx": 128
                    }
                },
            }
            run = wb.bench_run(
                suite, model=str(d / "edit.gguf"),
                base=str(d / "base.gguf"), arm="v",
                out=str(d / "r.json"), binary=str(d / "pp.exe"),
                runner=fake_runner, logits_dir=d / "l",
                control_vector="hf_cache/cc/cc_v2.gguf", scale=1.0,
                log=lambda m: None,
            )
        vec = [
            c[c.index("--control-vector-scaled") + 1]
            for c in calls if "--control-vector-scaled" in c
        ]
        self.assertEqual(vec, ["hf_cache/cc/cc_v2.gguf:1.0"])
        self.assertIsNone(
            run["identity"]["extras"]["control_vector"]["sha256"]
        )

    def test_server_identity_records_missing_files_as_null_sha(self):
        """Round 26: en la clase de servidor, con los ficheros
        ausentes la identidad registra sha256 None para ambos — el run
        afirmaría un adaptador y un vector que el servidor no puede
        tener cargados."""
        with mock.patch.object(
            wb, "_get", side_effect=Exception("no server")
        ):
            ident = wb.server_identity(
                8095, control_vector="hf_cache/cc/cc_v2.gguf",
                lora="hf_cache/close_lora/demo_jack_r16.gguf",
                scale=0.5,
            )
        self.assertIsNone(
            ident["extras"]["control_vector"]["sha256"]
        )
        self.assertIsNone(ident["extras"]["lora"]["sha256"])
        self.assertEqual(
            ident["extras"]["control_vector"]["path"],
            "hf_cache/cc/cc_v2.gguf",
        )

    def test_matrix_is_58_36_with_25_artefact(self):
        """Round 26: the matrix records the flip — four bench_run
        programs join the artefact FAILs on their missing lora= /
        control_vector= files, 58 PASS / 36 FAIL, 25 artefact."""
        text = MATRIX.read_text(encoding="utf-8")
        self.assertIn("**58 PASS, 36 FAIL**", text)
        self.assertIn(
            "## Los 25 FAILs por artefacto inexistente: qué falta y de dónde saldría",
            text,
        )
        m = re.search(
            r"\| `programs/rank_vec05\.wspl` \| FAIL \| artefacto inexistente"
            r" para op 'bench_run': hf_cache/cc/cc_v2\.gguf",
            text,
        )
        self.assertIsNotNone(m, "rank_vec05 must FAIL on its control_vector=")


if __name__ == "__main__":
    unittest.main()
