"""Scientific verification tests for WSP-Lang 0.9.2:
- ManagedLlamaServer: real local HTTP subprocess readiness polling, premature-exit detection,
  and guaranteed teardown on normal exit and exception.
- Sequential 1-port evaluate_candidate(manage_servers=True): proves arms launch and stop one at a
  time on a single port, checks SHA identity per arm, and triggers rollback_last_verified on sealed failure.
- compose_patches: interference measurement, Modified Gram-Schmidt orthogonalization driving
  pairwise cosine -> 0, exact apply_patch/rollback_last_verified, and direct patch-to-GGUF export.
- Strict STEP_ARG_SCHEMAS validation for 0.9.2 ops.
"""
import json
import socket
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import gguf
import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import wsp  # noqa: E402
from engine import wsplang as w  # noqa: E402
from engine import wsplang_bench as wb  # noqa: E402
from engine import wsplang_candidates as wc  # noqa: E402
from engine import wsplang_eval as we  # noqa: E402
from engine import wsplang_probe as wpb  # noqa: E402
from engine import wsplang_servers as ws  # noqa: E402
from engine import wsplpatch as wp  # noqa: E402


TENSOR_HF = "model.layers.0.mlp.down_proj.weight"
TENSOR_GGUF = "blk.0.ffn_down.weight"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_tiny_gguf(path: Path, weight_2d: np.ndarray) -> Path:
    wr = gguf.GGUFWriter(str(path), "llama")
    wr.add_name("tiny-092")
    wr.add_tensor(TENSOR_GGUF, np.ascontiguousarray(weight_2d, dtype=np.float32))
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    return path


def _bench_item(bench: str, idx: int, ok: bool):
    return {"bench": bench, "id": idx, "i": idx, "ok": ok, "ok_independent": ok,
            "finish": "stop", "tokens": 64, "reasoning_chars": 80, "gold": "1",
            "pred": "1" if ok else "0", "repeat_16gram": False, "nonascii_run": False}


class TestManagedLlamaServerAndSequentialEval(unittest.TestCase):
    def test_real_subprocess_readiness_and_guaranteed_teardown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_model = root / "m.gguf"
            fake_model.write_bytes(b"GGUF-FAKE")
            port = _free_port()

            # Launch a tiny Python HTTP server as a real subprocess responding 200 to /health
            srv_code = (
                "import http.server\n"
                "class H(http.server.BaseHTTPRequestHandler):\n"
                "    def do_GET(self):\n"
                "        self.send_response(200)\n"
                "        self.send_header('Content-Length', '2')\n"
                "        self.send_header('Connection', 'close')\n"
                "        self.end_headers()\n"
                "        self.wfile.write(b'ok')\n"
                "    def log_message(self, *a): pass\n"
                f"http.server.HTTPServer(('127.0.0.1', {port}), H).serve_forever()\n"
            )
            launched = []

            def _launch(model_path, p):
                proc = subprocess.Popen([sys.executable, "-c", srv_code],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                launched.append(proc)
                return proc

            with self.assertRaises(RuntimeError):
                with ws.ManagedLlamaServer(fake_model, port, ready_timeout=10.0, launcher=_launch):
                    self.assertTrue(ws._health_ok("127.0.0.1", port))
                    raise RuntimeError("simulated eval failure")
            # Process must be terminated even after exception inside context
            self.assertIsNotNone(launched[0].poll())

            # Premature subprocess exit fails fast with ServerError
            def _crash(model_path, p):
                return subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(2)"],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

            with self.assertRaises(ws.ServerError):
                with ws.ManagedLlamaServer(fake_model, _free_port(), ready_timeout=5.0, launcher=_crash):
                    pass

    def test_evaluate_candidate_manage_servers_runs_sequentially_on_one_port(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(11)
            W = (rng.standard_normal((8, 16)) * 0.5).astype(np.float32)
            W[:, 2] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            sf_dir = root / "hf_base"
            sf_dir.mkdir()
            save_file({TENSOR_HF: torch.from_numpy(W)}, str(sf_dir / "model.safetensors"), metadata={"format": "pt"})
            (sf_dir / "config.json").write_text('{"model_type": "test"}', encoding="utf-8")

            vec = root / "dir.npy"
            np.save(vec, np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
            probe_dir = root / "probe"
            wpb.probe_columns(sf_dir, TENSOR_HF, vec, probe_dir, top_k=1, alpha=0.1,
                              mode="subtract_direction", write=True, root=root)
            base_gguf = _write_tiny_gguf(root / "base.gguf", W)

            from engine import wsplang_materialize as wm
            with mock.patch.object(wsp, "PATH_JRNL", root / "journal.jsonl"):
                mat = wm.materialize_candidates(probe_dir / "candidates.json", base_gguf, root / "mat",
                                                write=True, root=root)
            cid = mat["candidate_ids"][0]
            arms_path = Path(mat["arms_manifest"])

            dev_s = wb.make_suite("dev-tiny", gsm_idx=list(range(20)), math_idx=[], max_tokens=64, preservation=True)
            s1 = wb.make_suite("sealed-1", gsm_idx=list(range(20)), math_idx=[], max_tokens=64,
                               preservation=True, sealed_file="s1.json", sealed_sha256="a" * 64)
            s2 = wb.make_suite("sealed-2", gsm_idx=list(range(20)), math_idx=[], max_tokens=64,
                               preservation=True, sealed_file="s2.json", sealed_sha256="b" * 64)
            smap = {"dev-tiny": dev_s, "sealed-1": s1, "sealed-2": s2}

            events = []
            active_model = {"path": None, "sha": None}

            @contextmanager
            def fake_launcher(model_path: Path, port: int):
                self.assertIsNone(active_model["path"], "only one server may be active at a time")
                active_model["path"] = model_path
                active_model["sha"] = wb.sha_file(model_path)
                events.append(("start", model_path.name, port))
                try:
                    yield
                finally:
                    events.append(("stop", model_path.name, port))
                    active_model["path"] = None
                    active_model["sha"] = None

            def fake_identity(port, control_vector=None, lora=None, scale=None, binary=None):
                return {"model_path": str(active_model["path"]), "model_sha": active_model["sha"],
                        "extras": {}, "binary": {"path": "managed-fake", "sha256": None}}

            def make_fake_run(edit_hits):
                def _run(suite_arg, port, arm_name, work, extra_body, lora_req, log):
                    n = len(suite_arg["items"]["gsm8k"])
                    hits = edit_hits if "-edit" in arm_name else 8
                    items = [_bench_item("gsm8k", i, i < hits) for i in range(n)]
                    pres = [_bench_item("humaneval", i, True) for i in range(10)]
                    return {"benchmarks": {"gsm8k": {"acc": hits / n}}, "items": items,
                            "served": {"model_path": str(active_model["path"]), "sha256": active_model["sha"]},
                            "preservation": {"humaneval": {"acc": 1.0}},
                            "preservation_items": pres, "think_share": 0.1}
                return _run

            reg_out = root / "prereg.json"
            with mock.patch.object(wb, "resolve_suite", side_effect=lambda ref: dict(smap[ref])), \
                    mock.patch.object(wb, "LEDGER", root / "data" / "sealed_uses.json"), \
                    mock.patch.object(wb, "ROOT", root), \
                    mock.patch.object(wb, "server_identity", side_effect=fake_identity):
                we.freeze_preregistration(probe_dir / "candidates.json", arms_path, base_gguf,
                                          "managed single-gpu test", "dev-tiny", "sealed-1", "sealed-2",
                                          reg_out, write=True, root=root)
                with mock.patch.object(wb, "_run_llm", side_effect=make_fake_run(19)):
                    we.evaluate_candidate(reg_out, cid, "dev", None, None, None, root / "dev_run",
                                          execute=True, root=root, manage_servers=True,
                                          server_port=8199, server_launcher=fake_launcher)
                # 4 sequential arms on port 8199: base, edit, placebo, base2
                self.assertEqual([e[0] for e in events], ["start", "stop"] * 4)
                self.assertTrue(all(e[2] == 8199 for e in events))
                self.assertIsNone(active_model["path"])

                rank_rep = wc.rank_candidates(probe_dir / "candidates.json", root)
                rank_path = root / "rank.json"
                rank_path.write_text(json.dumps(rank_rep), encoding="utf-8")
                cands = json.loads((probe_dir / "candidates.json").read_text(encoding="utf-8"))["candidates"]
                pm = wp.PatchManager(root / "session")
                pm.apply(probe_dir / cands[0]["patch"], sf_dir, root / "hf_edited", verify_exact=True)

                # Sealed-1 failure must tear down all 3 servers cleanly AND perform exact rollback
                events.clear()
                with mock.patch.object(wb, "_run_llm", side_effect=make_fake_run(9)):
                    gate = we.evaluate_candidate(reg_out, cid, "sealed-1", None, None, None, root / "s1_run",
                                                 rank_report=rank_path, session=root / "session",
                                                 execute=True, root=root, manage_servers=True,
                                                 server_port=8199, server_launcher=fake_launcher)
                self.assertFalse(gate["passed"])
                self.assertTrue(gate["rollback"]["exact"])
                self.assertEqual(len(pm.list_patches()), 0)
                self.assertEqual([e[0] for e in events], ["start", "stop"] * 3)
                self.assertIsNone(active_model["path"])


class TestComposePatchesAndExportGGUF(unittest.TestCase):
    def test_orthogonal_composition_cancels_interference_and_exports_to_gguf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            W = np.zeros((8, 16), dtype=np.float32)
            sf_dir = root / "hf_base"
            sf_dir.mkdir()
            save_file({TENSOR_HF: torch.from_numpy(W)}, str(sf_dir / "model.safetensors"), metadata={"format": "pt"})
            (sf_dir / "config.json").write_text('{"model_type": "test"}', encoding="utf-8")
            base_gguf = _write_tiny_gguf(root / "base.gguf", W)

            # Two patches sharing column 3 with high cosine alignment (> 0.85)
            v1 = np.array([[1.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]], dtype=np.float32)
            v2 = np.array([[0.9], [0.4], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]], dtype=np.float32)
            npz1, npz2 = root / "p1.npz", root / "p2.npz"
            np.savez(npz1, cols_0=np.asarray([3], dtype=np.int64), vec_0=v1)
            np.savez(npz2, cols_0=np.asarray([3], dtype=np.int64), vec_0=v2)
            p1 = wp.make_patch(sf_dir, TENSOR_HF, [3], npz1, alpha=1.0, mode="add")
            p2 = wp.make_patch(sf_dir, TENSOR_HF, [3], npz2, alpha=1.0, mode="add")
            p1_path, p2_path = root / "p1.weightpatch.json", root / "p2.weightpatch.json"
            p1_path.write_text(json.dumps(p1), encoding="utf-8")
            p2_path.write_text(json.dumps(p2), encoding="utf-8")

            comp_dir = root / "composed"
            gguf_out_dir = root / "exported_gguf"
            sess_dir = root / "session"
            edited_sf = root / "edited_sf"

            code = (
                "experiment compose_and_export:\n"
                "budgets:\n"
                "    allow_write = true\n"
                "steps:\n"
                f"    step compose_patches patches={p1_path.as_posix()},{p2_path.as_posix()} mode=orthogonal out={comp_dir.as_posix()}\n"
                f"    step apply_patch patch={(comp_dir / 'composed.weightpatch.json').as_posix()} "
                f"target={sf_dir.as_posix()} out={edited_sf.as_posix()} session={sess_dir.as_posix()} exact=true\n"
                f"    step rollback_last session={sess_dir.as_posix()} verify_exact=true\n"
                f"    step materialize_candidates patch={(comp_dir / 'composed.weightpatch.json').as_posix()} "
                f"base_gguf={base_gguf.as_posix()} out={gguf_out_dir.as_posix()}\n"
            )
            prog = w.parse_args_lines(code)
            steps, errs = w.validate(prog)
            self.assertEqual(errs, [])
            ferrs, _ = w.check_feasibility(prog, steps)
            self.assertEqual(ferrs, [])

            with mock.patch.object(wsp, "PATH_JRNL", root / "journal.jsonl"):
                # dry-run writes nothing
                dry = w.execute_plan_v4(w.plan_run(prog, steps), prog, dry_run=True)
                self.assertFalse(comp_dir.exists())
                self.assertEqual(dry[0]["status"], "simulated")

                # real run executes all 4 steps cleanly
                res = w.execute_plan_v4(w.plan_run(prog, steps), prog, dry_run=False)
                self.assertEqual([r["status"] for r in res], ["ok", "ok", "ok", "ok"], res)

            # Orthogonalization drove cosine interference from >0.85 down to ~0.0
            comp_rep = res[0]["result"]
            self.assertGreater(comp_rep["max_abs_pairwise_cosine_before"], 0.85)
            self.assertLess(comp_rep["max_abs_pairwise_cosine_after"], 1e-5)
            self.assertEqual(comp_rep["shared_columns"], [3])
            self.assertTrue(res[2]["result"]["exact"])

            # Verify exact tensor values in exported GGUF match composed.npz ([1.0, 0.4, 0, ...])
            try:
                rd = wsp.reader_of(gguf_out_dir / "edit.gguf")
                W_g = np.array(wsp.tensor_map(rd)[TENSOR_GGUF].data, dtype=np.float32, copy=True).reshape(W.shape)
            finally:
                wsp.close_readers()
            expected_col3 = np.array([1.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            np.testing.assert_allclose(W_g[:, 3], expected_col3, atol=1e-5)
            # Provenance manifest includes full source_sha256 & output_sha256
            prov = json.loads((gguf_out_dir / "edit.gguf.manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(prov["source_sha256"], wb.sha_file(base_gguf))
            self.assertEqual(prov["output_sha256"], wb.sha_file(gguf_out_dir / "edit.gguf"))

            # Guard: mismatched base_tensor_hash rejected
            p2_bad = dict(p2, base_tensor_hash="0" * 64)
            p2_bad_path = root / "p2_bad.weightpatch.json"
            p2_bad_path.write_text(json.dumps(p2_bad), encoding="utf-8")
            with self.assertRaises(wp.PatchError):
                wp.compose_patches([p1_path, p2_bad_path], root / "bad_out", write=False)


class TestStrictSchemas092(unittest.TestCase):
    def test_managed_eval_and_materialize_xor_schemas(self):
        # manage_servers=true allowed without explicit base/edit/placebo ports
        p_ok = w.parse_args_lines(
            "experiment m:\nsteps:\n"
            "    step evaluate_candidate registration=r.json candidate=c1 stage=dev manage_servers=true server_port=8095 out=o\n"
        )
        _, errs_ok = w.validate(p_ok)
        self.assertEqual(errs_ok, [])

        # manage_servers=false without ports rejected
        p_bad = w.parse_args_lines(
            "experiment m:\nsteps:\n"
            "    step evaluate_candidate registration=r.json candidate=c1 stage=dev out=o\n"
        )
        _, errs_bad = w.validate(p_bad)
        self.assertTrue(any("missing required ports" in e for e in errs_bad), errs_bad)

        # materialize_candidates with BOTH candidates= and patch= rejected
        p_xor = w.parse_args_lines(
            "experiment x:\nsteps:\n"
            "    step materialize_candidates candidates=c.json patch=p.json base_gguf=b.gguf out=o\n"
        )
        _, errs_xor = w.validate(p_xor)
        self.assertTrue(any("exactly one" in e for e in errs_xor), errs_xor)


if __name__ == "__main__":
    unittest.main()
