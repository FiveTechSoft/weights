"""Scientific verification tests for WSP-Lang 0.9.0 modules and contracts:
- wsplang_probe: cosine ranking, MAX_CANDIDATES=30 cap, protected tensor & dry-run guards, equal placebo support/norm.
- wsplang_candidates: dev-only ranking, preservation/band/placebo rejection, sealed contamination rejection.
- wsplpatch: exact tree-SHA256 verification and fail-closed verified rollback (including sidecar tampering & symlinks).
- wsplang_eval: preregistration freezing/tamper detection, dev noise band, sealed-1 single-use reservation,
  use_id/sealed_reservation ledger enforcement, automatic rollback_last_verified on failed sealed gate, sealed-2 gating.
- imprint_corpus audit=leave_one_out: exact reproduction of independent from-base leave-one-fact-out measurements.
- on_error failure policy (stop default vs continue) and complete plan_run mapping coverage for all OPS_ALLOWED.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import wsplang as w  # noqa: E402
from engine import wsplang_bench as wb  # noqa: E402
from engine import wsplang_candidates as wc  # noqa: E402
from engine import wsplang_eval as we  # noqa: E402
from engine import wsplang_probe as wpb  # noqa: E402
from engine import wsplpatch as wp  # noqa: E402
from engine.nanowsp3_runtime import NanoWSP3  # noqa: E402


TENSOR = "model.layers.0.mlp.down_proj.weight"
OTHER = "model.layers.0.mlp.up_proj.weight"


def _make_st_model(root: Path, *, seed: int = 0, cols: int = 16, name: str = "base") -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(8, cols, generator=g, dtype=torch.float32) * 0.5
    # Column 3 aligns cleanly with e_0; column 7 inversely aligns with stronger magnitude.
    W[:, 3] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    W[:, 7] = torch.tensor([-2.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    save_file({TENSOR: W.to(torch.bfloat16), OTHER: torch.randn(cols, 8, generator=g).to(torch.bfloat16)},
              str(d / "model.safetensors"), metadata={"format": "pt"})
    (d / "config.json").write_text('{"model_type": "test"}', encoding="utf-8")
    return d


def _bench_item(bench: str, idx: int, ok: bool, ok2: bool | None = None):
    return {"bench": bench, "id": idx, "i": idx, "ok": ok, "ok_independent": ok if ok2 is None else ok2,
            "finish": "stop", "tokens": 64, "reasoning_chars": 100, "gold": "1",
            "pred": "1" if ok else "0", "repeat_16gram": False, "nonascii_run": False}


def _make_comparison(base_sha: str, arm_sha: str, placebo_sha: str, *, suite: str = "dev-2048",
                     suite_sha: str | None = None, verdict: str = "improves",
                     g1_arm: float = 0.85, g2_arm: float = 0.85, p_val: float = 0.001,
                     noise: float = 0.02, preserves: bool = True,
                     with_placebo: bool = True, placebo_p: float = 0.9,
                     placebo_gains: bool = False) -> dict:
    s_sha = suite_sha or ("c" * 64)
    return {
        "wsplang_bench_version": "0.8",
        "suite": suite,
        "suite_sha": s_sha,
        "base_suite_sha": s_sha,
        "arm_suite_sha": s_sha,
        "placebo_suite_sha": s_sha if with_placebo else None,
        "relation": "edit vs its base",
        "base": "base",
        "arm": "edit",
        "base_model_sha": base_sha[:12],
        "arm_model_sha": arm_sha[:12],
        "base_model_sha_full": base_sha,
        "arm_model_sha_full": arm_sha,
        "placebo_model_sha_full": placebo_sha if with_placebo else None,
        "placebo": "placebo" if with_placebo else None,
        "band": {"gsm8k": {"abs_delta": noise}} if noise is not None else None,
        "benchmarks": {
            "gsm8k": {
                "g1": {"base": 0.40, "arm": g1_arm, "p": p_val},
                "g2": {"base": 0.40, "arm": g2_arm, "p": p_val},
            }
        },
        "placebo_benchmarks": ({
            "gsm8k": {
                "g1": {"base": 0.40, "arm": 0.70 if placebo_gains else 0.40, "p": placebo_p},
                "g2": {"base": 0.40, "arm": 0.40, "p": 0.9},
            }
        } if with_placebo else None),
        "preservation": {"preserves": preserves},
        "significant_up": ["gsm8k"] if verdict == "improves" else [],
        "verdict": verdict,
        "reasons": [],
    }


class TestProbeColumns(unittest.TestCase):
    def test_ranking_bounds_protected_fallback_and_placebo_invariants(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            model = _make_st_model(d, cols=16)
            vec = d / "dir.npy"
            np.save(vec, np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))

            # dry/report-only never writes
            dry = wpb.probe_columns(model, TENSOR, vec, d / "probe_out", top_k=3, alpha=0.1,
                                    mode="subtract_direction", write=False, root=d)
            self.assertFalse(dry["artifacts_written"])
            self.assertFalse((d / "probe_out").exists())
            self.assertEqual(dry["candidates"][0]["column"], 3)
            self.assertAlmostEqual(dry["candidates"][0]["signed_cosine"], 1.0, places=5)
            self.assertEqual(dry["candidates"][1]["column"], 7)
            self.assertLess(dry["candidates"][1]["signed_cosine"], -0.9)

            # write mode emits exact equal-support / equal-norm patches and manifest
            res = wpb.probe_columns(model, TENSOR, vec, d / "probe_out", top_k=3, alpha=0.1,
                                    mode="subtract_direction", write=True, root=d)
            self.assertTrue(res["artifacts_written"])
            cand_doc = json.loads((d / "probe_out" / "candidates.json").read_text(encoding="utf-8"))
            self.assertEqual(cand_doc["protocol"], "wsplang-candidates-v1")
            self.assertEqual(len(cand_doc["candidates"]), 3)

            m0 = json.loads((d / "probe_out" / cand_doc["candidates"][0]["edit_manifest"]).read_text(encoding="utf-8"))
            self.assertTrue(m0["params_touched_identical"])
            rep0 = m0["report"]
            self.assertEqual(rep0["params_touched"], rep0["placebo_params_touched"])
            self.assertAlmostEqual(rep0["delta_norm"], rep0["placebo_delta_norm"], places=5)
            self.assertIsNotNone(m0["program"]["program"])
            self.assertTrue(Path(m0["program"]["program"]).is_file())

            # non-overwrite guard
            with self.assertRaises(FileExistsError):
                wpb.probe_columns(model, TENSOR, vec, d / "probe_out", top_k=2, write=True, root=d)

            # MAX_CANDIDATES cap and protected tensor guard
            with self.assertRaises(ValueError):
                wpb.probe_columns(model, TENSOR, vec, d / "too_many", top_k=31, write=False, root=d)
            with self.assertRaises(ValueError):
                wpb.probe_columns(model, "lm_head.weight", vec, d / "prot", top_k=2, write=False, root=d)

    def test_non_hf_tensor_falls_back_without_crashing_on_gguf_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            m = d / "custom"
            m.mkdir()
            save_file({"custom.layer.weight": torch.eye(8, dtype=torch.float32)}, str(m / "model.safetensors"))
            vec = d / "v.npy"
            np.save(vec, np.array([1.0] + [0.0] * 7, dtype=np.float32))
            res = wpb.probe_columns(m, "custom.layer.weight", vec, d / "out", top_k=2, mode="add", write=True, root=d)
            self.assertTrue(res["artifacts_written"])
            m0 = json.loads((d / "out" / "candidate_01_0" / "edit_column.manifest.json").read_text(encoding="utf-8"))
            self.assertIsNone(m0["gguf_tensor"])
            self.assertIsNone(m0["program"]["program"])
            self.assertTrue(Path(m0["program"]["npz"]).is_file())


class TestRankCandidates(unittest.TestCase):
    def _build_batch(self, root: Path, overrides: dict[str, dict] | None = None):
        model = _make_st_model(root, cols=16)
        vec = root / "d.npy"
        np.save(vec, np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
        probe_dir = root / "probe"
        wpb.probe_columns(model, TENSOR, vec, probe_dir, top_k=3, alpha=0.1, mode="subtract_direction",
                          write=True, root=root)
        manifest = json.loads((probe_dir / "candidates.json").read_text(encoding="utf-8"))
        base_sha = "1" * 64
        arm_sha = "2" * 64
        pl_sha = "3" * 64
        for idx, row in enumerate(manifest["candidates"]):
            kwargs = dict(g1_arm=0.60 + 0.1 * idx, g2_arm=0.60 + 0.1 * idx)
            if overrides and row["id"] in overrides:
                kwargs.update(overrides[row["id"]])
            cmp_path = probe_dir / row["comparison"]
            cmp_path.write_text(json.dumps(_make_comparison(base_sha, arm_sha, pl_sha, **kwargs)), encoding="utf-8")
        return probe_dir / "candidates.json"

    def test_selects_highest_eligible_margin_and_rejects_disqualifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Candidate 1 gains less, candidate 2 wins if eligible, candidate 3 fails due to placebo gain.
            ids = ["column-3", "column-7", "column-0"]
            manifest_path = self._build_batch(root, overrides={
                "column-3": {"g1_arm": 0.65, "g2_arm": 0.62},
                "column-7": {"g1_arm": 0.85, "g2_arm": 0.80},
                "column-0": {"g1_arm": 0.95, "g2_arm": 0.95, "placebo_gains": True, "placebo_p": 0.01},
            })
            ranked = wc.rank_candidates(manifest_path, root)
            self.assertEqual(ranked["selected"]["id"], "column-7")
            self.assertAlmostEqual(ranked["selected"]["score"], 0.40, places=6)
            by_id = {row["id"]: row for row in ranked["ranked"]}
            self.assertFalse(by_id["column-0"]["eligible"])
            self.assertIn("placebo gains", " ".join(by_id["column-0"]["reasons"]))

            # Missing preservation / noise band / sealed contamination
            m2 = self._build_batch(root / "sub", overrides={
                "column-3": {"preserves": False},
                "column-7": {"noise": None},
                "column-0": {"with_placebo": False},
            })
            ranked2 = wc.rank_candidates(m2, root / "sub")
            self.assertIsNone(ranked2["selected"])

            sealed_m = self._build_batch(root / "sealed_case", overrides={"column-3": {"suite": "sealed-1"}})
            with self.assertRaises(ValueError):
                wc.rank_candidates(sealed_m, root / "sealed_case")
            # sanity check unused ids list matches test expectations
            self.assertEqual(len(ids), 3)


class TestExactPatchAndRollback(unittest.TestCase):
    def test_verify_exact_detects_sidecar_tampering_and_refuses_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            base = _make_st_model(d, cols=16)
            npz = d / "edit.npz"
            np.savez(npz, cols_0=np.asarray([3], dtype=np.int64),
                     vec_0=np.full((8, 1), 0.25, dtype=np.float32))
            p = wp.make_patch(base, TENSOR, [3], npz, alpha=0.25, mode="add")
            patch_file = d / "p.weightpatch.json"
            patch_file.write_text(json.dumps(p), encoding="utf-8")

            pm = wp.PatchManager(d / "session")
            s1 = pm.apply(patch_file, base, d / "s1", verify_exact=True)
            entry = pm.list_patches()[-1]
            self.assertEqual(entry["exact_rollback"]["scheme"], "tree-sha256-v1")

            # Tampering a sidecar file in s1 must block rollback_last_verified fail-closed.
            orig_cfg = (s1 / "config.json").read_text(encoding="utf-8")
            (s1 / "config.json").write_text('{"model_type": "tampered"}', encoding="utf-8")
            with self.assertRaises(wp.PatchError):
                pm.rollback_last_verified()
            self.assertEqual(len(pm.list_patches()), 1)

            # Restore config -> exact rollback succeeds and reports tree hashes.
            (s1 / "config.json").write_text(orig_cfg, encoding="utf-8")
            proof = pm.rollback_last_verified()
            self.assertTrue(proof["exact"])
            self.assertEqual(proof["stack_depth"], 0)
            self.assertEqual(Path(proof["current"]).resolve(), base.resolve())

            # Non-exact apply refuses verified rollback; symlinks in tree are rejected.
            pm.apply(patch_file, base, d / "s_noexact", verify_exact=False)
            with self.assertRaises(wp.PatchError):
                pm.rollback_last_verified()
            with mock.patch("pathlib.Path.is_symlink", return_value=True):
                with self.assertRaises(wp.PatchError):
                    wp.tree_sha256(base)


class TestEvalGatesAndSealedRollback(unittest.TestCase):
    def test_preregistration_dev_sealed1_rollback_and_sealed2_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sf_base = _make_st_model(root, cols=16, name="hf_base")
            vec = root / "dir.npy"
            np.save(vec, np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
            probe_dir = root / "probe"
            wpb.probe_columns(sf_base, TENSOR, vec, probe_dir, top_k=2, alpha=0.1, mode="subtract_direction",
                              write=True, root=root)
            cand_manifest = probe_dir / "candidates.json"
            cands = json.loads(cand_manifest.read_text(encoding="utf-8"))["candidates"]
            winner_id, loser_id = cands[0]["id"], cands[1]["id"]

            # Create synthetic base/edit/placebo GGUF-like model files and matching provenance reports.
            base_gguf = root / "base.gguf"
            base_gguf.write_bytes(b"GGUF-BASE-WEIGHTS")
            base_sha = wb.sha_file(base_gguf)

            arms_payload = {"candidates": {}}
            port_to_sha = {8100: base_sha, 8103: base_sha}
            for idx, row in enumerate(cands):
                cid = row["id"]
                m = json.loads((probe_dir / row["edit_manifest"]).read_text(encoding="utf-8"))
                arm_entry = {}
                for kind, prog_key, vec_key, port in (
                    ("edit", "program", "npz", 8110 + idx * 2),
                    ("placebo", "program_placebo", "npz_placebo", 8111 + idx * 2),
                ):
                    mfile = root / f"{cid}_{kind}.gguf"
                    mfile.write_bytes(f"GGUF-{cid}-{kind}".encode("utf-8"))
                    msha = wb.sha_file(mfile)
                    port_to_sha[port] = msha
                    prov_path = root / f"{cid}_{kind}.prov.json"
                    prov_path.write_text(json.dumps({
                        "source_fp": {"sha": base_sha},
                        "output_sha256": msha,
                        "program": m["program"][prog_key],
                        "ops": [{"type": "add-cols-vectors", "tensor": "blk.0.ffn_down.weight",
                                 "vec_file": m["program"][vec_key]}],
                    }), encoding="utf-8")
                    arm_entry[f"{kind}_model"] = str(mfile)
                    arm_entry[f"{kind}_provenance"] = str(prov_path)
                arms_payload["candidates"][cid] = arm_entry
            arm_manifest = root / "arms.json"
            arm_manifest.write_text(json.dumps(arms_payload), encoding="utf-8")

            dev_suite = wb.make_suite("dev-tiny", gsm_idx=list(range(20)), math_idx=[], max_tokens=64, preservation=True)
            sealed1_suite = wb.make_suite("sealed-1", gsm_idx=list(range(20)), math_idx=[], max_tokens=64,
                                          preservation=True, sealed_file="s1.json", sealed_sha256="a" * 64)
            sealed2_suite = wb.make_suite("sealed-2", gsm_idx=list(range(20)), math_idx=[], max_tokens=64,
                                          preservation=True, sealed_file="s2.json", sealed_sha256="b" * 64)
            suite_map = {"dev-tiny": dev_suite, "sealed-1": sealed1_suite, "sealed-2": sealed2_suite}

            reg_out = root / "prereg.json"
            with mock.patch.object(wb, "resolve_suite", side_effect=lambda ref: dict(suite_map[ref])), \
                    mock.patch.object(wb, "LEDGER", root / "data" / "sealed_uses.json"), \
                    mock.patch.object(wb, "ROOT", root):
                frozen = we.freeze_preregistration(
                    cand_manifest, arm_manifest, base_gguf, "stop repetition cleanly",
                    "dev-tiny", "sealed-1", "sealed-2", reg_out, write=True, root=root)
                reg_id = frozen["registration_id"]

                # Tampering arm_manifest breaks _verify_registration, restoring passes.
                orig_arms = arm_manifest.read_text(encoding="utf-8")
                arm_manifest.write_text(orig_arms + " ", encoding="utf-8")
                with self.assertRaises(ValueError):
                    we._verify_registration(reg_out, root)
                arm_manifest.write_text(orig_arms, encoding="utf-8")

                # Mock server_identity and _run_llm while running real wb.bench_run & wb.bench_compare!
                def fake_identity(port, control_vector=None, lora=None, scale=None, binary=None):
                    return {"model_path": f"port-{port}.gguf", "model_sha": port_to_sha[int(port)],
                            "extras": {}, "binary": {"path": "fake-server", "sha256": None}}

                def make_fake_run_llm(edit_ok_count=19, placebo_ok_count=8):
                    def _fake(suite_arg, port, arm_name, work, extra_body, lora_req, log):
                        n = len(suite_arg["items"]["gsm8k"])
                        if "-edit" in arm_name:
                            hits = edit_ok_count
                        elif "-placebo" in arm_name:
                            hits = placebo_ok_count
                        else:
                            hits = 8
                        items = [_bench_item("gsm8k", i, i < hits) for i in range(n)]
                        pres = [_bench_item("humaneval", i, True) for i in range(10)]
                        return {"benchmarks": {"gsm8k": {"acc": hits / n}}, "items": items,
                                "served": {"model_path": f"port-{port}.gguf", "sha256": port_to_sha[int(port)]},
                                "preservation": {"humaneval": {"acc": 1.0}},
                                "preservation_items": pres, "think_share": 0.1}
                    return _fake

                with mock.patch.object(wb, "server_identity", side_effect=fake_identity), \
                        mock.patch.object(wb, "_run_llm", side_effect=make_fake_run_llm(19, 8)):
                    # Evaluate both candidates on dev
                    we.evaluate_candidate(reg_out, winner_id, "dev", 8100, 8110, 8111,
                                          root / "dev_winner", base2_port=8103, execute=True, root=root)
                    we.evaluate_candidate(reg_out, loser_id, "dev", 8100, 8112, 8113,
                                          root / "dev_loser", base2_port=8103, execute=True, root=root)

                rank_rep = wc.rank_candidates(cand_manifest, root)
                rank_path = root / "rank.json"
                rank_path.write_text(json.dumps(rank_rep), encoding="utf-8")
                self.assertEqual(rank_rep["selected"]["id"], winner_id)

                # Apply winner patch into exact-tracked session before sealed-1
                pm = wp.PatchManager(root / "session")
                pm.apply(probe_dir / cands[0]["patch"], sf_base, root / "hf_edited", verify_exact=True)

                # Simulate sealed-1 failure (edit does NOT outperform placebo -> verdict not 'improves'):
                # Must trigger automatic rollback_last_verified AND record spent_failed_gate + use_id in ledger.
                with mock.patch.object(wb, "server_identity", side_effect=fake_identity), \
                        mock.patch.object(wb, "_run_llm", side_effect=make_fake_run_llm(9, 8)):
                    # Refuse wrong candidate
                    with self.assertRaises(ValueError):
                        we.evaluate_candidate(reg_out, loser_id, "sealed-1", 8100, 8112, 8113,
                                              root / "sealed_bad_cand", rank_report=rank_path,
                                              session=root / "session", execute=True, root=root)
                    gate1 = we.evaluate_candidate(reg_out, winner_id, "sealed-1", 8100, 8110, 8111,
                                                  root / "sealed_fail", rank_report=rank_path,
                                                  session=root / "session", execute=True, root=root)
                self.assertFalse(gate1["passed"])
                self.assertIsNotNone(gate1["rollback"])
                self.assertTrue(gate1["rollback"]["exact"])
                self.assertEqual(len(pm.list_patches()), 0)

                s1_ledger = json.loads((root / "lab" / "runs" / "sealed" / "usage" / f"{'a' * 64}.json").read_text(encoding="utf-8"))
                self.assertEqual(s1_ledger["status"], "spent_failed_gate")
                self.assertEqual(s1_ledger["registration_id"], reg_id)
                main_ledger = json.loads((root / "data" / "sealed_uses.json").read_text(encoding="utf-8"))
                self.assertTrue(all(u["use_id"] == reg_id for u in main_ledger["uses"]))

                # Reuse of spent sealed-1 is refused even for same registration_id
                pm.apply(probe_dir / cands[0]["patch"], sf_base, root / "hf_edited_2", verify_exact=True)
                with mock.patch.object(wb, "server_identity", side_effect=fake_identity), \
                        mock.patch.object(wb, "_run_llm", side_effect=make_fake_run_llm(19, 8)):
                    with self.assertRaises(wb.SealedSpent):
                        wb.bench_run(sealed1_suite, port=8100, arm="reuse", out=root / "reuse.json",
                                     use_id=reg_id, sealed_reservation=reg_id, log=lambda m: None)

                # Test passing sealed-1 -> sealed-2 gate chain using a fresh sealed-1 usage dir
                (root / "lab" / "runs" / "sealed" / "usage" / f"{'a' * 64}.json").unlink()
                (root / "data" / "sealed_uses.json").unlink()
                with mock.patch.object(wb, "server_identity", side_effect=fake_identity), \
                        mock.patch.object(wb, "_run_llm", side_effect=make_fake_run_llm(19, 8)):
                    pass_gate1 = we.evaluate_candidate(reg_out, winner_id, "sealed-1", 8100, 8110, 8111,
                                                       root / "sealed_1_pass", rank_report=rank_path,
                                                       session=root / "session", execute=True, root=root)
                    self.assertTrue(pass_gate1["passed"])
                    pass_gate2 = we.evaluate_candidate(reg_out, winner_id, "sealed-2", 8100, 8110, 8111,
                                                       root / "sealed_2_pass", rank_report=rank_path,
                                                       previous_gate=root / "sealed_1_pass" / "gate.json",
                                                       session=root / "session", execute=True, root=root)
                    self.assertTrue(pass_gate2["passed"])
                self.assertEqual(len(pm.list_patches()), 1)


class TestImprintLeaveOneOutAndPolicy(unittest.TestCase):
    def test_leave_one_out_matches_direct_reimprint_from_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            torch.manual_seed(0)
            ckpt = d / "base.safetensors"
            NanoWSP3().save_checkpoint(ckpt)
            facts = [["factA1", "X"], ["factB2", "Y"], ["factC3", "Z"]]
            probe = [["probeP", "W"]]
            (d / "facts.json").write_text(json.dumps(facts), encoding="utf-8")
            (d / "probe.json").write_text(json.dumps(probe), encoding="utf-8")
            out = d / "imprinted.safetensors"
            code = (
                "experiment loo_test:\n"
                "    model: nanowsp3\n"
                "    budgets:\n"
                "        allow_write = false\n"
                "    steps:\n"
                f"        step imprint_corpus model={ckpt.as_posix()} facts={(d / 'facts.json').as_posix()} "
                f"probe={(d / 'probe.json').as_posix()} layer=1 eta=3.5 reg_lambda=0.0001 "
                f"audit=leave_one_out out={out.as_posix()}\n"
            )
            prog = w.parse_args_lines(code)
            steps, errs = w.validate(prog)
            self.assertEqual(errs, [])
            res = w.execute_plan_v4(w.plan_run(prog, steps), prog, dry_run=False)[0]
            self.assertEqual(res["status"], "ok", res)
            self.assertFalse(out.exists())  # allow_write = false kept disk clean
            audit = res["result"]["deletion_audit"]
            self.assertEqual(audit["method"], "leave_one_out_reimprint_from_base")
            self.assertEqual(audit["facts_audited"], 3)

            # Independent direct Python check for each omitted fact
            for idx in range(len(facts)):
                m = NanoWSP3()
                m.load_checkpoint(ckpt)
                m.imprint_thematic_corpus([{"name": "corpus", "facts": facts[:idx] + facts[idx + 1:]}],
                                          target_layer=1, eta=3.5, reg_lambda=0.0001)
                expected_deleted_hit = m.evaluate_recall(facts[idx][0], facts[idx][1])[0]
                self.assertEqual(audit["per_fact"][idx]["deleted_fact_recalled_without_imprint"], expected_deleted_hit)

    def test_on_error_policy_and_complete_plan_run_mapping(self):
        # Zero ops in OPS_ALLOWED may fall back to "custom operation" in plan_run
        all_steps = "\n".join(f"    step {op}" for op in sorted(w.OPS_ALLOWED))
        prog_all = w.parse_args_lines(f"experiment map_all:\nsteps:\n{all_steps}\n")
        plan = w.plan_run(prog_all, [st for _, s in prog_all["steps"] for op in [s.split()[1]]
                                     for st in [{"sec": "steps", "op": op, "expr": s, "args": ""}]])
        custom_ops = [op for op, desc in plan["pasos_mapeo"].items() if desc == "custom operation"]
        self.assertEqual(custom_ops, [], f"Ops falling back to custom operation: {custom_ops}")

        # Default on_error=stop marks downstream step as skipped_after_failure
        with tempfile.TemporaryDirectory() as tmp:
            missing = (Path(tmp) / "missing.json").as_posix()
            stop_prog = w.parse_args_lines(
                f"experiment stop_default:\nsteps:\n    step compare {missing}\n    step list_patches\n"
            )
            s1, errs1 = w.validate(stop_prog)
            self.assertEqual(errs1, [])
            r1 = w.execute_plan_v4(w.plan_run(stop_prog, s1), stop_prog, dry_run=True)
            self.assertEqual(r1[0]["status"], "error")
            self.assertEqual(r1[1]["status"], "skipped_after_failure")

            # Explicit on_error: continue runs step 2 despite step 1 error
            cont_prog = w.parse_args_lines(
                f"experiment cont_explicit:\non_error: continue\nsteps:\n    step compare {missing}\n    step list_patches\n"
            )
            s2, errs2 = w.validate(cont_prog)
            self.assertEqual(errs2, [])
            r2 = w.execute_plan_v4(w.plan_run(cont_prog, s2), cont_prog, dry_run=True)
            self.assertEqual(r2[0]["status"], "error")
            self.assertEqual(r2[1]["status"], "ok")

    def test_09_wspl_program_dry_run_and_exact_patch_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sf = _make_st_model(root, cols=16, name="base_st")
            vec = root / "dir.npy"
            np.save(vec, np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
            probe_out = root / "probe_wspl"

            # dry-run probe_columns + verify feasibility and validate_step_args
            prog_probe = w.parse_args_lines(
                "experiment probe_dry:\n"
                "budgets:\n"
                "    allow_write = true\n"
                "steps:\n"
                f"    step probe_columns model={sf.as_posix()} tensor={TENSOR} direction={vec.as_posix()} "
                f"out={probe_out.as_posix()} top_k=2 alpha=0.1 mode=subtract_direction\n"
            )
            steps, errs = w.validate(prog_probe)
            self.assertEqual(errs, [])
            ferrs, _ = w.check_feasibility(prog_probe, steps)
            self.assertEqual(ferrs, [])
            res_dry = w.execute_plan_v4(w.plan_run(prog_probe, steps), prog_probe, dry_run=True)
            self.assertEqual(res_dry[0]["execution_state"], "simulated")
            self.assertFalse(probe_out.exists())

            # Real run writes probe artifacts, then .wspl applies patch exact=true & rollbacks verify_exact=true
            res_run = w.execute_plan_v4(w.plan_run(prog_probe, steps), prog_probe, dry_run=False)
            self.assertEqual(res_run[0]["execution_state"], "executed")
            self.assertTrue((probe_out / "candidates.json").is_file())
            first_patch = probe_out / json.loads((probe_out / "candidates.json").read_text(encoding="utf-8"))["candidates"][0]["patch"]
            session_dir = root / "sess"
            edited_dir = root / "edited_wspl"

            prog_patch = w.parse_args_lines(
                "experiment exact_patch_roundtrip:\n"
                "budgets:\n"
                "    allow_write = true\n"
                "steps:\n"
                f"    step apply_patch patch={first_patch.as_posix()} target={sf.as_posix()} "
                f"out={edited_dir.as_posix()} session={session_dir.as_posix()} exact=true\n"
                f"    step rollback_last session={session_dir.as_posix()} verify_exact=true\n"
            )
            psteps, perrs = w.validate(prog_patch)
            self.assertEqual(perrs, [])
            pferrs, _ = w.check_feasibility(prog_patch, psteps)
            self.assertEqual(pferrs, [])
            pres = w.execute_plan_v4(w.plan_run(prog_patch, psteps), prog_patch, dry_run=False)
            self.assertEqual([r["status"] for r in pres], ["ok", "ok"])
            self.assertIsNotNone(pres[0]["result"]["exact_rollback"])
            self.assertTrue(pres[1]["result"]["exact"])
            self.assertEqual(pres[1]["result"]["stack_depth"], 0)

    def test_procrustes_alignment_wide_target_and_zero_row_stability(self):
        # Source dim 4 embedded isometrically into target dim 8 (+ 1 degenerate zero-variation row)
        g = torch.Generator().manual_seed(7)
        Es_core = torch.randn(10, 4, generator=g)
        Q, _ = torch.linalg.qr(torch.randn(8, 4, generator=g))
        Et_core = Es_core @ Q.T
        Es = torch.cat([Es_core, Es_core.mean(dim=0, keepdim=True)], dim=0)
        Et = torch.cat([Et_core, Et_core.mean(dim=0, keepdim=True)], dim=0)
        T, mean_cos, ortho_err = w.compute_procrustes_alignment(Es, Et)
        self.assertEqual(tuple(T.shape), (8, 4))
        self.assertTrue(torch.isfinite(T).all())
        self.assertGreater(mean_cos, 0.89)
        self.assertLess(ortho_err, 1e-4)

    def test_evaluate_candidate_sealed_fail_sets_assertion_failed_and_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prog = w.parse_args_lines(
                "experiment eval_fail_stop:\n"
                "budgets:\n"
                "    allow_write = true\n"
                "steps:\n"
                f"    step evaluate_candidate registration={(root / 'reg.json').as_posix()} "
                "candidate=column-3 stage=sealed-1 base_port=8100 edit_port=8110 placebo_port=8111 "
                f"out={(root / 'gate_out').as_posix()}\n"
                "    step list_patches\n"
            )
            steps, errs = w.validate(prog)
            self.assertEqual(errs, [])
            fake_gate = {"passed": False, "stage": "sealed-1", "reasons": ["placebo also improved"], "rollback": {"exact": True}}
            with mock.patch("engine.wsplang_eval.evaluate_candidate", return_value=fake_gate):
                res = w.execute_plan_v4(w.plan_run(prog, steps), prog, dry_run=False)
            self.assertEqual(res[0]["status"], "assertion_failed")
            self.assertEqual(w.run_exit_code(res), 1)
            self.assertEqual(res[1]["status"], "skipped_after_failure")


if __name__ == "__main__":
    unittest.main()
