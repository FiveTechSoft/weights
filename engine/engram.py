"""Off-Weight N-Gram Associative Engram Table (WSP-Lang 1.1, Qwen4-inspired).

Decouples static factual/associative memory from base model weights (``down_proj``):
instead of writing into MLP matrices (which competes with null-space capacity and
can drift WikiText-2 perplexity), ``EngramTable`` stores per-N-gram residual vectors
``v(k) in R^d_model`` off-weight (in RAM/disk as a versionable ``.engram.pt`` table)
and injects them at a chosen decoder layer ``inject_layer`` via a Qwen4-style
data-dependent context gate:

    h'_l(t) = h_l(t) + scale * g(h_l(t), k_t) * v(k_t)
    g(h_l(t), k_t) = sigmoid(beta * (cos(h_l(t), mu_k) - tau))   if k_t in table
                   = 0                                            otherwise

Key scientific & engineering properties:
1. **Zero base-weight modification**: ``weights_modified = False``. Base checkpoints
   stay byte-identical and any Engram table can be attached, merged, or detached in O(1).
2. **Exact 0.0000% drift on non-trigger prose**: When no compiled N-gram matches at
   position ``t``, the injected delta is identically zero.
3. **Falsifiable controls built-in**: Every compiled table can generate a matched-L2-norm
   random-value placebo table sharing the exact same keys, context centroids, and gate.
4. **Cold-reload verifiable**: Save/load round-trip via ``.engram.pt`` + JSON manifest.
"""
from __future__ import annotations

import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from engine.state_bridge import get_decoder_layers, matched_norm_placebo


class EngramTable:
    """Off-weight N-gram associative memory table with data-dependent context gating."""

    def __init__(
        self,
        *,
        d_model: int,
        inject_layer: int = 2,
        max_ngram: int = 4,
        gate_beta: float = 10.0,
        gate_tau: float = 0.25,
        scale: float = 1.0,
        entries: Optional[Dict[Tuple[int, ...], Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.d_model = int(d_model)
        self.inject_layer = int(inject_layer)
        self.max_ngram = max(1, int(max_ngram))
        self.gate_beta = float(gate_beta)
        self.gate_tau = float(gate_tau)
        self.scale = float(scale)
        self.entries: Dict[Tuple[int, ...], Dict[str, Any]] = {}
        if entries:
            for k, rec in entries.items():
                self.put(
                    tuple(int(x) for x in k),
                    rec["vector"],
                    rec["centroid"],
                    label=rec.get("label", ""),
                )
        self.metadata: Dict[str, Any] = dict(metadata or {})

    def __len__(self) -> int:
        return len(self.entries)

    def put(
        self,
        ngram_key: Sequence[int],
        vector: torch.Tensor,
        centroid: torch.Tensor,
        *,
        label: str = "",
    ) -> None:
        key = tuple(int(x) for x in ngram_key)
        if not key:
            raise ValueError("ngram_key must be non-empty")
        v = torch.as_tensor(vector, dtype=torch.float32).reshape(-1)
        mu = torch.as_tensor(centroid, dtype=torch.float32).reshape(-1)
        if v.shape[0] != self.d_model or mu.shape[0] != self.d_model:
            raise ValueError(
                f"Expected d_model={self.d_model}, got vector={tuple(v.shape)}, centroid={tuple(mu.shape)}"
            )
        if len(key) > self.max_ngram:
            self.max_ngram = len(key)
        self.entries[key] = {
            "vector": v.detach().cpu().clone(),
            "centroid": F.normalize(mu.detach().cpu().clone(), dim=0),
            "label": str(label),
        }

    def remove_keys(self, keys: Iterable[Sequence[int]]) -> int:
        removed = 0
        for k in keys:
            tk = tuple(int(x) for x in k)
            if tk in self.entries:
                del self.entries[tk]
                removed += 1
        return removed

    def merge(self, other: "EngramTable", *, overwrite: bool = True) -> "EngramTable":
        """Combine two Engram tables into a new table without modifying either input."""
        if other.d_model != self.d_model or other.inject_layer != self.inject_layer:
            raise ValueError(
                f"Incompatible Engram tables: ({self.d_model}, L{self.inject_layer}) vs "
                f"({other.d_model}, L{other.inject_layer})"
            )
        merged = EngramTable(
            d_model=self.d_model,
            inject_layer=self.inject_layer,
            max_ngram=max(self.max_ngram, other.max_ngram),
            gate_beta=self.gate_beta,
            gate_tau=self.gate_tau,
            scale=self.scale,
            entries=self.entries,
            metadata={**self.metadata, "merged_from": [self.metadata.get("name", "a"), other.metadata.get("name", "b")]},
        )
        for k, rec in other.entries.items():
            if overwrite or k not in merged.entries:
                merged.put(k, rec["vector"], rec["centroid"], label=rec.get("label", ""))
        return merged

    def match_at_position(self, token_ids: Sequence[int], pos: int) -> Optional[Tuple[int, ...]]:
        """Longest-match-first N-gram lookup ending at token position ``pos`` (inclusive)."""
        max_len = min(self.max_ngram, pos + 1)
        for n in range(max_len, 0, -1):
            key = tuple(int(x) for x in token_ids[pos - n + 1 : pos + 1])
            if key in self.entries:
                return key
        return None

    def compute_gate(self, h_vec: torch.Tensor, centroid: torch.Tensor) -> torch.Tensor:
        """Qwen4-style data-dependent read gate g(h, mu) in (0, 1)."""
        h_norm = F.normalize(h_vec.float(), dim=-1)
        mu = centroid.to(device=h_vec.device, dtype=torch.float32)
        cos_sim = torch.dot(h_norm, mu)
        return torch.sigmoid(self.gate_beta * (cos_sim - self.gate_tau))

    def apply_to_hidden(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        """Apply Engram residual injection to ``hidden`` [B, T, D] given ``input_ids`` [B, T].

        Returns ``(new_hidden, n_hits)``. If ``n_hits == 0``, returns the exact unmodified
        input tensor (zero numerical drift).
        """
        if not self.entries:
            return hidden, 0
        bsz, seq_len, _ = hidden.shape
        matches: List[Tuple[int, int, Tuple[int, ...]]] = []
        ids_cpu = input_ids.detach().cpu().tolist()
        for b in range(bsz):
            seq = ids_cpu[b]
            for t in range(seq_len):
                key = self.match_at_position(seq, t)
                if key is not None:
                    matches.append((b, t, key))
        if not matches:
            return hidden, 0

        out = hidden.clone()
        for b, t, key in matches:
            rec = self.entries[key]
            g = self.compute_gate(out[b, t], rec["centroid"])
            vec = rec["vector"].to(device=out.device, dtype=torch.float32)
            delta = (self.scale * g) * vec
            out[b, t] = (out[b, t].float() + delta).to(dtype=out.dtype)
        return out, len(matches)

    def make_placebo(self, seed: int = 42) -> "EngramTable":
        """Build a falsifiable matched-L2-norm random-vector placebo sharing identical keys & centroids."""
        if not self.entries:
            return EngramTable(
                d_model=self.d_model,
                inject_layer=self.inject_layer,
                max_ngram=self.max_ngram,
                gate_beta=self.gate_beta,
                gate_tau=self.gate_tau,
                scale=self.scale,
                metadata={**self.metadata, "is_placebo": True, "placebo_seed": int(seed)},
            )
        keys = sorted(self.entries.keys())
        stacked = torch.stack([self.entries[k]["vector"] for k in keys], dim=0)
        rand_vecs = matched_norm_placebo(stacked, seed=seed)
        placebo_entries = {
            k: {
                "vector": rand_vecs[i],
                "centroid": self.entries[k]["centroid"],
                "label": self.entries[k].get("label", ""),
            }
            for i, k in enumerate(keys)
        }
        return EngramTable(
            d_model=self.d_model,
            inject_layer=self.inject_layer,
            max_ngram=self.max_ngram,
            gate_beta=self.gate_beta,
            gate_tau=self.gate_tau,
            scale=self.scale,
            entries=placebo_entries,
            metadata={**self.metadata, "is_placebo": True, "placebo_seed": int(seed)},
        )

    @contextmanager
    def attach(self, model: Any, input_ids_ref: Dict[str, Optional[torch.Tensor]]):
        """Attach a forward hook at ``inject_layer`` reading the active ``input_ids`` from ``input_ids_ref['ids']``."""
        layers = get_decoder_layers(model)
        stats = {"hits": 0, "calls": 0}

        def _hook(_mod, _inp, out):
            stats["calls"] += 1
            ids = input_ids_ref.get("ids")
            if ids is None:
                return out
            if isinstance(out, tuple):
                new_h, hits = self.apply_to_hidden(out[0], ids)
                stats["hits"] += hits
                return (new_h,) + out[1:]
            new_h, hits = self.apply_to_hidden(out, ids)
            stats["hits"] += hits
            return new_h

        handle = layers[self.inject_layer].register_forward_hook(_hook)
        try:
            yield stats
        finally:
            handle.remove()

    def save(self, out_path: Path) -> Dict[str, Any]:
        """Persist table to ``<out_path>.engram.pt`` (or exact path if ``.pt``) and return sha256 manifest."""
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "protocol": "wsplang-engram-v1",
            "d_model": self.d_model,
            "inject_layer": self.inject_layer,
            "max_ngram": self.max_ngram,
            "gate_beta": self.gate_beta,
            "gate_tau": self.gate_tau,
            "scale": self.scale,
            "metadata": self.metadata,
            "entries": [
                {
                    "key": list(k),
                    "vector": rec["vector"],
                    "centroid": rec["centroid"],
                    "label": rec.get("label", ""),
                }
                for k, rec in sorted(self.entries.items())
            ],
        }
        torch.save(payload, str(p))
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        return {
            "path": str(p),
            "sha256": sha,
            "n_entries": len(self.entries),
            "d_model": self.d_model,
            "inject_layer": self.inject_layer,
            "bytes": p.stat().st_size,
        }

    @classmethod
    def load(cls, path: Path) -> "EngramTable":
        """Cold-reload an EngramTable from disk."""
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        entries = {
            tuple(int(x) for x in rec["key"]): {
                "vector": rec["vector"],
                "centroid": rec["centroid"],
                "label": rec.get("label", ""),
            }
            for rec in payload["entries"]
        }
        return cls(
            d_model=int(payload["d_model"]),
            inject_layer=int(payload["inject_layer"]),
            max_ngram=int(payload["max_ngram"]),
            gate_beta=float(payload["gate_beta"]),
            gate_tau=float(payload["gate_tau"]),
            scale=float(payload["scale"]),
            entries=entries,
            metadata=payload.get("metadata", {}),
        )


def _find_subsequence_end(seq: Sequence[int], sub: Sequence[int]) -> Optional[int]:
    """Return the last-token index of the last occurrence of ``sub`` inside ``seq``."""
    n = len(sub)
    if n == 0 or n > len(seq):
        return None
    for i in range(len(seq) - n, -1, -1):
        if list(seq[i : i + n]) == list(sub):
            return i + n - 1
    return None


def compile_engram_hf(
    model_path: str,
    spec_path: str,
    out_dir: str,
    *,
    inject_layer: int = 2,
    steps: int = 24,
    lr: float = 0.15,
    gate_beta: float = 8.0,
    gate_tau: float = 0.2,
    seed: int = 42,
    include_placebo: bool = True,
    verify_cold_reload: bool = True,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Compile a JSON knowledge spec into a standalone off-weight ``EngramTable``.

    Base model weights are NEVER modified (``weights_modified = False``).
    Spec JSON format:
    ```json
    {
      "facts": [
        {
          "trigger": "Zorblax",
          "answer": "Mars",
          "distractor": "Venus",
          "fit_prompts": ["Fact: Zorblax is located on", "Where is Zorblax? On"],
          "unseen_prompts": ["The planet of Zorblax is"]
        }
      ],
      "unknown_prompts": [
        {"prompt": "The planet of Qwertyuiop is", "answer": "Mars", "distractor": "Venus"}
      ]
    }
    ```
    """
    t0 = time.perf_counter()
    spec_p = Path(spec_path)
    if not spec_p.is_file():
        raise FileNotFoundError(f"compile_engram spec not found: {spec_p}")
    spec = json.loads(spec_p.read_text(encoding="utf-8"))
    facts = spec.get("facts") or []
    if not facts:
        raise ValueError("compile_engram spec must contain a non-empty 'facts' list")

    if dry_run:
        return {
            "protocol": "wsplang-engram-v1",
            "status": "dry_run",
            "model": str(model_path),
            "spec": str(spec_p),
            "out_dir": str(out_dir),
            "inject_layer": int(inject_layer),
            "n_facts": len(facts),
            "weights_modified": False,
        }

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(int(seed))
    tok = AutoTokenizer.from_pretrained(str(model_path))
    try:
        model = AutoModelForCausalLM.from_pretrained(str(model_path), dtype=torch.float32)
    except Exception:
        from transformers import Qwen3_5ForConditionalGeneration

        model = Qwen3_5ForConditionalGeneration.from_pretrained(str(model_path), dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    layers = get_decoder_layers(model)
    d_model = int(getattr(model.config, "hidden_size", None) or getattr(model.config.text_config, "hidden_size"))

    table = EngramTable(
        d_model=d_model,
        inject_layer=int(inject_layer),
        gate_beta=float(gate_beta),
        gate_tau=float(gate_tau),
        metadata={"model": str(model_path), "spec": str(spec_p), "seed": int(seed)},
    )

    def _tok_first(txt: str) -> int:
        s = txt if txt.startswith(" ") else f" {txt}"
        return int(tok(s, add_special_tokens=False).input_ids[0])

    # Compile one independent vector v_k per fact trigger (zero interference across facts!)
    for fact in facts:
        trigger = str(fact["trigger"])
        trig_ids = tok(f" {trigger}", add_special_tokens=False).input_ids or tok(trigger, add_special_tokens=False).input_ids
        pos_id = _tok_first(str(fact["answer"]))
        neg_id = _tok_first(str(fact.get("distractor", "unknown")))
        fit_prompts = [str(p) for p in fact.get("fit_prompts", [f"{trigger}:"])]

        # 1. Capture base hidden centroid mu_k at trigger end position in inject_layer
        centroids: List[torch.Tensor] = []
        prompt_records: List[Tuple[List[int], int]] = []
        for fp in fit_prompts:
            ids = tok(fp, add_special_tokens=False).input_ids
            end_pos = _find_subsequence_end(ids, trig_ids)
            if end_pos is None:
                # Fallback: match without leading space
                alt_ids = tok(trigger, add_special_tokens=False).input_ids
                end_pos = _find_subsequence_end(ids, alt_ids)
                if end_pos is not None:
                    trig_ids = alt_ids
                else:
                    end_pos = len(ids) - 1
            prompt_records.append((ids, end_pos))
            cap: Dict[str, torch.Tensor] = {}

            def _cap_hk(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                cap["h"] = h[0, end_pos, :].detach().clone()

            hk = layers[int(inject_layer)].register_forward_hook(_cap_hk)
            try:
                with torch.no_grad():
                    model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False)
            finally:
                hk.remove()
            centroids.append(cap["h"])

        mu_k = F.normalize(torch.stack(centroids, dim=0).mean(dim=0).float(), dim=0)

        # 2. Optimize ONLY v_k in R^d_model (base weights 100% frozen)
        v_param = torch.zeros(d_model, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([v_param], lr=float(lr))

        for _ in range(int(steps)):
            opt.zero_grad()
            total_loss = torch.tensor(0.0)
            for ids, end_pos in prompt_records:
                def _inj_hk(_m, _i, out, _pos=end_pos):
                    if isinstance(out, tuple):
                        h = out[0].clone()
                        h[0, _pos, :] = h[0, _pos, :] + v_param.to(dtype=h.dtype, device=h.device)
                        return (h,) + out[1:]
                    h = out.clone()
                    h[0, _pos, :] = h[0, _pos, :] + v_param.to(dtype=h.dtype, device=h.device)
                    return h

                hk = layers[int(inject_layer)].register_forward_hook(_inj_hk)
                try:
                    lg = model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False).logits[0, -1, :].float()
                finally:
                    hk.remove()
                loss = F.cross_entropy(lg.unsqueeze(0), torch.tensor([pos_id])) + 0.5 * F.relu(3.0 - (lg[pos_id] - lg[neg_id]))
                total_loss = total_loss + loss / len(prompt_records)
            total_loss = total_loss + 1e-3 * (v_param.norm() ** 2)
            total_loss.backward()
            opt.step()

        table.put(trig_ids, v_param.detach(), mu_k, label=f"{trigger}->{fact['answer']}")

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    pt_path = out_p / "engram_table.engram.pt"
    saved_meta = table.save(pt_path)

    eval_table = EngramTable.load(pt_path) if verify_cold_reload else table

    def _eval_table(tbl: Optional[EngramTable]) -> Dict[str, Any]:
        unseen_hits = 0
        unseen_total = 0
        unknown_hits = 0
        unknown_total = 0
        id_ref: Dict[str, Optional[torch.Tensor]] = {"ids": None}

        def _score(prompt: str, pos_id: int, neg_id: int) -> Tuple[int, float]:
            ids = tok(prompt, add_special_tokens=False).input_ids
            inp = torch.tensor([ids], dtype=torch.long)
            id_ref["ids"] = inp
            with torch.no_grad():
                lg = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
            margin = float((lg[pos_id] - lg[neg_id]).item())
            return int(margin > 0.0), margin

        ctx = tbl.attach(model, id_ref) if tbl is not None else None
        if ctx is not None:
            with ctx as stats:
                for fact in facts:
                    pos_id = _tok_first(str(fact["answer"]))
                    neg_id = _tok_first(str(fact.get("distractor", "unknown")))
                    for up in fact.get("unseen_prompts", []):
                        hit, _ = _score(str(up), pos_id, neg_id)
                        unseen_hits += hit
                        unseen_total += 1
                for unk in spec.get("unknown_prompts", []):
                    pos_id = _tok_first(str(unk["answer"]))
                    neg_id = _tok_first(str(unk.get("distractor", "unknown")))
                    hit, _ = _score(str(unk["prompt"]), pos_id, neg_id)
                    unknown_hits += hit
                    unknown_total += 1
                n_table_hits = stats["hits"]
        else:
            for fact in facts:
                pos_id = _tok_first(str(fact["answer"]))
                neg_id = _tok_first(str(fact.get("distractor", "unknown")))
                for up in fact.get("unseen_prompts", []):
                    hit, _ = _score(str(up), pos_id, neg_id)
                    unseen_hits += hit
                    unseen_total += 1
            n_table_hits = 0

        return {
            "unseen_acc": round(unseen_hits / max(unseen_total, 1), 4) if unseen_total else None,
            "unseen_hits": unseen_hits,
            "unseen_total": unseen_total,
            "unknown_false_rate": round(unknown_hits / max(unknown_total, 1), 4) if unknown_total else 0.0,
            "table_trigger_hits": n_table_hits,
        }

    base_res = _eval_table(None)
    compiled_res = _eval_table(eval_table)
    placebo_res = _eval_table(eval_table.make_placebo(seed=seed)) if include_placebo else None

    report: Dict[str, Any] = {
        "protocol": "wsplang-engram-v1",
        "model": str(model_path),
        "spec": str(spec_p),
        "weights_modified": False,
        "engram_table": saved_meta,
        "cold_reloaded": bool(verify_cold_reload),
        "base": base_res,
        "compiled": compiled_res,
        "placebo": placebo_res,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    rep_path = out_p / "compile_engram_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_out"] = str(rep_path)
    return report
