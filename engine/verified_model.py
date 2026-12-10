"""Shared checkpoint and next-token evaluation for verified NanoGPT edits."""

from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile

import torch
from safetensors import safe_open
from engine.nanogpt_runtime import GPTConfig, NanoGPT
from engine.wsplang import guard_model_write, guarded_save
from engine.wsplpatch import sha256_file


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checkpoint(source, architecture=None):
    source = Path(source)
    if source.is_dir():
        source = source / "model.safetensors"
    with safe_open(source, framework="pt") as f:
        meta = f.metadata() or {}
        if not torch.equal(f.get_tensor("transformer.wte.weight"), f.get_tensor("lm_head.weight")):
            raise ValueError("checkpoint breaks the tied NanoGPT output embedding")
    if architecture is not None:
        if "architecture" in meta and json.loads(meta["architecture"]) != architecture:
            raise ValueError("architecture override conflicts with checkpoint metadata")
        meta["architecture"] = json.dumps(architecture)
    if "architecture" not in meta:
        raise ValueError("supply NanoGPT architecture in checkpoint metadata or the input specification")
    arch = json.loads(meta["architecture"])
    cfg = GPTConfig(
        vocab_size=arch["vocab"],
        n_embd=arch["d"],
        n_head=arch["heads"],
        n_layer=arch["layers"],
        block_size=arch["block"],
        d_ff=arch["ff"],
        bias=arch.get("bias", False),
    )
    rt = NanoGPT(cfg)
    rt.load_checkpoint(source)
    rt.model.eval()
    return source, rt, meta


class Examples:
    """Batch variable-length examples without padding, preserving exact attention."""

    def __init__(self, rows, cfg):
        if not isinstance(rows, list) or not rows:
            raise ValueError("expected non-empty evaluation examples")
        groups = defaultdict(list)
        self.prompts = set()
        for row in rows:
            ids, target = row["ids"], row["target"]
            if not isinstance(ids, list) or not 0 < len(ids) <= cfg.block_size:
                raise ValueError("invalid context length")
            if any(type(i) is not int or not 0 <= i < cfg.vocab_size for i in [*ids, target]):
                raise ValueError("invalid token id")
            key = tuple(ids)
            if key in self.prompts:
                raise ValueError("duplicate example")
            self.prompts.add(key)
            groups[len(ids)].append((ids, target))
        self.batches = []
        for group in groups.values():
            for off in range(0, len(group), 128):
                ids, targets = zip(*group[off : off + 128])
                self.batches.append((torch.tensor(ids), torch.tensor(targets)))

    @torch.inference_mode()
    def hits(self, rt):
        hits = set()
        for ids, targets in self.batches:
            logits, _ = rt.forward(ids)
            logits = logits[:, -1, :]
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite model logits")
            hits.update(map(tuple, ids[logits.argmax(-1) == targets].tolist()))
        return hits

    def counts(self, hits):
        total = len(self.prompts)
        return dict(correct=len(hits), total=total, accuracy=len(hits) / total)

    def measure(self, rt):
        return self.counts(self.hits(rt))


def distinct(splits):
    seen = set()
    for dataset in splits:
        if seen & dataset.prompts:
            raise ValueError("overlapping prompts in evaluation splits")
        seen.update(dataset.prompts)


def checked_budgets(rt, budgets):
    limit = budgets.get("target_parameter_fraction")
    if limit is None:
        return budgets
    if not 0 <= limit <= 1:
        raise ValueError("target_parameter_fraction must lie in [0,1]")
    count = int(limit * rt.count_parameters())
    absolute = budgets.get("max_modified_weights")
    return dict(budgets, max_modified_weights=count if absolute is None else min(count, absolute))


def candidate_state(rt):
    state = rt.export_state_dict()
    if any(not torch.isfinite(t).all() for t in state.values()):
        raise ValueError("nonfinite candidate")
    return state


def check_candidate(rt, source, budgets):
    return guard_model_write(candidate_state(rt), None, source, checked_budgets(rt, budgets), set())


def save_candidate(rt, source, out, meta, budgets):
    return guarded_save(candidate_state(rt), out, source, checked_budgets(rt, budgets), set(), metadata=meta)


@contextmanager
def publication(destination):
    """Stage in the output filesystem, publish once. Concurrent runs never mix."""
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        yield stage
        if destination.exists():
            raise FileExistsError(destination)
        # Successful and rejected runs both contain report.json. A racing
        # rename cannot replace another completed non-empty output directory.
        stage.rename(destination)


def provenance(source, spec):
    return {"source_sha256": sha256_file(source), "spec_sha256": sha256_file(spec)}
