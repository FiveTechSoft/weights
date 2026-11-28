"""Local native Qwen decoder adapters, including MiMo-V2.6-Distill-Qwen-9B."""

from pathlib import Path
from types import SimpleNamespace

import torch
from engine.verified_model import read_json


class Decoder:
    def __init__(self, path, device="cpu"):
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

        cfg = read_json(Path(path) / "config.json")
        conf = cfg.get("text_config", cfg)
        if conf.get("hidden_act", "silu") != "silu":
            raise ValueError("native compiler requires SwiGLU with SiLU activation")
        family = cfg["model_type"]
        if family not in ("qwen2", "qwen3", "qwen3_5", "qwen3_5_text"):
            raise ValueError(f"unsupported Hugging Face decoder {family}")
        cls = AutoModelForImageTextToText if family == "qwen3_5" else AutoModelForCausalLM
        self.device = torch.device(device)
        self.model = (
            cls.from_pretrained(
                path, local_files_only=True, trust_remote_code=False, dtype="auto", attn_implementation="eager"
            )
            .eval()
            .to(self.device)
        )
        backbone = self.model.model
        text = getattr(backbone, "language_model", backbone)
        self.mlp = text.layers[-1].mlp
        self.norm = text.norm
        self.head = self.model.get_output_embeddings()
        self.prefix = next(k for k, v in self.model.named_modules() if v is self.mlp)
        self.config = SimpleNamespace(vocab_size=conf["vocab_size"], block_size=conf["max_position_embeddings"])
        self.batch = 4 if conf["hidden_size"] >= 3000 else 16
        self.dtype = self.mlp.down_proj.weight.dtype

    @torch.inference_mode()
    def forward(self, ids):
        rows = []
        for batch in ids.split(self.batch):
            result = self.model(input_ids=batch.to(self.device), use_cache=False, logits_to_keep=1)
            rows.append(result.logits[:, -1:].float().cpu())
        return torch.cat(rows), None

    @torch.inference_mode()
    def cache(self, rows):
        """Capture final token states on discovery data for fast native-MLP screening."""
        parts = {k: [] for k in ("input", "activations", "residual", "top", "pred", "labels")}

        def hook(key):
            def take(_module, args):
                parts[key].append(args[0][:, -1].detach().float().cpu().clone())

            return take

        handles = [
            self.mlp.register_forward_pre_hook(hook("input")),
            self.mlp.down_proj.register_forward_pre_hook(hook("activations")),
            self.norm.register_forward_pre_hook(hook("residual")),
        ]
        try:
            for ids, labels in rows.batches:
                logits = self.forward(ids)[0][:, -1]
                top = logits.topk(min(24, logits.shape[-1])).indices
                parts["top"].append(top)
                parts["pred"].append(top[:, 0])
                parts["labels"].append(labels)
        finally:
            for h in handles:
                h.remove()
        return {k: torch.cat(v) for k, v in parts.items()}


def load_for_evaluation(path, architecture=None, device="cpu"):
    from engine.repair_patch import hf_dir

    if hf_dir(path):
        return Decoder(path, device)
    from engine.verified_model import checkpoint

    return checkpoint(path, architecture)[1]
