"""Read-only, source-bound next-token inference with compiled memory.

This is an architecture extension, not a native HF/GGUF weight patch.
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from engine.compiled_memory import CompiledMemory
from engine.repair_patch import model_id

MODEL = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
SOURCE_SHA = "584b7f1a6bceda4d1f8e5d8c0dd26832a74366e5ef4445598c784ea42884419a"
VOCAB = 151936
HIDDEN = 896


class CompactRecipient:
    """Load verified local recipient and memory together; no external feature inputs."""

    @classmethod
    def load(cls, root, memory_path, expected_sha256):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        root = Path(root)
        source = model_id(root)
        if source != SOURCE_SHA:
            raise ValueError("recipient fingerprint mismatch")
        memory = CompiledMemory.load(memory_path, expected_sha256=expected_sha256,
            vocab_size=VOCAB, hidden_size=HIDDEN,
            expected_source_sha256=SOURCE_SHA, actual_source_sha256=source)
        tok = AutoTokenizer.from_pretrained(str(root), local_files_only=True,
                     use_fast=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(str(root), local_files_only=True,
                     trust_remote_code=False, dtype=torch.float32, attn_implementation="eager").eval()
        cfg = model.config
        if (cfg.model_type != "qwen2" or cfg.num_hidden_layers != 24
                or cfg.hidden_size != HIDDEN or cfg.vocab_size != VOCAB
                or model_id(root) != source):
            raise ValueError("recipient configuration or source changed")
        return cls(tok, model, memory)

    def __init__(self, tokenizer, model, memory):
        self.tokenizer = tokenizer
        self.model = model
        self.memory = memory

    @torch.inference_mode()
    def next_logits_with_base(self, ids):
        if any(m.training for m in self.model.modules()):
            raise ValueError("eval model required")
        if not isinstance(ids, (tuple,list)) or not ids or any(
                type(i) is not int or not 0 <= i < VOCAB for i in ids):
            raise ValueError("invalid input token sequence")
        x = torch.tensor([ids], dtype=torch.long)
        result = self.model(input_ids=x, attention_mask=torch.ones_like(x),
                 position_ids=torch.arange(x.shape[1]).unsqueeze(0),
                 use_cache=False, output_hidden_states=True, return_dict=True)
        rel = F.normalize(result.hidden_states[21][:,-1].float(), dim=-1)
        base = result.logits[:, -1].float()
        scores, active = self.memory.apply(x, rel, base, self.model.lm_head.weight)
        return base, scores, active

    def next_logits(self, ids):
        _, scores, active = self.next_logits_with_base(ids)
        return scores, active

    def predict(self, prompt):
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        logits, active = self.next_logits(ids)
        return self.tokenizer.decode([int(logits.argmax())]), bool(active.any())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="local pinned recipient snapshot")
    parser.add_argument("--memory", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--prompt", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    recipient = CompactRecipient.load(args.model,args.memory,args.sha256)
    token, active = recipient.predict(args.prompt)
    print(token)
    print("memory_active", active)


if __name__ == "__main__":
    main()
