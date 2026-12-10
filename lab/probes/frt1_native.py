"""Native inference adapter; no downloads or weight changes."""
import numpy as np
import torch

GUIDANCE = "Evaluate each parenthesized operation from the inside out. XOR is true exactly when its operands differ. "


def make_evaluator(model, tokenizer):
    labels = [tokenizer.encode(s, add_special_tokens=False) for s in (" False", " True")]
    if any(len(x) != 1 for x in labels) or labels[0] == labels[1]:
        raise ValueError("distinct single-token labels required")

    @torch.inference_mode()
    def evaluate(rows, guided=False):
        if model.training:
            raise ValueError("evaluation mode required")
        device = model.get_input_embeddings().weight.device
        margins = []
        for expr, truth in rows:
            prompt = (GUIDANCE if guided else "") + f"Is this statement true? {expr}\nAnswer:"
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            for label, token in zip((" False", " True"), labels):
                if tokenizer.encode(prompt + label, add_special_tokens=False) != ids + token:
                    raise ValueError("answer token boundary changed")
            logits = model(input_ids=torch.tensor([ids], device=device), use_cache=False).logits[0, -1].float()
            margins.append(float(logits[labels[int(truth)][0]] - logits[labels[1-int(truth)][0]]))
        result = np.asarray(margins, dtype=np.float64)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite margin")
        return result

    return evaluate
