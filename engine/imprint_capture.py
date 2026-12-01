"""Capture subject-token MLP keys and post-block states without runtime patches."""
from collections import defaultdict

import torch


def subject_position(tokenizer, before, subject, after, *, prefix="\n", add_special_tokens=False):
    """Use tokenizer offsets, not guessed token counts; reject missing spans."""
    if not subject or not all(isinstance(s, str) for s in (before, subject, after, prefix)):
        raise ValueError("invalid subject span")
    text = prefix + before + subject + after
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=add_special_tokens)
    start, end = len(prefix)+len(before), len(prefix)+len(before)+len(subject)
    positions = [i for i, (a, b) in enumerate(enc["offset_mapping"])
                 if b > a and a < end and b > start]
    if not positions:
        raise ValueError("subject not represented by tokenizer")
    if positions[-1] == 0:
        raise ValueError("subject collides with position-zero attention sink")
    return list(enc["input_ids"]), positions[-1]


@torch.inference_mode()
def capture_layer(forward, block, rows, *, device="cpu", batch_size=8):
    """Rows are (token_ids, subject_position) pairs, output in original order.

    forward(ids) must execute the given decoder block once. Batch equal-length
    rows only, preserving exact token positions without padding or mask changes.
    """
    if not rows or type(batch_size) is not int or batch_size < 1:
        raise ValueError("empty capture or invalid batch size")
    groups = defaultdict(list)
    for i, (ids, pos) in enumerate(rows):
        if not ids or type(pos) is not int or not 0 <= pos < len(ids):
            raise ValueError("invalid capture row")
        groups[len(ids)].append((i, ids, pos))
    keys, states = {}, {}
    for group in groups.values():
        for start in range(0, len(group), batch_size):
            batch = group[start:start+batch_size]
            ids = torch.tensor([r[1] for r in batch], device=device)
            pos = torch.tensor([r[2] for r in batch], device=device)
            index = torch.arange(len(batch), device=device)
            captured = {}

            def record(name, value):
                if name in captured:
                    raise RuntimeError("block called more than once")
                captured[name] = value[index, pos].detach().float().cpu()

            def pre(_module, args):
                record("keys", args[0])

            def post(_module, _args, result):
                record("states", result[0] if isinstance(result, tuple) else result)

            handles = []
            try:
                handles.append(block.mlp.down_proj.register_forward_pre_hook(pre))
                handles.append(block.register_forward_hook(post))
                forward(ids)
            finally:
                for h in handles:
                    h.remove()
            if set(captured) != {"keys", "states"}:
                raise RuntimeError("missing capture")
            for j, (i, _, _) in enumerate(batch):
                keys[i], states[i] = captured["keys"][j], captured["states"][j]
    return (torch.stack([keys[i] for i in range(len(rows))]).numpy(),
            torch.stack([states[i] for i in range(len(rows))]).numpy())
