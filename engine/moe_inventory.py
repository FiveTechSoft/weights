"""Read-only inventory of stacked Hugging Face expert projection banks.

No weights are loaded. Shape recognition does not certify editability or
routing semantics; unsupported layouts fail closed.
"""
import math
import re

BANK = re.compile(r"(model\.(?:language_model\.)?layers)\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)")
FLOATS = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}


def inventory(config, weight_map, headers):
    cfg = config.get("text_config", config)
    fields = ("num_hidden_layers", "num_experts", "num_experts_per_tok",
              "hidden_size", "moe_intermediate_size")
    if any(type(cfg.get(k)) is not int or cfg[k] <= 0 for k in fields):
        raise ValueError("missing or invalid MoE dimensions")
    layers, experts, topk, hidden, inner = (cfg[k] for k in fields)
    if topk > experts:
        raise ValueError("invalid top-k")
    banks = {}
    prefixes = set()
    for name, shard in sorted(weight_map.items()):
        match = BANK.fullmatch(name)
        if not match:
            continue
        prefix, layer_text, projection = match.groups()
        layer = int(layer_text)
        prefixes.add(prefix)
        if layer >= layers or (layer, projection) in banks:
            raise ValueError("invalid or duplicate expert bank")
        if shard not in headers or name not in headers[shard]:
            raise ValueError(f"missing header: {name}")
        info = headers[shard][name]
        shape, dtype = info["shape"], info["dtype"]
        expected = [experts, hidden, inner] if projection == "down_proj" else [experts, 2*inner, hidden]
        if list(shape) != expected or dtype not in FLOATS:
            raise ValueError(f"unsupported expert layout: {name}: {shape}, {dtype}")
        banks[layer, projection] = dict(name=name, shard=shard, layer=layer,
                                        projection=projection, shape=expected, dtype=dtype,
                                        expert_shape=expected[1:],
                                        expert_bytes=math.prod(expected[1:])*FLOATS[dtype],
                                        bank_bytes=math.prod(expected)*FLOATS[dtype])
    expected_keys = {(l,p) for l in range(layers) for p in ("gate_up_proj","down_proj")}
    if set(banks) != expected_keys or len(prefixes)!=1:
        raise ValueError("incomplete or inconsistent packed expert inventory")
    return dict(model_type=cfg.get("model_type"), num_layers=layers, num_experts=experts,
                top_k=topk, hidden_size=hidden, intermediate_size=inner,
                tensor_prefix=next(iter(prefixes)), expert_slots=layers*experts,
                total_bank_bytes=sum(x["bank_bytes"] for x in banks.values()),
                banks=[banks[k] for k in sorted(banks)], weights_loaded=False,
                behavior_certified=False)
