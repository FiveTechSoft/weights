"""Software-only checks: tiny randomly initialized models, no transfer claim."""
import re
import numpy as np
import pytest
import torch

from lab.probes.pretrained_edits import imprint_real_pilot as p
from engine.imprint_capture import capture_layer
from engine.imprint_trajectory import apply_trajectory, restore_trajectory


class ToyTokenizer:
    def __init__(self):
        self.vocab = {}

    def encode(self, text, add_special_tokens=False):
        return self(text, add_special_tokens=add_special_tokens)["input_ids"]

    def __call__(self, text, **kwargs):
        matches = list(re.finditer(r"\S+", text))
        return {"input_ids": [self.vocab.setdefault(m.group(), len(self.vocab))
                              for m in matches],
                "offset_mapping": [m.span() for m in matches]}


def test_preparation_deduplicates_subject_and_requires_single_token():
    def row(i, subject, answer, prompt="The {} is"):
        return dict(case_id=i, requested_rewrite=dict(subject=subject, prompt=prompt,
                    relation_id="r", target_true={"str": answer}), paraphrase_prompts=[])
    rows = p.prepare([row(1, "Alice", "blue"), row(2, "ALICE", "red"),
                      row(3, "Bob", "two words"), row(4, "Eve", "blue", "{} is"),
                      row(5, "Dan", "green")], (ToyTokenizer(), ToyTokenizer()))
    assert len(rows) == 2
    assert {r["subject"].casefold() for r in rows} == {"alice", "dan"}
    assert all(r["inputs"][0][1] == 1 for r in rows)


def test_disjoint_fixed_selection():
    rels = sorted(["a", "b", "c"], key=lambda r: (p.digest(r), r))
    rows = [{"relation": rels[0], "labels": [1, 1]} for _ in range(650)]
    rows += [{"relation": rels[-1], "labels": [1, 1]} for _ in range(120)]
    pd = [1]*770
    pr = [1]*650 + [0]*20 + [1]*100
    chosen = p.select(rows, pd, pr)
    assert {k: len(v) for k,v in chosen.items()} == dict(anchors=300, alignment_holdout=50,
                    background=200, preserve_anchor_rel=100, targets=20, preserve_target_rel=100)
    ix = [i for v in chosen.values() for i in v]
    assert len(set(ix)) == len(ix)
    assert all(rows[i]["relation"] == rels[-1] for i in chosen["targets"])


def test_pilot_gate_needs_controls_and_paraphrases():
    def arm(n, paras):
        return dict(targets={"hits": n}, preserve_anchor_rel={"hits": 100},
                    preserve_target_rel={"hits": 95},
                    paraphrases={"hits": sum(paras), "total": len(paras), "correct": paras})
    before = [True]*2+[False]*10
    after = [True]*4+[False]*8
    s = dict(base=arm(0, before), candidate=arm(6, after), shuffled=arm(2, before),
             recipient_only=arm(2, before), random=arm(2, before))
    assert p.gate(s, [1.0, .995])
    assert not p.gate(s, [1.02])
    s["candidate"]["paraphrases"]["correct"][0] = False
    assert not p.gate(s, [1.])


@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_real_architecture_capture_score_and_restore(family, tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
    config, model_cls = ((LlamaConfig, LlamaForCausalLM) if family == "llama"
                         else (Qwen2Config, Qwen2ForCausalLM))
    torch.manual_seed(7)
    model = model_cls(config(vocab_size=48, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                            max_position_embeddings=64, tie_word_embeddings=False)).eval()
    rows = [([1, 3, 5, 6], 1), ([1, 4, 7], 1), ([1, 8, 9, 10], 2)]
    ids = [r[0] for r in rows]
    pos = [r[1] for r in rows]
    layers = [0, 1]
    states, bg = p.capture_many(model, rows, layers, 2, keys=True)
    for l in layers:
        k, h = capture_layer(lambda i: model.model(input_ids=i, use_cache=False),
                             model.model.layers[l], rows, batch_size=2)
        np.testing.assert_allclose(k, bg[l], atol=1e-6)
        np.testing.assert_allclose(h, states[l], atol=1e-6)
    base = p.score(model, ids, 2)
    assert base == p.score(model, ids, 2, positions=pos, targets=states)
    before = p.state_hash(model)
    weights = {l: model.model.layers[l].mlp.down_proj.weight for l in layers}
    target = {l: states[l] + .1 for l in layers}
    def capture(l):
        return capture_layer(lambda i: model.model(input_ids=i, use_cache=False),
                             model.model.layers[l], rows, batch_size=2)
    originals, report = apply_trajectory(weights, target, bg, capture)
    assert len(report) == 2
    assert p.state_hash(model) != before
    model.save_pretrained(tmp_path)
    reloaded = model_cls.from_pretrained(tmp_path).eval()
    assert p.state_hash(reloaded) == p.state_hash(model)
    restore_trajectory(weights, originals)
    assert p.state_hash(model) == before
    assert p.score(model, ids, 2) == base
    assert not any(b._forward_hooks or b.mlp.down_proj._forward_pre_hooks for b in model.model.layers)


def test_v2_freezes_partition_and_does_not_reduce_sample_sizes():
    assert not p.V2_ANCHOR_REL & p.V2_TARGET_REL
    assert len(p.V2_ANCHOR_REL) == 22
    assert len(p.V2_TARGET_REL) == 12
    a, t = sorted(p.V2_ANCHOR_REL)[0], sorted(p.V2_TARGET_REL)[0]
    rows = [{"relation": a, "labels": [1, 1]} for _ in range(650)]
    rows += [{"relation": t, "labels": [1, 1]} for _ in range(120)]
    rows += [{"relation": "unknown", "labels": [1, 1]} for _ in range(1000)]
    pd = [1]*len(rows)
    pr = [1]*650 + [0]*20 + [1]*1100
    chosen = p.select(rows, pd, pr, protocol="v2")
    assert {k: len(v) for k,v in chosen.items()} == dict(anchors=300, alignment_holdout=50,
                    background=200, preserve_anchor_rel=100, targets=20, preserve_target_rel=100)
    ix = [i for v in chosen.values() for i in v]
    assert len(set(ix)) == len(ix) and max(ix) < 770
    insufficient = p.select(rows[:238]+rows[650:770], pd[:238]+pd[650:770],
                            pr[:238]+pr[650:770], protocol="v2")
    assert len(insufficient["anchors"]) == 238 and not insufficient["alignment_holdout"]


def test_v2_pool_expansion_preserves_order():
    raw = [dict(case_id=i, requested_rewrite=dict(subject=f"person{i}", prompt="The {} is",
                  relation_id="P136", target_true={"str": "blue"})) for i in range(10)]
    limited = p.prepare(raw, (ToyTokenizer(), ToyTokenizer()), max_rows=3)
    expanded = p.prepare(raw, (ToyTokenizer(), ToyTokenizer()), max_rows=None)
    assert len(expanded) == 10 and expanded[:3] == limited
