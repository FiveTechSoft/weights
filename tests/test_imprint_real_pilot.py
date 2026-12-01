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


def test_screen_progress_keeps_original_score_order(monkeypatch, tmp_path):
    ids = [[1,2], [3], [4,5], [6]]
    calls = []

    def fake_score(model, rows, batch_size, *, progress=None):
        assert rows == ids and batch_size == 2
        pred = [None]*len(rows)
        for ix in p.batches(rows,batch_size):
            top = [100+i for i in ix]
            calls.append(ix)
            for i,v in zip(ix,top):
                pred[i] = v
            progress(ix,top)
        return pred

    monkeypatch.setattr(p,"score",fake_score)
    report = {}
    phases = []
    result = p.screen_with_progress(None,ids,2,tmp_path,"donor",report,
                                    lambda phase=None: phases.append(phase))
    import json
    evidence = json.loads((tmp_path/"donor_screen.json").read_text())
    assert calls == [[0,2],[1,3]]
    assert result == [100,101,102,103]
    assert evidence["complete"] and evidence["predictions"] == result
    assert report["screen_progress"]["donor"]["completed"] == 4
    assert phases[0] == "screen_donor"


def test_interrupted_screen_saves_partial_not_selection(monkeypatch,tmp_path):
    def interrupted(model, rows, batch_size, *, progress=None):
        progress([1],[42])
        raise RuntimeError("interrupted")

    monkeypatch.setattr(p,"score",interrupted)
    with pytest.raises(RuntimeError,match="interrupted"):
        p.screen_with_progress(None,[[1],[2]],1,tmp_path,"recipient",{},
                               lambda phase=None: None)
    import json
    saved = json.loads((tmp_path/"recipient_screen.json").read_text())
    assert not saved["complete"] and saved["predictions"] == [None,42]
    assert saved["completed"] == 1


def test_original_batch_plan_preserves_exact_members_and_order():
    ids = [[1,2], [3], [4,5], [6], [7,8], [9], [10,11]]
    full = list(p.batches(ids,2))
    assert full == [[0,2],[4,6],[1,3],[5]]
    assert p.original_batches(ids,2,[6,1]) == [[4,6],[1,3]]
    with pytest.raises(ValueError):
        p.original_batches(ids,2,[1,1])


def test_sparse_online_replay_leaves_companions_untouched():
    from types import SimpleNamespace
    class Core(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])
            self.calls = []
        def forward(self,input_ids,use_cache=False):
            self.calls.append(input_ids.tolist())
            return SimpleNamespace(last_hidden_state=self.layers[0](
                torch.nn.functional.one_hot(input_ids,num_classes=16).float()))
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.model = Core()
            self.lm_head = torch.nn.Identity()
    model = Model()
    ids = [[1,2],[3,4],[5,6],[7,8],[9,10],[11,12]]
    base = p.score(model,ids,3)
    assert base == [2,4,6,8,10,12]
    model.model.calls.clear()
    plan = p.original_batches(ids,3,[2,0])
    fixed = p.score(model,ids,3,batch_plan=plan)
    assert fixed == [2,4,6,None,None,None]
    assert model.model.calls == [ids[:3]]
    # Deliberately reverse the order of target rows: target vector 0 belongs
    # to pool row 2; vector 1 to pool row 0. Row 1 must remain unaffected.
    desired = np.eye(16,dtype=np.float32)[[13,14]]
    edited = p.score(model,ids,3,batch_plan=plan,positions=[1]*len(ids),
                     targets={0:desired},target_rows=[2,0])
    assert edited == [14,4,13,None,None,None]
    assert p.score(model,ids,3,batch_plan=plan) == fixed
    assert not model.model.layers[0]._forward_hooks


def test_frozen_role_checks_refuse_changed_examples():
    rows = [{"labels":[1,2]}, {"labels":[3,4]}, {"labels":[5,6]}]
    sel = dict(targets=[0], preserve_anchor_rel=[1], preserve_target_rel=[2])
    p.verify_frozen_roles(rows,sel,[1,None,None],[9,4,6])
    with pytest.raises(RuntimeError,match="target eligibility"):
        p.verify_frozen_roles(rows,sel,[0,None,None],[9,4,6])
    with pytest.raises(RuntimeError,match="target eligibility"):
        p.verify_frozen_roles(rows,sel,[1,None,None],[2,4,6])
    with pytest.raises(RuntimeError,match="preservation eligibility"):
        p.verify_frozen_roles(rows,sel,[1,None,None],[9,4,0])


def test_frozen_archive_validates_identity_complete_screen_and_rows(monkeypatch,tmp_path):
    import json
    import hashlib
    import zipfile
    a,t = sorted(p.V2_ANCHOR_REL)[0], sorted(p.V2_TARGET_REL)[0]
    rows = [{"relation":a,"labels":[1,1]} for _ in range(650)]
    rows += [{"relation":t,"labels":[1,1]} for _ in range(120)]
    rows += [{"relation":"unknown","labels":[1,1]} for _ in range(18080-770)]
    pd = [1]*len(rows)
    pr = [1]*650+[0]*20+[1]*(len(rows)-670)
    sel = p.select(rows,pd,pr,protocol="v2")
    hashes = dict(donor_sha256="a"*64,recipient_sha256="b"*64)
    hist = dict(dataset_sha256=p.DATA_HASH,seed=p.SEED,protocol="v2",batch_size=16,
                status="INCONCLUSIVE",reason="RuntimeError: baseline changed after capture",
                arms={"base":{}},donor=p.DONOR,recipient=p.RECIPIENT,dataset=p.DATA,
                pool_accuracy={"donor":18080,"recipient":18060,"both":18060},**hashes)
    archive = tmp_path/"screen.zip"
    def build(complete=True):
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("report.json",json.dumps(hist))
            z.writestr("pool.json",json.dumps(dict(rows=rows,donor_top1=pd,recipient_top1=pr,selection=sel)))
            for name,pred in (("donor",pd),("recipient",pr)):
                z.writestr(name+"_screen.json",json.dumps(dict(complete=complete,total=len(rows),
                            completed=len(rows),predictions=pred)))
        monkeypatch.setattr(p,"FROZEN_ZIP_SHA",hashlib.sha256(archive.read_bytes()).hexdigest())
    build()
    assert p.frozen_selection(archive,rows,hashes,16)==(pd,pr,sel,hist["pool_accuracy"])
    with pytest.raises(ValueError,match="provenance"):
        p.frozen_selection(archive,rows,dict(donor_sha256="c"*64),16)
    changed = rows.copy()
    changed[0] = {"relation":a,"labels":[2,1]}
    with pytest.raises(ValueError,match="regenerated pool"):
        p.frozen_selection(archive,changed,hashes,16)
    with pytest.raises(ValueError,match="provenance"):
        p.frozen_selection(archive,rows,hashes,8)
    build(complete=False)
    with pytest.raises(ValueError,match="incomplete"):
        p.frozen_selection(archive,rows,hashes,16)
    monkeypatch.setattr(p,"FROZEN_ZIP_SHA","0"*64)
    with pytest.raises(ValueError,match="hash mismatch"):
        p.frozen_selection(archive,rows,hashes,16)
