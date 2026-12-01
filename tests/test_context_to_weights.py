"""C2W A1/A2 software gates; no pretrained model weights downloaded."""
from collections import Counter

import pytest
import torch

from lab.probes.pretrained_edits import context_to_weights as m


class CharTokenizer:
    """Boundary-stable fixture stub; real tokenizer preflight is separate."""
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        # Treat space-prefixed color labels as one token, independently of position.
        result=[]
        while text:
            label=next((c for c in m.COLORS if text.startswith(" "+c)
                        and (len(text)==len(c)+1 or not text[len(c)+1].isalpha())),None)
            if label:
                result.append(1000+m.COLORS.index(label))
                text=text[len(label)+1:]
            else:
                result.append(ord(text[0]))
                text=text[1:]
        return result


class WordTokenizer:
    """Toy stable whitespace tokenizer with equal length prefixes."""
    def __init__(self):
        self.vocab={}
    def encode(self,text,add_special_tokens=False):
        assert not add_special_tokens
        return [self.vocab.setdefault(w,len(self.vocab)+1) for w in text.split()]


def test_balanced_fixed_fixture_and_disjoint_templates():
    a,b=Counter(x[1] for x in m.FACTS),Counter(x[2] for x in m.FACTS)
    assert a==b=={x:2 for x in m.COLORS}
    assert all(x!=y for _,x,y in m.FACTS)
    rows=m.fixture(WordTokenizer())
    assert len(rows)==120
    assert sum(r["template"] in m.SCORED for r in rows)==60
    assert sum(r["template"] in m.LEARNING for r in rows)==20
    assert sum(r["template"].startswith("H") for r in rows)==40
    assert all(r["unrelated_entity"]!=r["entity"] for r in rows)
    assert all(r["inputs"][a]==r["prefix_ids"][a]+r["suffix_ids"]
               for r in rows for a in m.ARMS)
    assert m.sha(rows)==m.sha(m.fixture(WordTokenizer()))


def test_reject_boundary_or_label_mismatch():
    with pytest.raises(ValueError):
        m.fixture(CharTokenizer())


def test_rank_uses_full_vocab_and_greedy_tie_break():
    x=torch.tensor([1.,2.,3.,3.])
    assert m.metrics(x,1)["rank"]==3
    assert m.metrics(x,2)["correct"]
    assert m.metrics(x,3)["rank"]==1 and not m.metrics(x,3)["correct"]


def test_acquisition_gate_is_fact_level_and_requires_switching():
    rows=[]
    def metric(correct):
        return dict(correct=correct,rank=1 if correct else 5)
    for e,_,_ in m.FACTS:
        for t in m.SCORED:
            arms={a:{w:metric(a==w) for w in ("A","B")} for a in m.ARMS}
            rows.append(dict(id=f"{e}-{t}",arms=arms,bare_repeat_exact=True))
    assert m.summarize_acquisition(rows)["supported"]
    for row in rows:
        row["arms"]["B"]["B"]=metric(False)
    assert not m.summarize_acquisition(rows)["supported"]


def tiny_model():
    transformers=pytest.importorskip("transformers")
    torch.manual_seed(7)
    cfg=transformers.Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,
        num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
        max_position_embeddings=64,attention_dropout=0.)
    cfg._attn_implementation="eager"
    return transformers.Qwen2ForCausalLM(cfg).eval()


def test_tiny_qwen_cache_replay_gqa_and_immutability(tmp_path):
    model=tiny_model()
    before=m.state_hash(model)
    prefix,suffix=[1,4,9,13],[11,8,7]
    cache=m.prefill(model,prefix)
    native=m.cache_tensors(cache,model.config,len(prefix))
    assert len(native)==6
    assert tuple(native["layer.0.K"].shape)==(1,2,4,8)
    old={k:m.tensor_sha(v) for k,v in native.items()}
    direct,states=m.capture_direct(model,prefix+suffix)
    assert len(states)==9
    replay=m.continue_prefix(model,cache,suffix,len(prefix))
    assert m.compare_logits(direct,replay)["passed"]
    assert torch.equal(replay,m.continue_prefix(model,cache,suffix,len(prefix)))
    assert old=={k:m.tensor_sha(v) for k,v in m.cache_tensors(cache,model.config,4).items()}
    assert m.state_hash(model)==before
    archived=m.archive_capture(tmp_path/"capture.safetensors",{**native,**states})
    from safetensors.torch import load_file
    restored=load_file(str(tmp_path/"capture.safetensors"))
    assert all(m.tensor_sha(v)==archived["tensors"][k]["sha256"] for k,v in restored.items())
    with pytest.raises(ValueError):
        m.continue_prefix(model,cache,suffix,len(prefix)+1)
    with pytest.raises(ValueError):
        m.continue_prefix(model,cache,[],len(prefix))


def test_replay_comparison_rejects_different_greedy():
    x=torch.tensor([1.,1.+1e-6])
    assert not m.compare_logits(x,x.flip(0))["passed"]


def test_unrelated_fallback_for_unique_token_length():
    class UnequalNameTokenizer(WordTokenizer):
        def encode(self, text, add_special_tokens=False):
            return super().encode(text.replace("Javtorek", "Jav to rek"), add_special_tokens)
    rows=m.fixture(UnequalNameTokenizer())
    jav=[r for r in rows if r["entity"]=="Javtorek"]
    assert len(jav)==12
    assert all(r["unrelated_source"]=="extra" and r["unrelated_entity"]=="Object A A" for r in jav)
    for r in rows:
        assert r["unrelated_value"] not in (r["expected_A"],r["expected_B"])
        assert len({len(r["prefix_ids"][a]) for a in ("A","B","neutral","unrelated")})==1


def test_fallback_pool_covers_all_small_word_lengths():
    names=list(m.unrelated_names())
    assert len(names)==6*4*32
    assert {len(x.split()) for x in names}==set(range(1,33))
    assert not set(names)&{f[0] for f in m.FACTS}
