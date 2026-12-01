"""C2W B1 algebra and query-only virtual edit tests (random tiny model)."""
import numpy as np
import pytest
import torch

from lab.probes.pretrained_edits import context_to_weights_b1 as b
from lab.probes.pretrained_edits import context_to_weights as m


def test_dual_matches_primal_regularized_solution():
    rng=np.random.default_rng(42)
    K=rng.normal(size=(5,12))
    B=rng.normal(size=(8,12))
    R=rng.normal(size=(5,4))
    F,info=b.dual_map(K,B)
    D=R.T@F
    expected=np.linalg.solve(K.T@K+2*B.T@B+info["mu"]*np.eye(12),K.T@R).T
    assert np.allclose(D,expected,rtol=1e-10,atol=1e-10)
    stats=b.fit_stats(F,R,K,B)
    assert stats["delta_frobenius"]==pytest.approx(np.linalg.norm(D))
    assert stats["relative_fit_error"]==pytest.approx(np.linalg.norm(K@D.T-R)/np.linalg.norm(R))
    assert stats["background_rms"]==pytest.approx(np.linalg.norm(B@D.T)/np.sqrt(len(B)))


def test_virtual_all_token_patch_matches_real_toy_weight_update():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.manual_seed(7)
    cfg=Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,
                    num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
                    max_position_embeddings=64,attention_dropout=0.)
    cfg._attn_implementation="eager"
    model=Qwen2ForCausalLM(cfg).eval()
    ids=[1,4,9,13,11,8,7]
    before=m.state_hash(model)
    base,keys=b.key_capture(model,ids,layer=1)
    assert keys.shape==(7,64)
    F=torch.randn(5,64)*.02
    R=torch.randn(5,32)*.02
    virtual=b.virtual_score(model,ids,F,R,.5,layer=1)
    assert m.state_hash(model)==before
    weight=model.model.layers[1].mlp.down_proj.weight
    orig=weight.detach().clone()
    try:
        with torch.no_grad():
            weight.add_(.5*(R.T@F))
        actual=m.direct(model,ids)
        assert torch.allclose(virtual,actual,atol=m.ATOL,rtol=m.RTOL)
    finally:
        with torch.no_grad():
            weight.copy_(orig)
    assert m.state_hash(model)==before
    assert torch.equal(m.direct(model,ids),base)


def test_policy_selection_rejects_preservation_failure():
    def stats(retained,facts,hits):
        return dict(preserve=dict(retained=retained,baseline_hits=20),
                    development=dict(facts=facts,hits=hits))
    policies={"0.25":stats(19,5,12),"0.5":stats(20,5,12),"1.0":stats(18,10,20)}
    assert b.select_policy(policies)==.25
    policies["0.5"]=stats(20,6,13)
    assert b.select_policy(policies)==.5
    assert b.select_policy({k:stats(18,10,20) for k in policies}) is None


def test_reject_invalid_dual_inputs():
    with pytest.raises(ValueError):
        b.dual_map(np.zeros((3,4)),np.ones((2,4)))
    with pytest.raises(ValueError):
        b.dual_map(np.ones((3,4)),np.ones((2,5)))
