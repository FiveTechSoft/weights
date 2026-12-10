import pytest

from engine.moe_inventory import inventory


def fixture():
    cfg = dict(text_config=dict(model_type="qwen4_exp_text",num_hidden_layers=2,
                                num_experts=4,num_experts_per_tok=2,hidden_size=8,
                                moe_intermediate_size=3))
    wm, headers = {}, {}
    for layer in range(2):
        shard = f"model-{layer}.safetensors"
        headers[shard] = {}
        for proj,shape in (("down_proj",[4,8,3]),("gate_up_proj",[4,6,8])):
            name = f"model.language_model.layers.{layer}.mlp.experts.{proj}"
            wm[name] = shard
            headers[shard][name] = dict(shape=shape,dtype="BF16")
    return cfg,wm,headers


def test_inventory():
    cfg,wm,headers = fixture()
    report = inventory(cfg,wm,headers)
    assert report["expert_slots"] == 8
    assert report["total_bank_bytes"] == 8*(8*3+6*8)*2
    assert report["banks"][0]["expert_shape"] == [8,3]
    assert not report["weights_loaded"] and not report["behavior_certified"]


def test_missing_bank():
    cfg,wm,headers = fixture()
    wm.pop(next(iter(wm)))
    with pytest.raises(ValueError,match="incomplete"):
        inventory(cfg,wm,headers)


def test_wrong_axes_or_dtype():
    cfg,wm,headers = fixture()
    info = headers[next(iter(headers))][next(iter(wm))]
    info["shape"] = [4,3,8]
    with pytest.raises(ValueError,match="unsupported"):
        inventory(cfg,wm,headers)
    info.update(shape=[4,8,3],dtype="U8")
    with pytest.raises(ValueError,match="unsupported"):
        inventory(cfg,wm,headers)


def test_invalid_topk():
    cfg,wm,headers = fixture()
    cfg["text_config"]["num_experts_per_tok"] = 5
    with pytest.raises(ValueError,match="top-k"):
        inventory(cfg,wm,headers)
