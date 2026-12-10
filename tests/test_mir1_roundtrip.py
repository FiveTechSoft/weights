import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from engine.mir1_roundtrip import read_patch, roundtrip
from engine.repair_patch import model_id
from engine.wsplpatch import sha256_file

NAME = "model.layers.0.mlp.down_proj.weight"


def fixture(tmp_path):
    base, target = tmp_path/"base",tmp_path/"target"
    for folder,vals in ((base,[1.,2.,3.,4.]),(target,[1.,5.,3.,-.5])):
        folder.mkdir()
        (folder/"config.json").write_text('{"model_type":"qwen2"}')
        save_file({NAME:torch.tensor(vals,dtype=torch.bfloat16).reshape(2,2)},
                  folder/"model.safetensors")
    p = dict(wpp_version="0.1",dependencies=[],
             base=dict(checkpoint_hash="sha256:"+sha256_file(base/"model.safetensors"),
                       format="safetensors"),
             edit=dict(type="sparse_delta",num_changed=2,
                       ops=[dict(op="set",tensor=NAME,indices=[1,3],values=[5.,-.5])]),
             inverse=dict(kind="exact",prior=[dict(tensor=NAME,indices=[1,3],values=[2.,4.])]),
             falsifier=dict(command="never execute this"))
    return base,target,p


def save_patch(tmp_path,p):
    path=tmp_path/"patch.json"
    path.write_text(json.dumps(p))
    return path,sha256_file(path)


def test_roundtrip_exact_and_no_source_write(tmp_path):
    base,target,p=fixture(tmp_path)
    path,digest=save_patch(tmp_path,p)
    before=(base/"model.safetensors").read_bytes()
    out=tmp_path/"result"
    r=roundtrip(base,path,out,payload_sha=digest,source_sha=model_id(base),
                target_sha=model_id(target),budget=2)
    assert r["exact_apply"] and r["exact_undo"] and not r["native_archive_used"]
    assert r["forward_coordinates"]==r["inverse_coordinates"]==2
    assert (out/"model"/"model.safetensors").read_bytes()==(target/"model.safetensors").read_bytes()
    assert (base/"model.safetensors").read_bytes()==before


@pytest.mark.parametrize("kind",["wrong-prior","rounded","protected","bad-index","wrong-target",
                                 "wrong-payload","wrong-base","dependency","budget","negative-zero",
                                 "duplicate-index","no-op","unknown-tensor"])
def test_rejected_import_leaves_no_output(tmp_path,kind):
    base,target,p=fixture(tmp_path)
    op=p["edit"]["ops"][0]
    prior=p["inverse"]["prior"][0]
    budget=2
    if kind=="wrong-prior":
        prior["values"][0]=9.
    elif kind=="rounded":
        op["values"][0]=.1
    elif kind=="protected":
        op["tensor"]=prior["tensor"]="model.embed_tokens.weight"
    elif kind=="bad-index":
        op["indices"]=prior["indices"]=[1,99]
    elif kind=="wrong-base":
        p["base"]["checkpoint_hash"]="sha256:"+"0"*64
    elif kind=="dependency":
        p["dependencies"]=["wpp:sha256:"+"0"*64]
    elif kind=="budget":
        budget=1
    elif kind=="negative-zero":
        op["values"][0]=-0.
    elif kind=="duplicate-index":
        op["indices"]=prior["indices"]=[1,1]
    elif kind=="no-op":
        op["values"][0]=prior["values"][0]
    elif kind=="unknown-tensor":
        op["tensor"]=prior["tensor"]="other.weight"
    path,digest=save_patch(tmp_path,p)
    before=model_id(base)
    out=tmp_path/"result"
    with pytest.raises(ValueError):
        roundtrip(base,path,out,payload_sha="0"*64 if kind=="wrong-payload" else digest,
                  source_sha=before,target_sha="f"*64 if kind=="wrong-target" else model_id(target),
                  budget=budget)
    assert not out.exists() and model_id(base)==before


def test_duplicate_json_key(tmp_path):
    path=tmp_path/"duplicate.json"
    raw=b'{"wpp_version":"0.1","wpp_version":"0.1"}'
    path.write_bytes(raw)
    with pytest.raises(ValueError,match="duplicate"):
        read_patch(path,hashlib.sha256(raw).hexdigest(),2)
