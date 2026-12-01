import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import torch

from engine.mir1_export import floats, check_summary, verified_archive
from engine.wsplpatch import sha256_file


@pytest.mark.parametrize("kind,dtype",[("BF16",torch.bfloat16),("F16",torch.float16),("F32",torch.float32)])
def test_numeric_roundtrip(kind,dtype):
    x=torch.tensor([0.,1.5,-.0625,16.],dtype=dtype)
    raw=x.view(torch.uint8).reshape(len(x),x.element_size()).numpy()
    assert floats(raw,kind)==[0.,1.5,-.0625,16.]


@pytest.mark.parametrize("value",[float("inf"),float("nan"),-0.])
def test_bad_values(value):
    raw=torch.tensor([value],dtype=torch.bfloat16).view(torch.uint8).reshape(1,2).numpy()
    with pytest.raises(ValueError):
        floats(raw,"BF16")


def summary():
    n={"repair-a:heldout":32,"repair-b:heldout":32,"neral:heldout":30,
       "neral:familiar":120,"repair-d:heldout":32,"sorel:heldout":18,"sorel:familiar":36}
    scores={g:{a:dict(total=t,correct=t if a=="candidate" else 0,
                       accuracy=1. if a=="candidate" else 0.)
               for a in ("base","candidate","placebo","ablated")} for g,t in n.items()}
    return dict(passed=True,final_scores=scores,final_gates=dict.fromkeys(n,True),
                stage_retention=dict.fromkeys(n,True),preservation_before=dict(total=512,correct=121),
                preservation_after=dict(total=512,correct=116),preservation_loss=5/512)


def test_summary_recomputes_gate():
    s=summary()
    assert check_summary(s)
    s["preservation_after"]["correct"]=100
    s["preservation_loss"]=21/512
    assert not check_summary(s)
    s=summary()
    s["final_scores"]["neral:heldout"]["candidate"]["correct"]=29
    assert not check_summary(s)


def test_zip_rejects_bad_hash_and_member(tmp_path):
    p=tmp_path/"a.zip"
    with zipfile.ZipFile(p,"w") as z:
        z.writestr("report.json","{}")
    with verified_archive(p,sha256_file(p)) as root:
        assert (root/"report.json").read_text()=="{}"
    with pytest.raises(ValueError,match="SHA256"):
        with verified_archive(p,"0"*64):
            pass
    with zipfile.ZipFile(p,"w") as z:
        z.writestr("../bad","bad")
    with pytest.raises(ValueError,match="member"):
        with verified_archive(p,sha256_file(p)):
            pass
