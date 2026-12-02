import pytest

from engine.measured_vessel_policy import vessel_cap


def test_select_only_measured_beneficial_dose():
    base = [[0,0],[0,0]]
    def c(d,accuracy,logits,drop=0,delta=0):
        return dict(dose=d,objective_accuracy=accuracy,logits=logits,
                    preserve_drop=drop,max_layer_relative_delta=delta)
    rows = [c(0,.5,base),c(.1,.7,[[.1,0],[0,0]],delta=.01),
            c(.2,.8,[[0,0],[3,0]],delta=.02),c(.3,.9,base,drop=.03),
            c(.4,.99,base,delta=.2),c(.5,.7,base)]
    r = vessel_cap(base,rows,.05,.05)
    assert r["selected"]["dose"] == .1
    assert [a["eligible"] for a in r["candidates"]] == [True,True,False,False,False,True]
    assert vessel_cap(base,rows[:1],.05,.05)["selected"] is None
    with pytest.raises(ValueError):
        vessel_cap(base,rows[1:],.05,.05)
