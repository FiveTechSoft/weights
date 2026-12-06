import pytest

from engine.ple_alias import audit_aliases, protection_partition, require_eligible


PARAMS = dict(vocab_size=100,eos=0,multipliers=[3,5,7],
              head_sizes=[101]*16,head_offsets=[101*i for i in range(16)])


def test_shared_and_exclusive():
    rows = audit_aliases([dict(id="target",tokens=[1,2,3]),
                          dict(id="protected",tokens=[1,2,4])],**PARAMS)
    part = protection_partition(rows,["target"],["protected"])
    assert len(part["shared"])==32
    assert len(part["eligible"])==16
    assert len(part["protected_only"])==16
    assert require_eligible(rows,["target"],["protected"],part["eligible"])==part["eligible"]
    for bad in ([part["shared"][0]], [part["eligible"][0]]*2, [-1]):
        with pytest.raises(ValueError):
            require_eligible(rows,["target"],["protected"],bad)


def test_collision_and_partition_veto():
    params = dict(PARAMS,head_sizes=[1]*16,head_offsets=list(range(16)))
    rows = audit_aliases([dict(id="target",tokens=[1,2]),dict(id="protected",tokens=[3])],**params)
    part = protection_partition(rows,["target"],["protected"])
    assert len(part["shared"])==len(part["collisions"])==16
    assert not part["eligible"]
    with pytest.raises(ValueError,match="partition"):
        protection_partition(rows,["target"],[])


def test_target_only_collision():
    rows = {0:[("t",0,0,(1,0)),("t",1,0,(2,1))],
            1:[("p",0,0,(3,0))]}
    assert protection_partition(rows,["t"],["p"])["collision_only"]==[0]


def test_native_mismatch_and_duplicate_rejected():
    with pytest.raises(ValueError,match="disagree"):
        audit_aliases([dict(id="t",tokens=[1],rows=[[0]*16])],**PARAMS)
    with pytest.raises(ValueError,match="duplicate"):
        audit_aliases([dict(id="t",tokens=[1]),dict(id="t",tokens=[2])],**PARAMS)
