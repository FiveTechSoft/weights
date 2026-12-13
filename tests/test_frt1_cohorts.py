from lab.probes.frt1_cohort import build_cohorts
from lab.probes.frt1_arithmetic import build_arithmetic_cohorts
import operator


def test_logic_cohorts():
    cohorts = build_cohorts()
    assert cohorts == build_cohorts()
    seen = set()
    for name, count in (("discovery",128),("donor_gate",100),("acceptance",200)):
        rows = cohorts[name]
        assert len(rows) == count
        assert sum(label for _, label in rows) == count // 2
        for expr, label in rows:
            assert expr not in seen
            seen.add(expr)
            translated = expr.replace("TRUE","True").replace("FALSE","False").replace("AND","and").replace("OR","or").replace("Xor","!=").replace("XOR","!=").replace("NOT","not")
            assert bool(eval(translated, {"__builtins__": {}}, {})) == label


def test_arithmetic_cohorts():
    cohorts = build_arithmetic_cohorts()
    assert cohorts == build_arithmetic_cohorts()
    seen = set()
    ops = {"+": operator.add, "-": operator.sub, "*": operator.mul}
    for name, count in (("preservation_discovery",128),("preservation_acceptance",200)):
        rows = cohorts[name]
        assert len(rows) == count
        assert sum(label for _, label in rows) == count // 2
        for expr, label in rows:
            a, op, b, _, c = expr.split()
            key = (a, op, b)
            assert key not in seen
            seen.add(key)
            assert (ops[op](int(a),int(b)) == int(c)) == label
