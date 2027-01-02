"""Harbour -> Rust transpiler with WSPLang weight dispatch."""
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
from harbour_transpiler import (
    LIVED,
    AbstainError,
    RuleWeights,
    correct_template,
    node_kind,
    parse_program,
    transpile,
    walk_program,
)

W = RuleWeights.learn(LIVED)


def test_dispatch_sealed_combinations():
    src = """FUNCTION Main()
       LOCAL a := {3, 1, 2}, i, s := 0
       ASort(a)
       FOR i := 1 TO Len(a)
          s += a[i] * i
       NEXT
       ? s, IIF(s > 10, "grande", "pequeno")
    RETURN NIL
    """
    rust, disp = transpile(src, W)
    assert all(t == c for _, t, c in disp)
    assert "fn f_main" in rust and "qout" in rust


def test_shuffled_and_constant_controls_collapse():
    src = LIVED[3]
    for weights in (W.shuffled(), W.constant()):
        ok = tot = 0
        for node, ctx in walk_program(parse_program(src)):
            tot += 1
            try:
                tpl, _ = weights.dispatch(node, ctx)
                ok += tpl == correct_template(node_kind(node))
            except AbstainError:
                pass
        assert ok / tot <= 0.30


@pytest.mark.parametrize("src", [
    "CLASS Foo\n DATA x\nENDCLASS\n",
    "FUNCTION Main()\n USE clientes\nRETURN NIL\n",
    'FUNCTION Main()\n LOCAL c := "x"\n ? &c\nRETURN NIL\n',
    "FUNCTION Main()\n LOCAL b := {|| 1}\n ? b\nRETURN NIL\n",
])
def test_abstains_on_unsupported(src):
    with pytest.raises(AbstainError):
        transpile(src, W)


def test_patch_and_rollback_byte_exact():
    before = W.sha()
    patched, delta = W.patch_rule("qout:1", "tpl:qout:2")
    assert patched.sha() != before
    rolled = RuleWeights(W.kinds, W.templates, patched.W - delta)
    assert rolled.sha() == before
    with pytest.raises(AbstainError):
        transpile("FUNCTION Main()\n ? 1\nRETURN NIL\n", patched)


def test_determinism():
    src = LIVED[0]
    assert transpile(src, W)[0] == transpile(src, W)[0]


@pytest.mark.skipif(not os.path.exists(
    os.path.expanduser("~/.cargo/bin/rustc")), reason="no rustc")
def test_emitted_rust_compiles_and_runs(tmp_path):
    src = """FUNCTION Main()
       ? Fib(10)
    RETURN NIL
    FUNCTION Fib(n)
       IF n < 2
          RETURN n
       ENDIF
    RETURN Fib(n - 1) + Fib(n - 2)
    """
    rust, _ = transpile(src, W)
    rs = tmp_path / "fib.rs"
    exe = tmp_path / "fib"
    rs.write_text(rust)
    rustc = os.path.expanduser("~/.cargo/bin/rustc")
    subprocess.run([rustc, "-O", "-o", str(exe), str(rs)],
                   check=True, capture_output=True, timeout=120)
    out = subprocess.run([str(exe)], check=False, capture_output=True, timeout=30)
    assert out.stdout == b"55\n"
