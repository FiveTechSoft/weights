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
    "FUNCTION Main()\n SET ALTERNATE TO x\nRETURN NIL\n",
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


def test_loop_inside_for_increments():
    # Regression from the 50-program oracle run (2027-01-02): LOOP
    # inside FOR must not skip the increment (it hung forever).
    src = """FUNCTION Main()
       LOCAL i, s := 0
       FOR i := 1 TO 10
          IF i % 2 == 0
             LOOP
          ENDIF
          s += i
       NEXT
       ? s
    RETURN NIL
    """
    rust, _ = transpile(src, W)
    assert "step_v);\n            continue;" in rust


def test_harbour_core_surface():
    # Constructs found in harbour/core tests: star/NOTE comments,
    # #include/#define, prefix ++, !, DO proc WITH, IF() alias,
    # multi-dim index, line continuation.
    src = """#include "hbclass.ch"
    #define LIMIT 3
    * star comment
    NOTE old comment
    PROCEDURE Main()
       LOCAL x := 0, a := {{1, 2}, {3, 4}}
       ++x
       ? !.F., a[2, 1], IF(x == 1, "si", "no"), ;
          LIMIT
       DO Helper WITH x
       RETURN
    FUNCTION Helper(n)
       ? n * 10
    RETURN NIL
    """
    rust, _ = transpile(src, W)
    assert "f_helper" in rust


def test_codeblock_switch_and_preprocessor():
    src = """#define DOBLE(x) ((x) * 2)
    #ifdef __HARBOUR__
    FUNCTION Main()
       LOCAL b := {|x| x + 1}
       SWITCH DOBLE(2)
       CASE 4
          ? Eval(b, 41)
       OTHERWISE
          ? "no"
       ENDSWITCH
    RETURN NIL
    #endif
    """
    rust, _ = transpile(src, W)
    assert "eval_code" in rust


def test_iif_is_lazy():
    src = """FUNCTION Main()
       ? F(5)
    RETURN NIL
    FUNCTION F(a)
    RETURN IIF(a < 2, 1, a * F(a - 1))
    """
    rust, _ = transpile(src, W)
    assert "if truthy" in rust
