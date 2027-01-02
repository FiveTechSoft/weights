#!/usr/bin/env python3
import glob, json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "work", "engine"))
from harbour_transpiler import (LIVED, AbstainError, RuleWeights,
                                correct_template, node_kind, parse_program,
                                transpile, walk_program)
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
HBC = os.path.expanduser("~/workspace/harbourrust-push/target/release/hbc")
W = RuleWeights.learn(LIVED)
gen = os.path.join(here, "gen"); os.makedirs(gen, exist_ok=True)
res = {"programs": {}, "controls": {}, "abstain": {}}

def tokens(b):
    out = []
    for t in b.decode(errors="replace").split():
        try: out.append(repr(float(t)))
        except ValueError: out.append(t)
    return out

for prg in sorted(glob.glob(os.path.join(here, "programs", "*.prg"))):
    name = os.path.basename(prg)[:-4]
    src = open(prg).read()
    e = {}
    # input: compile Harbour with hbc, run
    hb_exe = os.path.join(gen, name + "_hb")
    c = subprocess.run([HBC, prg, hb_exe, "--target=linux"],
                       capture_output=True, text=True, timeout=60)
    e["hbc_ok"] = c.returncode == 0
    if not e["hbc_ok"]:
        e["stage"] = "hbc"; e["err"] = (c.stdout + c.stderr)[-500:]
        res["programs"][name] = e; print(name, e); continue
    r = subprocess.run([hb_exe], capture_output=True, timeout=30)
    e["hb_stdout"] = r.stdout.decode(errors="replace")
    # output: transpile, compile Rust, run
    try:
        rust, disp = transpile(src, W)
        rust2, _ = transpile(src, W)
        e["deterministic"] = rust == rust2
        e["dispatch_ok"] = sum(t == cc for _, t, cc in disp)
        e["dispatch_total"] = len(disp)
        e["rust_bytes"] = len(rust.encode())
        rs = os.path.join(gen, name + ".rs"); exe = os.path.join(gen, name + "_rs")
        open(rs, "w").write(rust)
        c2 = subprocess.run(["rustc", "-O", "-o", exe, rs],
                            capture_output=True, text=True, timeout=120)
        e["rustc_ok"] = c2.returncode == 0
        if not e["rustc_ok"]:
            e["stage"] = "rustc"; e["err"] = c2.stderr[-500:]
        else:
            r2 = subprocess.run([exe], capture_output=True, timeout=30)
            e["rs_stdout"] = r2.stdout.decode(errors="replace")
            e["tokens_equal"] = tokens(r.stdout) == tokens(r2.stdout)
            e["stage"] = "ok" if e["tokens_equal"] else "mismatch"
    except Exception as ex:
        e["stage"] = "transpile"; e["err"] = f"{type(ex).__name__}: {ex}"
    res["programs"][name] = e
    print(name, e.get("stage"), e.get("hb_stdout", "").split(),
          e.get("rs_stdout", "").split() if "rs_stdout" in e else e.get("err", "")[:200])

srcs = [open(p).read() for p in sorted(glob.glob(os.path.join(here, "programs", "*.prg")))]
def acc(weights):
    ok = tot = 0
    for src in srcs:
        for node, ctx in walk_program(parse_program(src)):
            tot += 1
            try:
                tpl, _ = weights.dispatch(node, ctx)
                ok += tpl == correct_template(node_kind(node))
            except AbstainError:
                pass
    return ok / tot if tot else 0.0, tot
res["controls"]["dispatch_accuracy"], res["controls"]["nodes"] = acc(W)
res["controls"]["shuffled_accuracy"] = acc(W.shuffled())[0]
res["controls"]["constant_accuracy"] = acc(W.constant())[0]
res["controls"]["weight_int8_bytes"] = W.int8_bytes()
res["controls"]["rule_table_bytes"] = sum(len(k) + len(t) + 2
                                          for k, t in zip(W.kinds, W.templates))
for name, src in {
    "class": "CLASS Foo\n DATA x\nENDCLASS\n",
    "dbf": 'FUNCTION Main()\n USE clientes\nRETURN NIL\n',
    "macro": 'FUNCTION Main()\n LOCAL c := "x"\n ? &c\nRETURN NIL\n',
    "codeblock": "FUNCTION Main()\n LOCAL b := {|| 1}\n ? b\nRETURN NIL\n",
}.items():
    try:
        transpile(src, W); res["abstain"][name] = False
    except AbstainError:
        res["abstain"][name] = True

ok = sum(1 for e in res["programs"].values() if e.get("stage") == "ok")
res["summary"] = {"total": len(res["programs"]), "ok": ok,
                  "positive": ok == 50 and res["controls"]["dispatch_accuracy"] >= 0.99
                  and res["controls"]["shuffled_accuracy"] <= 0.30
                  and all(res["abstain"].values())}
json.dump(res, open(os.path.join(here, "results.json"), "w"), indent=2, ensure_ascii=False)
print(json.dumps(res["summary"]), json.dumps(res["controls"]), res["abstain"])
