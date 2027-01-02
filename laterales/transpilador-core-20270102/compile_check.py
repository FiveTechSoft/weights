#!/usr/bin/env python3
"""Compile+run check for transpiled files, sequential, checkpointed."""
import json, os, re, signal, subprocess, sys, glob
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "work", "engine"))
from harbour_transpiler import LIVED, RuleWeights, transpile
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
HBC = os.path.expanduser("~/workspace/harbourrust-push/target/release/hbc")
CORE = "/tmp/harbour-core"
W = RuleWeights.learn(LIVED)
gen = os.path.join(here, "gen"); os.makedirs(gen, exist_ok=True)
rundir = "/tmp/transpilador-core-run"; os.makedirs(rundir, exist_ok=True)
class TO(Exception): pass
signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TO()))

def tokens(b):
    out = []
    for t in b.decode(errors="replace").split():
        try: out.append(repr(float(t)))
        except ValueError: out.append(t)
    return out

def one(prg):
    rel = os.path.relpath(prg, CORE)
    src = open(prg, "rb").read().decode("latin-1")
    e = {"rel": rel, "bytes": len(src)}
    signal.setitimer(signal.ITIMER_REAL, 5)
    try:
        rust, disp = transpile(src, W)
        rust2, _ = transpile(src, W)
        e["deterministic"] = rust == rust2
        e["dispatch_ok"] = sum(t == c for _, t, c in disp)
        e["dispatch_total"] = len(disp)
    except TO:
        e["stage"] = "hang"; return e
    except Exception as ex:
        e["stage"] = "abstain"; e["err"] = f"{type(ex).__name__}: {ex}"
        return e
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    safe = re.sub(r"[^A-Za-z0-9]", "_", rel)
    rs = os.path.join(gen, safe + ".rs"); exe = os.path.join(gen, safe + "_rs")
    open(rs, "w").write(rust)
    try:
        c2 = subprocess.run(["rustc", "-o", exe, rs], capture_output=True,
                            text=True, timeout=60)
    except subprocess.TimeoutExpired:
        e["stage"] = "rustc_timeout"; return e
    if c2.returncode != 0:
        e["stage"] = "rustc_fail"; e["err"] = c2.stderr[-500:]; return e
    e["stage"] = "ok_rustc"
    hb_exe = os.path.join(gen, safe + "_hb")
    try:
        c = subprocess.run([HBC, prg, hb_exe, "--target=linux"],
                           capture_output=True, text=True, timeout=30,
                           cwd=rundir)
    except subprocess.TimeoutExpired:
        e["oracle"] = "hbc_timeout"; return e
    if c.returncode != 0:
        e["oracle"] = "hbc_fail"; e["hbc_err"] = (c.stdout + c.stderr)[-300:]
        return e
    try:
        r = subprocess.run([hb_exe], capture_output=True, timeout=5,
                           stdin=subprocess.DEVNULL, cwd=rundir)
        r2 = subprocess.run([exe], capture_output=True, timeout=5,
                            stdin=subprocess.DEVNULL, cwd=rundir)
    except subprocess.TimeoutExpired:
        e["oracle"] = "run_timeout"; return e
    e["hb_stdout"] = r.stdout.decode(errors="replace")[:1500]
    e["rs_stdout"] = r2.stdout.decode(errors="replace")[:1500]
    e["tokens_equal"] = tokens(r.stdout) == tokens(r2.stdout)
    e["stage"] = "ok_tokens" if e["tokens_equal"] else "mismatch"
    return e

if __name__ == "__main__":
    prgs = sorted(glob.glob(os.path.join(CORE, "**", "*.prg"),
                            recursive=True))
    out_path = os.path.join(here, "results.json")
    done = {}
    if os.path.exists(out_path) and "--resume" in sys.argv:
        done = json.load(open(out_path)).get("files", {})
    files = dict(done)
    for i, prg in enumerate(prgs):
        rel = os.path.relpath(prg, CORE)
        if rel in files:
            continue
        e = one(prg)
        files[rel] = e
        if i % 20 == 0:
            print(i, rel, e["stage"], flush=True)
        from collections import Counter
        census = Counter(v["stage"] for v in files.values())
        json.dump({"total": len(prgs), "census": dict(census),
                   "files": files}, open(out_path, "w"),
                  indent=1, ensure_ascii=False)
    from collections import Counter
    print("CENSUS", dict(Counter(v["stage"] for v in files.values())))
    errs = Counter(v.get("err", "") for v in files.values()
                   if v["stage"] in ("abstain", "rustc_fail", "mismatch"))
    for m, n in errs.most_common(25):
        print(n, m[:130].replace("\n", " "))
