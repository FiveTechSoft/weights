"""CLI para agentes sobre pesos: grep / info / diff en JSON.

Leccion de wsp-toolkit (WeightBench): a los agentes les va mejor
con comandos Unix que con MCP (CLI 92,6 % vs MCP 71,4 %). Estas
tres ordenes son el grep de pesos de WSP-Lang: sin forward pass,
salida JSON estable, exit codes claros.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys

import numpy as np

from engine.weight_vcs import load_tensors


def _stats(arr):
    a = np.asarray(arr)
    f = a.astype(np.float64) if np.issubdtype(a.dtype, np.number) else None
    return {"shape": list(a.shape), "dtype": str(a.dtype),
            "params": int(a.size),
            "norm": float(np.linalg.norm(f)) if f is not None and f.size else 0.0,
            "mean": float(f.mean()) if f is not None and f.size else 0.0,
            "max_abs": float(np.max(np.abs(f))) if f is not None and f.size else 0.0}


def cmd_info(path):
    tensors = load_tensors(path)
    rows = {name: _stats(tensors[name]) for name in sorted(tensors)}
    return {"ok": True, "model": str(path), "tensors": len(rows),
            "params": sum(r["params"] for r in rows.values()),
            "detail": rows}


def cmd_grep(path, pattern):
    tensors = load_tensors(path)
    hits = {name: _stats(tensors[name]) for name in sorted(tensors)
            if fnmatch.fnmatch(name, pattern)}
    return {"ok": True, "model": str(path), "pattern": pattern,
            "matches": len(hits), "detail": hits}


def cmd_diff(path_a, path_b):
    a, b = load_tensors(path_a), load_tensors(path_b)
    rows = []
    for name in sorted(set(a) | set(b)):
        if name not in a:
            rows.append({"tensor": name, "change": "added"})
        elif name not in b:
            rows.append({"tensor": name, "change": "removed"})
        elif not np.array_equal(a[name], b[name]):
            delta = b[name].astype(np.float64) - a[name].astype(np.float64)
            rows.append({"tensor": name, "change": "modified",
                         "delta_norm": float(np.linalg.norm(delta)),
                         "base_norm": float(np.linalg.norm(a[name].astype(np.float64))),
                         "max_abs": float(np.max(np.abs(delta))) if delta.size else 0.0})
    return {"ok": True, "a": str(path_a), "b": str(path_b),
            "changed": len(rows), "diff": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wsplang agent",
                                 description="Grep/info/diff de pesos en JSON")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("info"); p.add_argument("model")
    p = sub.add_parser("grep"); p.add_argument("model"); p.add_argument("pattern")
    p = sub.add_parser("diff"); p.add_argument("a"); p.add_argument("b")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "info":
            out = cmd_info(args.model)
        elif args.cmd == "grep":
            out = cmd_grep(args.model, args.pattern)
        else:
            out = cmd_diff(args.a, args.b)
    except (ValueError, FileNotFoundError, ImportError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
