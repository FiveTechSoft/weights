"""Versionado de pesos tipo Git para WSP-Lang (paridad wspx, 2026-12-31).

Almacen por contenido: cada tensor se guarda una sola vez por su
SHA-256 (deduplicacion entre commits y ramas). Un commit es un
manifiesto JSON nombre -> {sha, shape, dtype}. Checkout restaura
los tensores byte-exactos. Merge a tres bandas por tensor: si solo
un lado cambio, se toma ese; si ambos cambiaron distinto, se
declara conflicto y no se pisa nada en silencio. Bisect busca el
primer commit malo ejecutando un comando de prueba por commit.

Formatos de modelo: .safetensors (si esta instalado) y .npz.
Sin forward pass, sin gradiente: solo bytes, hashes y normas.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def load_tensors(path):
    """Lee un modelo .safetensors/.npz como dict nombre -> ndarray."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as z:
            return {k: np.array(z[k]) for k in z.files}
    if path.suffix == ".safetensors":
        from safetensors.numpy import load_file
        return {k: np.array(v) for k, v in load_file(str(path)).items()}
    raise ValueError(f"formato no soportado: {path} (usa .safetensors o .npz)")


def save_tensors(tensors, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npz":
        np.savez(path, **tensors)
        return path
    if path.suffix == ".safetensors":
        from safetensors.numpy import save_file
        save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()},
                  str(path), metadata={"format": "pt"})
        return path
    raise ValueError(f"formato no soportado: {path} (usa .safetensors o .npz)")


def _tensor_bytes(arr):
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr), allow_pickle=False)
    return buf.getvalue()


class WeightVCS:
    """Repositorio de pesos en <root>/.wspvcs (objetos + refs)."""

    def __init__(self, root):
        self.root = Path(root)
        self.dir = self.root / ".wspvcs"
        self.objects = self.dir / "objects"
        self.commits = self.dir / "commits"
        self.refs = self.dir / "refs" / "heads"

    # -- infraestructura -------------------------------------------------
    def init(self):
        for d in (self.objects, self.commits, self.refs):
            d.mkdir(parents=True, exist_ok=True)
        head = self.dir / "HEAD"
        if not head.exists():
            head.write_text("ref: refs/heads/main\n", encoding="utf-8")
        return self

    def _require(self):
        if not self.dir.exists():
            raise RuntimeError("no es un repo de pesos: falta .wspvcs (wsp-vcs init)")

    def head_branch(self):
        self._require()
        txt = (self.dir / "HEAD").read_text(encoding="utf-8").strip()
        return txt.split("/")[-1] if txt.startswith("ref:") else None

    def head_commit(self):
        branch = self.head_branch()
        if branch is None:
            return (self.dir / "HEAD").read_text(encoding="utf-8").strip()
        ref = self.refs / branch
        return ref.read_text(encoding="utf-8").strip() if ref.exists() else None

    def resolve(self, rev):
        """Resuelve rama, HEAD o prefijo de sha a un commit completo."""
        self._require()
        if rev in (None, "HEAD"):
            got = self.head_commit()
            if got is None:
                raise RuntimeError("HEAD sin commits todavia")
            return got
        ref = self.refs / rev
        if ref.exists():
            return ref.read_text(encoding="utf-8").strip()
        matches = [p.stem for p in self.commits.glob(rev + "*.json")]
        if len(matches) == 1:
            return matches[0]
        raise RuntimeError(f"revision no encontrada o ambigua: {rev}")

    def read_commit(self, sha):
        return json.loads((self.commits / f"{sha}.json").read_text(encoding="utf-8"))

    def _store_tensor(self, arr):
        raw = _tensor_bytes(arr)
        sha = hashlib.sha256(raw).hexdigest()
        blob = self.objects / sha
        if not blob.exists():
            blob.write_bytes(raw)
        return sha

    def _load_tensor(self, sha):
        return np.load(io.BytesIO((self.objects / sha).read_bytes()),
                       allow_pickle=False)

    # -- operaciones -----------------------------------------------------
    def commit(self, tensors, message, parents=None):
        self.init()
        manifest = {}
        for name in sorted(tensors):
            arr = np.ascontiguousarray(tensors[name])
            manifest[name] = {"sha": self._store_tensor(arr),
                              "shape": list(arr.shape),
                              "dtype": str(arr.dtype)}
        if parents is None:
            head = self.head_commit()
            parents = [head] if head else []
        body = {"message": message, "parents": parents,
                "time": int(time.time()), "tensors": manifest}
        sha = hashlib.sha256(json.dumps(
            {k: body[k] for k in ("message", "parents", "tensors")},
            sort_keys=True).encode()).hexdigest()
        (self.commits / f"{sha}.json").write_text(
            json.dumps(body, indent=1, sort_keys=True), encoding="utf-8")
        branch = self.head_branch() or "main"
        (self.refs / branch).write_text(sha + "\n", encoding="utf-8")
        return sha

    def commit_file(self, model_path, message):
        return self.commit(load_tensors(model_path), message)

    def log(self, rev="HEAD"):
        out, seen, queue = [], set(), [self.resolve(rev)]
        while queue:
            sha = queue.pop(0)
            if sha in seen:
                continue
            seen.add(sha)
            c = self.read_commit(sha)
            out.append({"sha": sha, "message": c["message"],
                        "parents": c["parents"], "time": c["time"],
                        "tensors": len(c["tensors"])})
            queue.extend(c["parents"])
        return out

    def branch(self, name, rev="HEAD"):
        self._require()
        (self.refs / name).write_text(self.resolve(rev) + "\n", encoding="utf-8")
        return name

    def branches(self):
        self._require()
        return sorted(p.name for p in self.refs.iterdir())

    def checkout(self, rev, out_path):
        sha = self.resolve(rev)
        manifest = self.read_commit(sha)["tensors"]
        tensors = {name: self._load_tensor(m["sha"])
                   for name, m in manifest.items()}
        save_tensors(tensors, out_path)
        ref = self.refs / rev
        if ref.exists():
            (self.dir / "HEAD").write_text(
                f"ref: refs/heads/{rev}\n", encoding="utf-8")
        return sha

    def diff(self, rev_a, rev_b):
        a = self.read_commit(self.resolve(rev_a))["tensors"]
        b = self.read_commit(self.resolve(rev_b))["tensors"]
        rows = []
        for name in sorted(set(a) | set(b)):
            if name not in a:
                rows.append({"tensor": name, "change": "added"})
            elif name not in b:
                rows.append({"tensor": name, "change": "removed"})
            elif a[name]["sha"] != b[name]["sha"]:
                ta = self._load_tensor(a[name]["sha"]).astype(np.float64)
                tb = self._load_tensor(b[name]["sha"]).astype(np.float64)
                delta = tb - ta
                rows.append({"tensor": name, "change": "modified",
                             "delta_norm": float(np.linalg.norm(delta)),
                             "base_norm": float(np.linalg.norm(ta)),
                             "max_abs": float(np.max(np.abs(delta))) if delta.size else 0.0})
        return rows

    def _ancestor(self, a, b):
        seen, queue = set(), [a]
        ancestors_a = []
        while queue:
            sha = queue.pop(0)
            if sha in seen:
                continue
            seen.add(sha)
            ancestors_a.append(sha)
            queue.extend(self.read_commit(sha)["parents"])
        seen_b, queue = set(), [b]
        while queue:
            sha = queue.pop(0)
            if sha in seen:
                return sha
            if sha in seen_b:
                continue
            seen_b.add(sha)
            queue.extend(self.read_commit(sha)["parents"])
        return None

    def merge(self, rev, message=None):
        """Merge a tres bandas. Devuelve (sha|None, conflictos)."""
        ours = self.resolve("HEAD")
        theirs = self.resolve(rev)
        base = self._ancestor(ours, theirs)
        man = lambda s: self.read_commit(s)["tensors"] if s else {}  # noqa: E731
        mb, mo, mt = man(base), man(ours), man(theirs)
        merged, conflicts = {}, []
        for name in sorted(set(mb) | set(mo) | set(mt)):
            sb = mb.get(name, {}).get("sha")
            so = mo.get(name, {}).get("sha")
            st = mt.get(name, {}).get("sha")
            if so == st:
                pick = so
            elif sb == so:
                pick = st
            elif sb == st:
                pick = so
            else:
                conflicts.append(name)
                continue
            if pick is not None:
                src = mo.get(name) or mt.get(name)
                merged[name] = {"sha": pick, "shape": src["shape"],
                                "dtype": src["dtype"]}
        if conflicts:
            return None, conflicts
        tensors = {n: self._load_tensor(m["sha"]) for n, m in merged.items()}
        sha = self.commit(tensors, message or f"merge {rev}",
                          parents=[ours, theirs])
        return sha, []

    def bisect(self, good_rev, bad_rev, cmd_template, work_path):
        """Primer commit malo entre good (exclusivo) y bad (inclusivo).

        cmd_template lleva {path}; exit 0 = bueno, !=0 = malo.
        Historia lineal entre ambos (primer padre)."""
        chain, sha = [], self.resolve(bad_rev)
        good = self.resolve(good_rev)
        while sha != good:
            chain.append(sha)
            parents = self.read_commit(sha)["parents"]
            if not parents:
                raise RuntimeError("good no es ancestro de bad")
            sha = parents[0]
        chain.reverse()

        def is_bad(commit_sha):
            self.checkout(commit_sha, work_path)
            cmd = cmd_template.replace("{path}", str(work_path))
            return subprocess.run(cmd, shell=True,
                                  capture_output=True).returncode != 0

        lo, hi = 0, len(chain) - 1
        if not is_bad(chain[hi]):
            raise RuntimeError("el commit bad pasa la prueba: nada que bisectar")
        while lo < hi:
            mid = (lo + hi) // 2
            if is_bad(chain[mid]):
                hi = mid
            else:
                lo = mid + 1
        return chain[lo]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wsp-vcs",
                                 description="Versionado de pesos WSP-Lang")
    ap.add_argument("--repo", default=".", help="raiz del repo de pesos")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    p = sub.add_parser("commit"); p.add_argument("model"); p.add_argument("-m", "--message", required=True)
    sub.add_parser("log")
    p = sub.add_parser("branch"); p.add_argument("name", nargs="?")
    p = sub.add_parser("checkout"); p.add_argument("rev"); p.add_argument("-o", "--out", required=True)
    p = sub.add_parser("diff"); p.add_argument("a"); p.add_argument("b")
    p = sub.add_parser("merge"); p.add_argument("rev")
    p = sub.add_parser("bisect")
    p.add_argument("good"); p.add_argument("bad")
    p.add_argument("--cmd", required=True, help="comando con {path}; exit 0=bueno")
    p.add_argument("--work", default="bisect-model.npz")
    args = ap.parse_args(argv)
    vcs = WeightVCS(args.repo)
    try:
        if args.cmd == "init":
            vcs.init(); out = {"ok": True, "repo": str(Path(args.repo) / ".wspvcs")}
        elif args.cmd == "commit":
            out = {"ok": True, "commit": vcs.commit_file(args.model, args.message)}
        elif args.cmd == "log":
            out = {"ok": True, "log": vcs.log()}
        elif args.cmd == "branch":
            out = {"ok": True, "branch": vcs.branch(args.name)} if args.name \
                else {"ok": True, "branches": vcs.branches(),
                      "head": vcs.head_branch()}
        elif args.cmd == "checkout":
            out = {"ok": True, "commit": vcs.checkout(args.rev, args.out),
                   "out": args.out}
        elif args.cmd == "diff":
            out = {"ok": True, "diff": vcs.diff(args.a, args.b)}
        elif args.cmd == "merge":
            sha, conflicts = vcs.merge(args.rev)
            out = {"ok": sha is not None, "commit": sha, "conflicts": conflicts}
            print(json.dumps(out, ensure_ascii=False))
            return 0 if sha else 3
        elif args.cmd == "bisect":
            out = {"ok": True,
                   "first_bad": vcs.bisect(args.good, args.bad, args.cmd, args.work)}
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
