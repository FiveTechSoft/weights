#!/usr/bin/env python3
"""Renombra menciones WSP-Lang -> WSPLang en ficheros de texto del repo.

Uso: python3 aplicar_nombre.py [raiz] [--dry-run]
Solo sustitucion exacta de la mencion visible. No toca
identificadores ni rutas (wsplang, .wspl), binarios, .git ni
data/nanowsp_key.npz. Idempotente. Tras aplicar: suite completa
y push por el agente principal (este lateral no empuja)."""
import os, sys
OLD, NEW = "WSP-Lang", "WSPLang"
SKIP_DIRS = {".git", "__pycache__", "node_modules", "hf_cache", ".pytest_cache", ".ruff_cache"}
SKIP_FILES = {"nanowsp_key.npz"}
def main():
    args = [a for a in sys.argv[1:] if a != "--dry-run"]
    dry = "--dry-run" in sys.argv
    root = args[0] if args else "."
    files = occ = 0
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        for fn in sorted(fns):
            if fn in SKIP_FILES: continue
            path = os.path.join(dp, fn)
            try: data = open(path, "rb").read()
            except OSError: continue
            if b"\x00" in data: continue
            try: text = data.decode("utf-8")
            except UnicodeDecodeError: continue
            n = text.count(OLD)
            if not n: continue
            files += 1; occ += n
            print(f"{os.path.relpath(path, root)}: {n}")
            if not dry:
                open(path, "w", encoding="utf-8").write(text.replace(OLD, NEW))
    print(f"TOTAL ficheros={files} menciones={occ} dry_run={dry}")
if __name__ == "__main__": main()
