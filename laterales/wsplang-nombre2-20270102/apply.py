#!/usr/bin/env python3
"""Replace exact WSP-Lang -> WSPLang in fetched live files, build
staging push-wsplang-nombre2-20270102 with chunks, verify by recount.
Text only: no fetched code is executed; .py files are ast-parsed."""
import ast, hashlib, json, os, shutil

base = os.path.expanduser(
    "~/workspace/weights-improvement/lateral-wsplang-nombre2-20270102")
staging = os.path.expanduser(
    "~/workspace/weights-improvement/push-wsplang-nombre2-20270102")
L = json.load(open(f"{base}/fetch.json"))["live"]
extra = []
if os.path.exists(f"{base}/extra.json"):
    extra = json.load(open(f"{base}/extra.json"))
rows, staged = [], []
if os.path.exists(staging):
    shutil.rmtree(staging)
os.makedirs(staging)
for p in L + extra:
    src = os.path.join(base, "orig-tree", p)
    s = open(src, encoding="utf-8").read()
    old, existing = s.count("WSP-Lang"), s.count("WSPLang")
    if old == 0:
        rows.append({"path": p, "old": 0, "staged": False})
        continue
    t = s.replace("WSP-Lang", "WSPLang")
    # identity except name, line by line
    sl, tl = s.split("\n"), t.split("\n")
    assert len(sl) == len(tl), p
    changed = 0
    for a, b in zip(sl, tl):
        if a != b:
            changed += 1
            assert a.replace("WSP-Lang", "WSPLang") == b, (p, a, b)
    assert t.count("WSP-Lang") == 0, p
    assert t.count("WSPLang") == existing + old, p
    if p.endswith(".py"):
        ast.parse(t)  # parse only, never import/run
    if p.endswith(".json") or p.endswith(".ipynb"):
        json.loads(t)
    dest = os.path.join(staging, p)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    open(dest, "w", encoding="utf-8", newline="").write(t)
    staged.append(p)
    rows.append({"path": p, "old": old, "existing_wsplang": existing,
                 "changed_lines": changed, "bytes": len(t.encode()),
                 "staged": True})
# lateral record files
rec = ["INFORME.md", "PLAN.md", "mcp_validate.json", "mcp_validate.py",
       "results.json", "rename.wspl", "apply.py", "fetch.py"]
for name in rec:
    src = os.path.join(base, name)
    if os.path.exists(src):
        dest = os.path.join(staging, "laterales/wsplang-nombre2-20270102", name)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(src, dest)
        staged.append(f"laterales/wsplang-nombre2-20270102/{name}")
staged.sort()
# chunks < 1.2 MB, engine+tests first chunk(s) so code+asserts land early
def key(p):
    if p in ("engine/wsplang.py", "tests/test_wsplang_10.py"):
        return (0, p)  # docstring and its assert land in chunk 1 together
    return (1 if p.startswith(("engine/", "tests/")) else 2, p)
ordered = sorted(staged, key=key)
chunks, cur, cur_bytes = [], [], 0
for p in ordered:
    n = os.path.getsize(os.path.join(staging, p))
    if cur and cur_bytes + n > 600_000:
        chunks.append(cur); cur, cur_bytes = [], 0
    cur.append(p); cur_bytes += n
if cur:
    chunks.append(cur)
for i, ch in enumerate(chunks, 1):
    open(os.path.join(staging, f"paths-chunk-{i}.txt"), "w").write(
        "\n".join(ch) + "\n")
    open(os.path.join(staging, f"paths-chunk-{i}-nul.bin"), "wb").write(
        b"".join(p.encode() + b"\0" for p in ch))
open(os.path.join(staging, "paths.txt"), "w").write("\n".join(staged) + "\n")
open(os.path.join(staging, "paths-nul.bin"), "wb").write(
    b"".join(p.encode() + b"\0" for p in staged))
sums = []
for p in staged:
    h = hashlib.sha256(open(os.path.join(staging, p), "rb").read()).hexdigest()
    sums.append(f"{h}  {p}")
open(os.path.join(staging, "SHA256SUMS"), "w").write("\n".join(sums) + "\n")
res = {
    "base_main": "b523db118e3afdbc3c9a99b9f1b2ea1fb3f01f19",
    "search_unique_files": 667,
    "live_scope_files": len(L) + len(extra),
    "staged_live_files": sum(1 for r in rows if r["staged"]),
    "mentions_replaced": sum(r["old"] for r in rows),
    "existing_wsplang_in_live": sum(r.get("existing_wsplang", 0) for r in rows),
    "changed_lines": sum(r.get("changed_lines", 0) for r in rows),
    "zero_mention_live": [r["path"] for r in rows if not r["staged"]],
    "staging_files": len(staged),
    "staging_bytes": sum(os.path.getsize(os.path.join(staging, p)) for p in staged),
    "chunks": [{"n": i + 1, "files": len(ch),
                "bytes": sum(os.path.getsize(os.path.join(staging, p)) for p in ch)}
               for i, ch in enumerate(chunks)],
    "rows": rows,
}
json.dump(res, open(f"{base}/results.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
