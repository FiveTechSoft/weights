import json, re, shutil, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).parent; REPO=Path.home()/"workspace/weights-improvement/weights"
COPY=HERE/"repo-copy"
if COPY.exists(): shutil.rmtree(COPY)
(COPY/"docs").mkdir(parents=True); (COPY/"scripts").mkdir()
(COPY/"programs"/"canonical").mkdir(parents=True)
for p in REPO.glob("*.md"): shutil.copy(p, COPY/p.name)
for p in (REPO/"docs").glob("*.md"): shutil.copy(p, COPY/"docs"/p.name)
for p in (REPO/"programs").rglob("*.wspl"):
    dst=COPY/"programs"/p.relative_to(REPO/"programs"); dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy(p,dst)
shutil.copy(HERE/"build_book_site.py", COPY/"scripts"/"build_book_site.py")
def run(*a): 
    r=subprocess.run([sys.executable,"scripts/build_book_site.py",*a],cwd=COPY,capture_output=True,text=True)
    return r.returncode, (r.stdout+r.stderr).strip()
t0=time.time(); gen=run(); gen_s=time.time()-t0
check_ok=run("--check")
pages={p.name:p.read_bytes() for p in (COPY/"docs"/"libro").glob("*.html")}
# determinismo
run(); pages2={p.name:p.read_bytes() for p in (COPY/"docs"/"libro").glob("*.html")}
determinism = pages==pages2
# enlaces internos
broken=0; nav=0
for name,data in pages.items():
    for href in re.findall(r'href=[\'"]([^\'"]+)[\'"]', data.decode()):
        if href.startswith(("http","#","mailto")): continue
        if href.split("#")[0] not in pages: broken+=1
    if "anterior" in data.decode() or "siguiente" in data.decode(): nav+=1
# cobertura
sys.path.insert(0,str(COPY/"scripts")); import build_book_site as B
B.ROOT=COPY; B.OUT=COPY/"docs"/"libro"
classified={f for _,f in B.sources()}
all_src={p.name for p in REPO.glob("*.md")} | {f"docs/{p.name}" for p in (REPO/"docs").glob("*.md")}
coverage=len(classified & all_src)/len(all_src)*100
unclassified=sorted(all_src-classified-set(B.EXCLUDED))
# mutacion sellada
victim=COPY/"docs"/"getting_started.md"; orig=victim.read_bytes()
victim.write_bytes(orig+b"\nCambio sellado no regenerado.\n")
check_mut=run("--check")
run(); check_regen=run("--check")
victim.write_bytes(orig); run()
# control revuelto: manifiesto invertido -> check contra bueno falla
src=(COPY/"scripts"/"build_book_site.py").read_text()
(COPY/"scripts"/"build_book_site.py").write_text(src.replace(
  'for section, files in CHAPTERS:','for section, files in reversed(CHAPTERS):'))
check_rev=run("--check")
(COPY/"scripts"/"build_book_site.py").write_text(src); run()
res={"generate":gen,"check_ok":check_ok,"pages":len(pages),
 "determinism_identical":determinism,"broken_internal_links":broken,
 "nav_pages_pct":round(nav/len(pages)*100,1),
 "coverage_pct":round(coverage,1),"unclassified":unclassified,
 "excluded_declared":B.EXCLUDED,"check_after_mutation":check_mut,
 "check_after_regen":check_regen,"check_reversed_manifest":check_rev,
 "gen_seconds":round(gen_s,2),
 "patch_bytes":(HERE/"build_book_site.py").stat().st_size,
 "examples_online": (lambda tiers: {
   "total":len(tiers),"A":tiers.count("A"),"B":tiers.count("B"),"C":tiers.count("C"),
   "canonical_create_tiers":{r:B.classify_example(r,(REPO/r).read_text(errors="replace"))[0]
     for r in ["programs/canonical/00_offline_smoke.wspl","programs/canonical/01_control_vector_compile.wspl","programs/canonical/02_knowledge_compile_and_uncompile.wspl","programs/canonical/03_sealed_evaluation_and_rollback.wspl","programs/create_nanowsp.wspl"]},
   "ejemplos_page": "ejemplos.html" in pages,
   "browser_claims": sum(b"en el navegador: Pages" in d for d in pages.values())})(
   [B.classify_example(str(p.relative_to(REPO)),p.read_text(errors="replace"))[0]
    for p in sorted((REPO/"programs").rglob("*.wspl"))]),
 "current_web":{"docs_md":len(list((REPO/'docs').glob('*.md'))),
   "docs_html":len(list((REPO/'docs').glob('*.html'))),
   "index_bytes":(REPO/'docs'/'index.html').stat().st_size}}
(HERE/"results.json").write_text(json.dumps(res,indent=2,ensure_ascii=False))
print(json.dumps(res,indent=2,ensure_ascii=False))
