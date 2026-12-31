#!/usr/bin/env python3
"""Verifica la puerta declarada en PLAN.md. Escribe results.json."""
import hashlib, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = os.path.expanduser("~/workspace/your_files")
PILOT = json.load(open(os.path.join(HERE, "pilot_results.json")))
ORDER = ["gaming", "movilidad", "logistica", "agro"]
PLACE = {"gaming": "Jaén", "movilidad": "Alhaurín de la Torre",
         "logistica": "Algeciras", "agro": "El Ejido"}
checks, detail = [], {}

def check(name, ok, info=""):
    checks.append({"check": name, "ok": bool(ok), "info": str(info)})
    print(("OK  " if ok else "FAIL"), name, info)

def fmt(v, n=3):
    return f"{v:.{n}f}".replace(".", ",")

total_pages = 0
for key in ORDER:
    path = os.path.join(FILES, f"mision-andalucia-wsplang-{key}.pdf")
    info = subprocess.run(["pdfinfo", path], capture_output=True, text=True).stdout
    pages = int([l for l in info.splitlines() if l.startswith("Pages:")][0].split()[1])
    total_pages += pages
    text = subprocess.run(["pdftotext", "-layout", path, "-"],
                          capture_output=True, text=True).stdout
    url = f"https://fivetechsoft.github.io/weights/libro/piloto-{key}.html"
    short = f"fivetechsoft.github.io/weights/libro/piloto-{key}.html"
    r = PILOT[key]
    red = (1 - r["aprendiz"]["mae"] / r["base"]["mae"]) * 100
    # anotaciones de enlace /URI en el PDF (sin pypdf en la VM)
    raw = open(path, "rb").read().decode("latin-1")
    links = re.findall(r"/URI \((https?://[^)]+)\)", raw)
    d = {
        "bytes": os.path.getsize(path), "pages": pages,
        "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
        "wsplang_hyphen": text.count("WSP-Lang"),
        "wsplang": text.count("WSPLang"),
        "mejoran": text.count("Mejoran cuanto más se usan"),
        "enlace_previsto": text.lower().count("enlace previsto"),
        "web_anterior": text.count("aún es la anterior"),
        "vista_previa": text.lower().count("vista previa privada"),
        "url_visible": text.count(short), "links": links,
        "r2": fmt(r["aprendiz"]["r2"]), "revuelto": fmt(r["revuelto_m"]["r2"]),
        "reduccion_error_pct": round(red, 1),
    }
    detail[key] = d
    check(f"{key} 10 paginas", pages == 10, pages)
    check(f"{key} WSP-Lang con guion = 0", d["wsplang_hyphen"] == 0, d["wsplang_hyphen"])
    check(f"{key} WSPLang >= 5", d["wsplang"] >= 5, d["wsplang"])
    check(f"{key} Mejoran cuanto mas se usan >= 1", d["mejoran"] >= 1, d["mejoran"])
    check(f"{key} frases caducas = 0",
          d["enlace_previsto"] == d["web_anterior"] == d["vista_previa"] == 0,
          (d["enlace_previsto"], d["web_anterior"], d["vista_previa"]))
    check(f"{key} URL piloto visible y clicable",
          d["url_visible"] >= 1 and url in links, (d["url_visible"], links))
    check(f"{key} cifras selladas en texto",
          d["r2"] in text and d["revuelto"] in text
          and "120 episodios" in text and "14 bytes" in text,
          (d["r2"], d["revuelto"]))
    check(f"{key} reduccion error >= 85%", red >= 85, round(red, 1))
    check(f"{key} sector/caso/plazo/pruebalo",
          PLACE[key].lower() in text.lower() and "antes del 14 de enero" in text
          and "Pruébalo tú" in text and "datos simulados" in text.lower())
    check(f"{key} argumento dinamico no local generica",
          "IA local genérica" in text and "sin entrenamiento costoso" in text
          or "sin reentrenar con hardware costoso" in text)

check("total 40 paginas", total_pages == 40, total_pages)

correos = open(os.path.join(HERE, "CORREOS-NACHO.md"), encoding="utf-8").read()
check("correos 4 destinatarios exactos",
      correos.count("direccion.smartmobility@misionandalucia.es") == 4)
check("correos 4 asuntos y 4 adjuntos",
      correos.count("**Asunto:**") == 4 and correos.count("**Adjunto:**") == 4)
check("correos orden gaming/movilidad/logistica/agro",
      [correos.index(f"piloto-{k}.html") for k in ORDER]
      == sorted(correos.index(f"piloto-{k}.html") for k in ORDER))
check("correos WSPLang sin guion y frase vigente",
      "WSP-Lang" not in correos and correos.count("Mejoran cuanto más se usan") >= 0
      and correos.count("mejora cuanto más se usa") == 4)
check("correos no enviados declarado", "NO enviados" in correos)

# render 40 paginas
render_dir = os.path.join(HERE, "render")
os.makedirs(render_dir, exist_ok=True)
rendered = 0
for key in ORDER:
    path = os.path.join(FILES, f"mision-andalucia-wsplang-{key}.pdf")
    subprocess.run(["pdftoppm", "-png", "-r", "60", path,
                    os.path.join(render_dir, key)], check=True)
    rendered += len([f for f in os.listdir(render_dir)
                     if f.startswith(key + "-") and f.endswith(".png")])
check("render 40 paginas", rendered == 40, rendered)

ok = all(c["ok"] for c in checks)
out = {"veredicto": "POSITIVO" if ok else "PARCIAL",
       "checks_total": len(checks),
       "checks_ok": sum(c["ok"] for c in checks),
       "checks": checks, "pdfs": detail, "correos_enviados": 0}
json.dump(out, open(os.path.join(HERE, "results.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("PUERTA", out["veredicto"], f"{out['checks_ok']}/{out['checks_total']}")
sys.exit(0 if ok else 1)
