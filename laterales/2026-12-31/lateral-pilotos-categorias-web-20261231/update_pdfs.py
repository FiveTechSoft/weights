#!/usr/bin/env python3
"""Sustituye la pagina 10 de los 4 PDF por piloto+enlace+slogan.
Conserva paginas 1-9 exactas (pdfseparate/pdfunite) y 10 paginas."""
import json, os, subprocess, shutil, textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
results = json.load(open(os.path.join(here, "results.json")))
FILES = os.path.expanduser("~/workspace/your_files")
META = {
 "movilidad": ("Smart Mobility", "el corredor que aprende",
   "Mueve hora punta, lluvia, evento y obras; pulsa «Vivir 20 "
   "episodios» y mira cómo reescribe sus pesos y anticipa la "
   "congestión.", "#2563eb"),
 "logistica": ("Logística Portuaria", "el puerto que anticipa",
   "Mueve barcos, camiones, grúas y viento; pulsa «Vivir 20 "
   "episodios» y mira cómo reescribe sus pesos y anticipa el "
   "cuello de botella.", "#0e7490"),
 "agro": ("Agrotech", "el invernadero que aprende su clima",
   "Mueve temperatura, humedad, sol y suelo seco; pulsa «Vivir 20 "
   "episodios» y mira cómo reescribe sus pesos y recomienda el "
   "riego.", "#15803d"),
 "gaming": ("Gaming", "el NPC que se adapta al jugador",
   "Mueve agresividad, precisión, velocidad y riesgo; pulsa "
   "«Vivir 20 episodios» y mira cómo reescribe sus pesos y ajusta "
   "la presión del NPC.", "#9333ea"),
}
os.makedirs(os.path.join(here, "pdf-antes"), exist_ok=True)
os.makedirs(os.path.join(here, "pdf-trabajo"), exist_ok=True)
for clave, (sector, lema, como, color) in META.items():
    src = os.path.join(FILES, f"mision-andalucia-wsplang-{clave}.pdf")
    shutil.copy(src, os.path.join(here, "pdf-antes", os.path.basename(src)))
    r = results[clave]
    fig = plt.figure(figsize=(13.333, 7.5), dpi=72)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 960); ax.set_ylim(0, 540)
    ax.add_patch(plt.Rectangle((0, 430), 960, 110, color=color))
    ax.text(48, 492, "PILOTO EN LA WEB · HECHOS, NO PROMESAS",
            fontsize=13, color="white", weight="bold")
    ax.text(48, 455, f"Pruébalo tú: {lema}", fontsize=27,
            color="white", weight="bold")
    ax.text(48, 398, "Ya existe una página dinámica del piloto en el\n"
            "parche de la web del repo.\n" + textwrap.fill(como, 54),
            fontsize=15, va="top", wrap=True)
    url = ("https://fivetechsoft.github.io/weights/libro/"
           f"piloto-{clave}.html")
    ax.text(48, 282, url, fontsize=16, color=color, weight="bold")
    ax.text(48, 258, "(enlace previsto al aplicar el parche web al "
            "cierre de la ronda 187;\nhoy la web pública aún es la "
            "anterior — lo declaramos, no lo maquillamos)",
            fontsize=12, va="top", color="#444444")
    ax.text(640, 398, f"R² sellado {r['aprendiz']['r2']:.3f}",
            fontsize=30, weight="bold", color=color)
    ax.text(640, 362, "120 episodios nunca vividos · error medio "
            f"{r['aprendiz']['mae']:.3f}\npesos revueltos (mismos "
            f"14 bytes): R² {r['revuelto_m']['r2']:.3f}",
            fontsize=13, va="top")
    ax.text(48, 190, "Datos simulados declarados: demuestra el "
            "mecanismo —generación dinámica de modelos\nque aprenden "
            "reescribiendo pesos, sin entrenamiento costoso—. El "
            "piloto real con\nMisión Andalucía se medirá con la "
            "misma puerta sellada antes de automatizar nada.",
            fontsize=14, va="top")
    ax.text(48, 105, "Antonio Linares Cañas · FiveTechSoft · WSP-Lang",
            fontsize=14, weight="bold")
    ax.text(48, 76, "Tecnología para mejorar la vida de todos",
            fontsize=17, color=color, weight="bold")
    ax.text(48, 30, f"FiveTechSoft · WSP-Lang · Misión Andalucía"
            f"    {sector} · 10 / 10", fontsize=11, color="#666666")
    page10 = os.path.join(here, "pdf-trabajo", f"{clave}-10.pdf")
    fig.savefig(page10); plt.close(fig)
    subprocess.run(["pdfseparate", "-f", "1", "-l", "9", src,
                    os.path.join(here, "pdf-trabajo", f"{clave}-%d.pdf")],
                   check=True)
    parts = [os.path.join(here, "pdf-trabajo", f"{clave}-{i}.pdf")
             for i in range(1, 10)] + [page10]
    out = os.path.join(here, "pdf-trabajo", f"{clave}-nuevo.pdf")
    subprocess.run(["pdfunite"] + parts + [out], check=True)
    shutil.copy(out, src)
    print(clave, "actualizado", os.path.getsize(src))
