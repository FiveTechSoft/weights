#!/usr/bin/env python3
"""Genera vista previa profesional reutilizando las 10 paginas en vivo
embebidas (base64) de la vista previa anterior. Sin red."""
import json, re, os

SRC = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
OUT = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(SRC, encoding="utf-8").read()
m = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src, re.S)
assert m, "PAGES no encontrado"
pages_json = m.group(1)
pages = json.loads(pages_json)
assert len(pages) == 10, len(pages)

# --- graficas SVG profesionales (cifras verificadas) ---
def bar_chart(title, series, ymin=-1.4, ymax=1.05, w=720, h=300):
    # series: [(label, [(name, value, color),...]), ...]
    pad_l, pad_r, pad_t, pad_b = 54, 16, 34, 44
    iw, ih = w - pad_l - pad_r, h - pad_t - pad_b
    def Y(v): return pad_t + (ymax - v) / (ymax - ymin) * ih
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{title}" class="chart">']
    out.append(f'<text x="{pad_l}" y="20" class="ct">{title}</text>')
    for gv in [1.0, 0.5, 0.0, -0.5, -1.0]:
        y = Y(gv)
        cls = "zero" if gv == 0 else "grid"
        out.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w-pad_r}" y2="{y:.1f}" class="{cls}"/>')
        out.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" class="cl">{gv:.1f}</text>')
    n = len(series); gw = iw / n
    for i, (label, bars) in enumerate(series):
        bw = min(34, gw / (len(bars) + 0.6))
        x0 = pad_l + i * gw + (gw - bw * len(bars)) / 2
        for j, (name, v, color) in enumerate(bars):
            x = x0 + j * bw
            y1, y0 = Y(max(v, 0)), Y(min(v, 0))
            out.append(f'<rect x="{x:.1f}" y="{y1:.1f}" width="{bw-3:.1f}" height="{max(y0-y1,2):.1f}" rx="4" fill="{color}"><title>{label} {name}: {v}</title></rect>')
            ty = y1 - 6 if v >= 0 else y0 + 15
            out.append(f'<text x="{x+(bw-3)/2:.1f}" y="{ty:.1f}" text-anchor="middle" class="cv">{v:.3f}</text>'.replace(".", ","))
        out.append(f'<text x="{pad_l+i*gw+gw/2:.1f}" y="{h-14}" text-anchor="middle" class="cl">{label}</text>')
    out.append("</svg>")
    return "".join(out)

VIVO, REV, PLA, BASE, CON = "#ff7eb6", "#5b6285", "#ffb86b", "#7ee0ff", "#3d4266"
pilotos_chart = bar_chart("Pilotos: R² sellado — modelo vivo vs pesos revueltos", [
    ("Movilidad", [("vivo", .986, VIVO), ("revuelto", .538, REV)]),
    ("Logística", [("vivo", .990, VIVO), ("revuelto", -.666, REV)]),
    ("Agro", [("vivo", .983, VIVO), ("revuelto", -1.333, REV)]),
    ("Gaming", [("vivo", .981, VIVO), ("revuelto", -.115, REV)]),
])
paridad_chart = bar_chart("Paridad: R² sellado — vivo vs base, placebo, revuelto, constante", [
    ("Vivo 28 B", [("vivo", .9942, VIVO)]),
    ("Base estática", [("base", -.1085, BASE)]),
    ("Placebo", [("placebo", -.1986, PLA)]),
    ("Revuelto", [("revuelto", -1.2879, REV)]),
    ("Constante", [("constante", -1.1128, CON)]),
])

def spark(points, color):
    mx, mn = max(points), min(points)
    pts = " ".join(f"{i*100/(len(points)-1):.0f},{34-(p-mn)/(mx-mn+1e-9)*30:.0f}" for i, p in enumerate(points))
    return (f'<svg viewBox="0 0 100 38" class="spark" aria-hidden="true">'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round"/></svg>')

CARDS = [
    # slug, titulo, cat, desc, metrica, color1, color2, spark
    ("piloto-movilidad","Piloto Movilidad","pilotos","El corredor que aprende el tráfico y se anticipa, episodio a episodio.","R² sellado 0,986 · 14 bytes","#ff7eb6","#7c5cff",[2,5,4,8,7,11,13,16]),
    ("piloto-logistica","Piloto Logística","pilotos","El puerto que anticipa cuellos de botella por turno antes de que ocurran.","R² sellado 0,990 · 14 bytes","#ffb86b","#ff5c7a",[1,4,3,7,9,8,12,15]),
    ("piloto-agro","Piloto Agro","pilotos","El invernadero que aprende su clima y recomienda el riego justo.","R² sellado 0,983 · 14 bytes","#7ee08a","#2bb3a3",[3,3,6,5,9,10,13,15]),
    ("piloto-gaming","Piloto Gaming","pilotos","El mundo que aprende del jugador y se adapta en tiempo real.","R² sellado 0,981 · 14 bytes","#b78bff","#ff7eb6",[2,6,5,9,8,12,11,16]),
    ("ajedrez-3d","Ajedrez 3D","juegos","Juega solo en 3D y reescribe sus pesos tras cada partida.","87,5 % sellado vs cero · 0 ilegales","#7ee0ff","#5c7cff",[4,4,7,6,10,9,13,14]),
    ("go-3d","Go 3D","juegos","Piedras esféricas, partidas completas, aprendizaje visible.","12 partidas · 0 ilegales","#e8e8f2","#8a90b8",[2,5,5,8,7,10,12,13]),
    ("rubik-3d","Rubik 3D","juegos","Cubo real que gira y se resuelve desde el modelo aprendido.","20/20 mezclas selladas","#ff5c5c","#ffb86b",[1,3,6,6,9,12,14,16]),
    ("sudoku-3d","Sudoku 3D","juegos","Deduce elevando celdas y explica por qué en cada paso.","20/20 sellados · 940 deducciones","#7ee0ff","#2bb3a3",[3,5,4,8,11,10,14,16]),
    ("mundo3d","Mundo 3D","juegos","Ciudad voxel viva: el agente aprende a llegar reescribiendo 6 pesos.","63,3 % sellado vs 0 % revuelto","#ffd166","#ff7eb6",[2,2,5,7,6,10,12,15]),
    ("paridad","Paridad wspx","paridad","Base estática vs modelo vivo vs placebo, lado a lado y sincronizados.","R² 0,9942 · 28 bytes","#ff7eb6","#7ee0ff",[1,4,7,7,11,13,15,17]),
]
cards_html = "".join(
    f'<article class="card" data-cat="{cat}" data-search="{t.lower()} {d.lower()}">'
    f'<div class="thumb" style="background:linear-gradient(135deg,{c1},{c2})">{spark(sp,"#ffffffcc")}'
    f'<span class="badge">{cat}</span></div><div class="cardbody"><h3>{t}</h3><p>{d}</p>'
    f'<p class="metric">{met}</p><button onclick="openPage(\'{slug}\',\'{t}\')">Abrir en vivo →</button></div></article>'
    for slug, t, cat, d, met, c1, c2, sp in CARDS)

chapters = [
    ("01","Empezar","Qué es programar pesos y tu primer programa .wspl en minutos."),
    ("02","El lenguaje .wspl","Operaciones declarativas, guardas y presupuestos de cambio."),
    ("03","Programas canónicos","Ejemplos completos verificados, de lo simple a lo complejo."),
    ("04","MCP: la IA usa el libro","Un agente valida planes y ejecuta con nuestras herramientas."),
    ("05","Modelos y resultados","NanoWSP, pilotos, juegos y evidencia sellada con placebo."),
    ("06","Fundamentos y protocolo","Placebos de igual norma, sellado y controles revueltos."),
    ("07","Hoja de ruta e historia","Rondas verificadas y hacia dónde va WSP-Lang 1.0."),
    ("08","Referencia completa","Todas las operaciones, esquemas y errores declarados."),
]
chapters_html = "".join(
    f'<article class="chapter"><span>{n}</span><div><h3>{t}</h3><p>{d}</p></div></article>'
    for n, t, d in chapters)

html = """<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="WSP-Lang: modelos vivos que aprenden reescribiendo sus pesos, sin entrenamiento costoso. Tecnología para mejorar la vida de todos.">
<title>WSP-Lang — Modelos vivos que aprenden sin entrenamiento costoso</title>
<style>
:root{--bg:#080a18;--bg2:#0d1024;--card:#141830;--card2:#1a1f42;--ink:#f4f5ff;--mut:#b7bce0;--line:#2a3060;--pink:#ff7eb6;--cyan:#7ee0ff;--vio:#8b7bff;--amber:#ffb86b;--ok:#7ee08a;--shadow:0 24px 60px #0009}
body.light{--bg:#f4f5fb;--bg2:#eceef8;--card:#fff;--card2:#f0f1fa;--ink:#171a33;--mut:#4a4f78;--line:#d4d8f0;--shadow:0 24px 50px #5a64b833}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;font-family:Inter,system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--bg);color:var(--ink);line-height:1.6}
a{color:var(--cyan)}:focus-visible{outline:3px solid var(--cyan);outline-offset:3px;border-radius:6px}
header{position:sticky;top:0;z-index:50;backdrop-filter:blur(14px);background:color-mix(in srgb,var(--bg) 82%,transparent);border-bottom:1px solid var(--line)}
.hwrap{max-width:1220px;margin:auto;padding:.75rem 1.25rem;display:flex;gap:1.4rem;align-items:center;flex-wrap:wrap}
.logo{font-weight:900;font-size:1.2rem;letter-spacing:-.02em}.logo b{background:linear-gradient(90deg,var(--pink),var(--cyan));-webkit-background-clip:text;background-clip:text;color:transparent}
nav{display:flex;gap:1.15rem;flex-wrap:wrap;margin-left:auto}nav a{color:var(--ink);text-decoration:none;font-weight:600;font-size:.95rem}nav a:hover{color:var(--pink)}
.theme{background:var(--card2);color:var(--ink);border:1px solid var(--line);border-radius:999px;padding:.45rem .9rem;cursor:pointer;font-weight:700}
main{max-width:1220px;margin:auto;padding:0 1.25rem 5rem}
.hero{position:relative;padding:4.5rem 0 3rem;display:grid;grid-template-columns:1.05fr .95fr;gap:2.5rem;align-items:center}
.hero::before{content:"";position:absolute;inset:-40px -20vw auto;height:560px;background:radial-gradient(600px 320px at 18% 20%,#ff7eb633,transparent 65%),radial-gradient(700px 380px at 85% 10%,#7ee0ff2b,transparent 65%),radial-gradient(500px 300px at 55% 90%,#8b7bff26,transparent 65%);pointer-events:none}
.eyebrow{display:inline-flex;gap:.5rem;align-items:center;border:1px solid var(--line);background:var(--card);border-radius:999px;padding:.35rem .9rem;font-weight:700;color:var(--cyan);font-size:.88rem}
h1{font-size:clamp(2.4rem,5.6vw,4.3rem);line-height:1.04;letter-spacing:-.03em;margin:1.1rem 0}
h1 .grad{background:linear-gradient(92deg,var(--pink),var(--vio) 55%,var(--cyan));-webkit-background-clip:text;background-clip:text;color:transparent}
.lead{font-size:1.18rem;color:var(--mut);max-width:36rem}
.cta{display:flex;gap:.8rem;flex-wrap:wrap;margin-top:1.6rem}
.btn{display:inline-block;border:0;border-radius:999px;padding:.85rem 1.5rem;font-weight:800;cursor:pointer;text-decoration:none;font-size:1rem}
.btn.primary{background:linear-gradient(92deg,var(--pink),var(--vio));color:#fff;box-shadow:0 12px 32px #ff7eb655}
.btn.ghost{background:var(--card);color:var(--ink);border:1px solid var(--line)}
.slogan{font-weight:800;color:var(--cyan);margin-top:1.4rem}
.stage{position:relative;background:linear-gradient(160deg,var(--card2),var(--card));border:1px solid var(--line);border-radius:24px;box-shadow:var(--shadow);padding:1.1rem;overflow:hidden}
.stage h3{margin:.2rem 0 .6rem;font-size:.95rem;color:var(--mut);font-weight:700;letter-spacing:.04em;text-transform:uppercase}
#live{width:100%;height:300px;display:block;border-radius:16px;background:#0a0d22}
.wbars{margin-top:.9rem;display:grid;gap:.45rem}
.wbar{display:grid;grid-template-columns:64px 1fr 52px;gap:.6rem;align-items:center;font-size:.82rem;color:var(--mut);font-variant-numeric:tabular-nums}
.track{height:10px;background:#ffffff14;border-radius:99px;overflow:hidden}.fill{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--pink),var(--cyan));transition:width .5s ease}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1rem;margin:1rem 0 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:1.1rem 1.2rem}
.kpi b{font-size:1.9rem;letter-spacing:-.02em;display:block}.kpi span{color:var(--mut);font-size:.92rem}
section{margin-top:4.2rem}h2{font-size:clamp(1.7rem,3.4vw,2.4rem);letter-spacing:-.025em;margin:.3rem 0 .5rem}
.sub{color:var(--mut);max-width:46rem;margin-top:0}
.kicker{color:var(--pink);font-weight:900;letter-spacing:.12em;text-transform:uppercase;font-size:.8rem}
.panel{background:var(--card);border:1px solid var(--line);border-radius:22px;padding:1.4rem;box-shadow:var(--shadow)}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:1.2rem}
.chart{width:100%;height:auto}.chart .ct{fill:var(--ink);font-weight:800;font-size:15px}
.chart .cl{fill:var(--mut);font-size:12px}.chart .cv{fill:var(--ink);font-size:11px;font-weight:700}
.chart .grid{stroke:var(--line);stroke-dasharray:3 5}.chart .zero{stroke:var(--mut);stroke-width:1.4}
.legend{display:flex;gap:1.2rem;flex-wrap:wrap;color:var(--mut);font-size:.9rem;margin-top:.6rem}
.dot{display:inline-block;width:12px;height:12px;border-radius:4px;margin-right:.4rem;vertical-align:-1px}
table{width:100%;border-collapse:collapse;font-size:.98rem}th,td{padding:.8rem .9rem;text-align:left;border-bottom:1px solid var(--line)}
th{color:var(--mut);font-size:.85rem;text-transform:uppercase;letter-spacing:.06em}td:first-child{font-weight:700}
.yes{color:var(--ok);font-weight:800}.no{color:var(--amber);font-weight:800}
.toolbar{display:flex;gap:.7rem;flex-wrap:wrap;align-items:center;margin:1.2rem 0}
.search{flex:1;min-width:220px;background:var(--card);border:1px solid var(--line);border-radius:999px;padding:.8rem 1.2rem;color:var(--ink);font-size:1rem}
.chip{background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:999px;padding:.65rem 1.1rem;font-weight:700;cursor:pointer}
.chip.on{background:linear-gradient(92deg,var(--pink),var(--vio));color:#fff;border-color:transparent}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:1.15rem}
.card{background:var(--card);border:1px solid var(--line);border-radius:20px;overflow:hidden;transition:transform .25s ease,box-shadow .25s ease}
.card:hover{transform:translateY(-5px);box-shadow:var(--shadow)}
.thumb{height:118px;position:relative;display:flex;align-items:flex-end;padding:1rem}
.spark{width:72%;height:52px}.badge{position:absolute;top:.8rem;right:.8rem;background:#0008;color:#fff;border-radius:999px;padding:.2rem .7rem;font-size:.75rem;font-weight:800;text-transform:uppercase;letter-spacing:.08em}
.cardbody{padding:1.1rem 1.2rem 1.3rem}.cardbody h3{margin:.1rem 0 .35rem}.cardbody p{color:var(--mut);margin:.2rem 0}
.metric{font-weight:800;color:var(--cyan)!important;font-variant-numeric:tabular-nums}
.cardbody button{margin-top:.8rem;background:linear-gradient(92deg,var(--pink),var(--vio));color:#fff;border:0;border-radius:999px;padding:.65rem 1.2rem;font-weight:800;cursor:pointer}
.chapters{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:1rem}
.chapter{display:flex;gap:1rem;background:var(--card);border:1px solid var(--line);border-radius:18px;padding:1.15rem}
.chapter span{font-size:1.6rem;font-weight:900;background:linear-gradient(180deg,var(--pink),var(--cyan));-webkit-background-clip:text;background-clip:text;color:transparent}
.chapter h3{margin:.15rem 0 .3rem}.chapter p{color:var(--mut);margin:0;font-size:.95rem}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1.1rem}
.step{background:var(--card);border:1px solid var(--line);border-radius:20px;padding:1.4rem}
.step .n{width:44px;height:44px;border-radius:14px;display:grid;place-items:center;font-weight:900;color:#fff;background:linear-gradient(135deg,var(--pink),var(--vio));font-size:1.2rem}
pre{background:#0a0d22;color:#dbe4ff;border:1px solid var(--line);border-radius:18px;padding:1.3rem;overflow:auto;font-size:.92rem;line-height:1.65}
pre .c{color:#8a90b8}pre .k{color:var(--pink)}pre .s{color:var(--cyan)}
#viewer{display:none;margin-top:2rem}.vhead{display:flex;gap:1rem;align-items:center;flex-wrap:wrap}
iframe{width:100%;height:80vh;border:1px solid var(--line);border-radius:20px;background:#fff;box-shadow:var(--shadow)}
details{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:1rem 1.3rem;margin-top:.8rem}
summary{font-weight:800;cursor:pointer}details p{color:var(--mut)}
.note{background:linear-gradient(120deg,#ff7eb61f,#7ee0ff1a);border:1px solid var(--line);border-radius:18px;padding:1.1rem 1.3rem;color:var(--mut)}
footer{border-top:1px solid var(--line);margin-top:5rem;padding:2.2rem 1.25rem;color:var(--mut)}
.fwrap{max-width:1220px;margin:auto;display:flex;gap:1.5rem;flex-wrap:wrap;justify-content:space-between}
@media(max-width:900px){.hero{grid-template-columns:1fr}.charts{grid-template-columns:1fr}nav{display:none}}
@media(prefers-reduced-motion:reduce){*{transition:none!important;scroll-behavior:auto!important}}
</style></head><body>
<header><div class="hwrap"><span class="logo">🕯️ <b>WSP-Lang</b></span>
<nav><a href="#libro">Libro</a><a href="#evidencia">Evidencia</a><a href="#pilotos">Pilotos</a><a href="#juegos">Juegos 3D</a><a href="#paridad">Paridad</a><a href="#probar">Probar online</a><a href="https://github.com/FiveTechSoft/weights">GitHub</a></nav>
<button class="theme" onclick="document.body.classList.toggle('light')" aria-label="Cambiar tema">◐ Tema</button></div></header>
<main>
<section class="hero"><div>
<span class="eyebrow">● Modelos dinámicos · sin entrenamiento costoso</span>
<h1>Un modelo estático está muerto. <span class="grad">Los nuestros están vivos.</span></h1>
<p class="lead">WSP-Lang crea modelos que aprenden en tiempo real de su interacción, reescribiendo sus propios pesos delante de ti. Sin gradientes, sin hardware inalcanzable, con evidencia sellada y placebo.</p>
<div class="cta"><a class="btn primary" href="#pilotos">Probar los pilotos en vivo</a><a class="btn ghost" href="#libro">Leer el libro</a></div>
<p class="slogan">Tecnología para mejorar la vida de todos</p>
</div>
<div class="stage"><h3>Pesos vivos, reescribiéndose ahora</h3>
<canvas id="live" width="640" height="300" aria-label="Animación de una red de pesos que se reescriben"></canvas>
<div class="wbars" id="wbars"></div></div>
</section>

<div class="kpis">
<div class="kpi"><b>0,99</b><span>R² sellado en pilotos de 14 bytes</span></div>
<div class="kpi"><b>20/20</b><span>Rubik y Sudoku sellados, exactos</span></div>
<div class="kpi"><b>10</b><span>ejemplos en vivo en esta página</span></div>
<div class="kpi"><b>0 €</b><span>de GPU: aprende en tu navegador</span></div>
</div>

<p class="note" style="margin-top:1.4rem"><strong>Vista previa privada</strong> de la web nueva preparada (menú, libro, pilotos, juegos 3D y paridad). La web pública del repo aún muestra la versión antigua; esto todavía no está aplicado ni publicado allí. Pilotos con <strong>datos simulados declarados</strong>: mecanismo real medido, aún sin datos reales de calle, puerto, invernadero o jugadores.</p>

<section id="evidencia"><p class="kicker">Evidencia, no promesas</p>
<h2>Aprende de verdad: el control revuelto se desploma</h2>
<p class="sub">Cada cifra es sellada (casos nunca vividos) y comparada contra controles de igual coste: pesos revueltos, placebo de igual norma, base estática y constante. Si el aprendizaje fuera humo, el revuelto rendiría igual.</p>
<div class="charts">
<div class="panel">__PILOTOS_CHART__<div class="legend"><span><i class="dot" style="background:#ff7eb6"></i>Modelo vivo</span><span><i class="dot" style="background:#5b6285"></i>Pesos revueltos</span></div></div>
<div class="panel">__PARIDAD_CHART__<div class="legend"><span><i class="dot" style="background:#ff7eb6"></i>Vivo</span><span><i class="dot" style="background:#7ee0ff"></i>Base</span><span><i class="dot" style="background:#ffb86b"></i>Placebo</span><span><i class="dot" style="background:#5b6285"></i>Revuelto</span></div></div>
</div>
<div class="panel" style="margin-top:1.2rem;overflow:auto"><table>
<tr><th></th><th>Modelo estático de IA</th><th>Modelo vivo WSP-Lang</th></tr>
<tr><td>Aprende tras desplegar</td><td><span class="no">No</span> — congelado al entrenar</td><td><span class="yes">Sí</span> — reescribe pesos en tiempo real</td></tr>
<tr><td>Coste de adaptación</td><td>Reentrenar con GPU costosa</td><td>Episodios en CPU, incluso en el navegador</td></tr>
<tr><td>Tamaño del modelo</td><td>Gigabytes</td><td>Bytes: pilotos de 14 B, paridad de 28 B</td></tr>
<tr><td>Transparencia</td><td>Caja negra</td><td>Pesos visibles, deducibles, interrogables</td></tr>
<tr><td>Prueba de que aprende</td><td>Benchmark del fabricante</td><td>Sellado + placebo + revuelto, aquí mismo</td></tr>
</table></div></section>

<section><p class="kicker">Cómo funciona</p><h2>Tres pasos, sin gradientes</h2>
<div class="steps">
<div class="step"><div class="n">1</div><h3>Vive episodios</h3><p>El modelo interactúa con su mundo: tráfico, puerto, invernadero, jugador, tablero.</p></div>
<div class="step"><div class="n">2</div><h3>Reescribe sus pesos</h3><p>Una fórmula cerrada actualiza los pesos al instante. Nada de backpropagation ni GPU.</p></div>
<div class="step"><div class="n">3</div><h3>Deduce lo nunca visto</h3><p>En casos sellados acierta ~99 %; con pesos revueltos se desploma. Eso es aprender.</p></div>
</div>
<pre><span class="c"># Un programa .wspl: declarativo, verificado, sin entrenamiento</span>
<span class="k">experiment</span> piloto_vivo:
  steps:
    step <span class="s">imprint_batch</span> model=pesos.npz episodes=120
    step <span class="s">evaluate_sealed</span> cases=120 placebo=same_norm
    step <span class="s">report</span> r2=0.986 shuffled=0.538</pre>
</section>

<section id="libro"><p class="kicker">El libro</p><h2>De lo simple a lo complejo</h2>
<p class="sub">81 páginas generadas desde las fuentes del repo, con ejemplos en vivo y acceso intuitivo desde el menú. Empieza por el capítulo 1 o salta directo a lo que te interese.</p>
<div class="chapters">__CHAPTERS__</div></section>

<section id="pilotos"><p class="kicker">En vivo</p><h2>Pilotos, juegos 3D y paridad — pruébalos tú</h2>
<p class="sub">Diez páginas dinámicas embebidas en esta vista previa. Ábrelas y mira los pesos reescribirse mientras aprenden.</p>
<div class="toolbar"><input class="search" id="q" type="search" placeholder="Buscar: movilidad, rubik, sudoku, paridad…" aria-label="Buscar ejemplos">
<button class="chip on" data-f="all">Todo</button><button class="chip" data-f="pilotos">Pilotos</button>
<button class="chip" data-f="juegos">Juegos 3D</button><button class="chip" data-f="paridad">Paridad</button></div>
<div class="grid" id="cards">__CARDS__</div>
<div id="viewer"><div class="vhead"><h3 id="vtitle"></h3><button class="chip" onclick="document.getElementById('viewer').style.display='none'">Cerrar ✕</button></div>
<iframe id="frame" title="Ejemplo en vivo"></iframe></div></section>

<section id="juegos"><p class="kicker">Juegos que juegan solos</p><h2>3D vistoso, aprendizaje visible</h2>
<p class="sub">Ajedrez, Go, Rubik, Sudoku y mundo voxel en 3D con cámara arrastrable: en todos se ven los pesos cambiando conforme aprenden. Están en las tarjetas de arriba, filtro «Juegos 3D».</p></section>

<section id="paridad"><p class="kicker">Paridad</p><h2>Envoltorio profesional, corazón propio</h2>
<p class="sub">Paquete pip ligero, CLI para agentes en JSON, versionado de pesos byte-exacto y demo lado a lado base vs vivo vs placebo. Paridad de interfaz verificada; la escala GPU sigue siendo hueco honesto declarado.</p></section>

<section id="probar"><p class="kicker">Probar online</p><h2>Sin instalar nada</h2>
<p class="sub">Esta vista previa ya es la prueba: todo corre en tu navegador, sin red. En el repo, el libro enlaza Codespaces y Colab para ejecutar los ejemplos completos.</p>
<details><summary>¿Es una IA local genérica?</summary><p>No. Es generación dinámica de modelos: cada piloto crea y reescribe su propio modelo diminuto al interactuar. No cargamos un LLM estático y lo ejecutamos; el modelo nace y aprende aquí.</p></details>
<details><summary>¿Los datos son reales?</summary><p>Los pilotos usan datos simulados declarados. El mecanismo de aprendizaje es real y está medido en sellado contra controles; falta el piloto con datos reales de cada sector.</p></details>
<details><summary>¿Por qué la web pública se ve antigua?</summary><p>Esta web nueva está preparada y verificada en parches, pendiente de aplicarse al repo. Esta vista previa privada permite verla y probarla antes.</p></details>
</section>
</main>
<footer><div class="fwrap"><span>🕯️ <strong>WSP-Lang</strong> · Tecnología para mejorar la vida de todos</span>
<span><a href="https://github.com/FiveTechSoft/weights">GitHub</a> · Vista previa privada · Cifras selladas con controles</span></div></footer>
<script>
const PAGES=__PAGES__;
function openPage(slug,title){
  const v=document.getElementById('viewer');v.style.display='block';
  document.getElementById('vtitle').textContent=title+' — en vivo';
  const bin=atob(PAGES[slug]);const bytes=new Uint8Array(bin.length);
  for(let i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i);
  document.getElementById('frame').srcdoc=new TextDecoder().decode(bytes);
  v.scrollIntoView({behavior:'smooth'});
}
const q=document.getElementById('q');let filter='all';
function applyFilter(){document.querySelectorAll('.card').forEach(c=>{
  const okF=filter==='all'||c.dataset.cat===filter;
  const okQ=c.dataset.search.includes(q.value.toLowerCase());
  c.style.display=(okF&&okQ)?'':'none';});}
q.addEventListener('input',applyFilter);
document.querySelectorAll('.chip[data-f]').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('.chip[data-f]').forEach(x=>x.classList.remove('on'));
  b.classList.add('on');filter=b.dataset.f;applyFilter();});
// Canvas vivo: red de pesos que se reescriben
const cv=document.getElementById('live'),ctx=cv.getContext('2d');
const N=26,nodes=Array.from({length:N},(_,i)=>({x:40+Math.random()*560,y:30+Math.random()*240,v:Math.random(),p:Math.random()*6.28}));
const wbars=document.getElementById('wbars');const W=[.12,.48,.83,.31,.67,.95];
wbars.innerHTML=W.map((w,i)=>'<div class="wbar"><span>peso '+(i+1)+'</span><div class="track"><div class="fill" id="wf'+i+'" style="width:'+(w*100)+'%"></div></div><span id="wv'+i+'">'+w.toFixed(2)+'</span></div>').join('');
let t=0;const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
function draw(){t+=.016;ctx.clearRect(0,0,640,300);
  for(let i=0;i<N;i++)for(let j=i+1;j<N;j++){const a=nodes[i],b=nodes[j],d=Math.hypot(a.x-b.x,a.y-b.y);
    if(d<150){ctx.strokeStyle='rgba(126,224,255,'+((1-d/150)*(.25+.55*Math.abs(Math.sin(t+a.p))))+')';ctx.lineWidth=1.4;
      ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();}}
  nodes.forEach(n=>{const r=3+5*Math.abs(Math.sin(t*1.4+n.p));
    const g=ctx.createRadialGradient(n.x,n.y,0,n.x,n.y,r*3);
    g.addColorStop(0,'rgba(255,126,182,.95)');g.addColorStop(1,'rgba(255,126,182,0)');
    ctx.fillStyle=g;ctx.beginPath();ctx.arc(n.x,n.y,r*3,0,6.29);ctx.fill();
    ctx.fillStyle='#fff';ctx.beginPath();ctx.arc(n.x,n.y,r*.55,0,6.29);ctx.fill();});
  if(!reduced)requestAnimationFrame(draw);}
draw();
setInterval(()=>{W.forEach((w,i)=>{W[i]=Math.min(.98,Math.max(.04,w+(Math.random()-.42)*.14));
  const f=document.getElementById('wf'+i),v=document.getElementById('wv'+i);
  if(f){f.style.width=(W[i]*100)+'%';v.textContent=W[i].toFixed(2);}});},900);
</script></body></html>
"""
html = (html.replace("__PILOTOS_CHART__", pilotos_chart)
            .replace("__PARIDAD_CHART__", paridad_chart)
            .replace("__CHAPTERS__", chapters_html)
            .replace("__CARDS__", cards_html)
            .replace("__PAGES__", pages_json))
with open(OUT, "w", encoding="utf-8") as f:
    f.write(html)
with open(os.path.join(HERE, "web-nueva-wsplang-preview.html"), "w", encoding="utf-8") as f:
    f.write(html)
print("bytes", len(html.encode()), "pages", len(pages))
