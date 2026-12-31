#!/usr/bin/env python3
"""Genera foto-animada.html con el cambio resaltado desde la pagina
elaborada anterior: cortina antes/despues, parpadeo A/B, mapa de
diferencias por pixel y anotaciones. Determinista."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = ("/home/hatch/workspace/weights-improvement/"
       "lateral-foto-animada-calidad-web-20261231/parche/docs/libro/"
       "foto-animada.html")
OUT = os.path.join(HERE, "parche/docs/libro/foto-animada.html")
html = open(SRC, encoding="utf-8").read()


def rep(old, new, n=1):
    global html
    assert html.count(old) >= n, old[:70]
    html = html.replace(old, new, n)


# --- CSS del comparador ---
rep("table{border-collapse:collapse",
    ".hero{position:relative;margin:20px 0;border-radius:18px;overflow:hidden;"
    "border:2px solid #ff7eb6;box-shadow:0 22px 60px #000a;cursor:ew-resize;"
    "touch-action:none;background:#12162e}"
    ".hero canvas{width:100%;display:block;aspect-ratio:8/5}"
    ".tag{position:absolute;top:12px;padding:.35rem .8rem;border-radius:999px;"
    "font-weight:900;letter-spacing:.06em;background:#000a;color:#fff}"
    ".tag.a{left:12px}.tag.d{right:12px;background:#c2185bcc}"
    ".badge{position:absolute;width:26px;height:26px;border-radius:50%;"
    "background:#ffd54f;color:#221a00;font-weight:900;display:flex;"
    "align-items:center;justify-content:center;border:2px solid #fff;"
    "box-shadow:0 2px 10px #000a;transform:translate(-50%,-50%)}"
    ".chips{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));"
    "gap:10px;margin:12px 0}.chip{background:#12162e;border:1px solid #2a3060;"
    "border-radius:14px;padding:10px 12px}.chip b{color:#ffd54f}"
    ".big{font-size:clamp(1.2rem,3vw,1.8rem);font-weight:900;color:#7ee0ff}"
    "table{border-collapse:collapse")

# --- Texto de cabecera: el cambio, de un vistazo ---
rep("Arranca sola: el\nmodelo vive episodios y sus pesos se mueven delante de ti.</p>",
    "Arranca sola: el\nmodelo vive episodios y sus pesos se mueven delante de ti.</p>\n"
    "<p class=\"big\">El cambio, de un vistazo: arrastra la cortina, pulsa "
    "«Parpadeo A/B» o mira el mapa de diferencias. Lo que se mueve entre "
    "antes y despues es solo el estilo: contorno de tinta, pinceladas, "
    "cielo en bandas y paleta calida saturada. La escena es la misma.</p>")

# --- Hero comparador + anotaciones + mapa de diferencias ---
hero = """<div class="hero" id="hero" title="Arrastra para comparar antes y despues">
<canvas id="cv-hero" width="960" height="600"></canvas>
<span class="tag a">ANTES · base</span><span class="tag d">DESPUES · WSP-Lang</span>
<span class="badge" style="left:30%;top:16%">1</span>
<span class="badge" style="left:24%;top:42%">2</span>
<span class="badge" style="left:48%;top:78%">3</span>
<span class="badge" style="left:72%;top:62%">4</span>
<span class="badge" style="left:88%;top:30%">5</span></div>
<div class="bar"><button id="blink">Parpadeo A/B</button>
<button id="sweep">Barrido automatico</button>
<span id="wipe-label"></span></div>
<div class="chips">
<div class="chip"><b>1 · Cielo en bandas</b><br>El degradado suave se
posteriza en franjas planas, como en un fondo pintado.</div>
<div class="chip"><b>2 · Contorno de tinta</b><br>Edificios, tejados y
arboles ganan borde oscuro grueso: silueta de dibujo.</div>
<div class="chip"><b>3 · Pinceladas</b><br>Trazo visible sobre tranvia,
paseo y peatones; el color deja de ser plano.</div>
<div class="chip"><b>4 · Paleta calida</b><br>Mar, sol y reflejos se
saturan hacia naranja y rosa; la luz «pinta» la escena.</div>
<div class="chip"><b>5 · Solo estilo</b><br>Faro, barcos y tranvia no se
mueven ni cambian de sitio: cambian los pesos del codificador, no la
escena. El placebo de abajo, con el mismo tamano de cambio, solo vira el
color a verde: no aprende nada de esto.</div></div>
<div class="grid">
<figure><canvas id="cv-diff" width="640" height="400"></canvas>
<figcaption><b>Mapa de diferencias (calculado por pixel)</b>
Negro = igual que la base. Color = ha cambiado, amplificado x4.
<span class="metric" id="m-diff"></span></figcaption></figure>
<figure><figcaption><b>Como leerlo</b><br>Si el modelo no cambiara nada,
el mapa seria negro entero. Aqui arde justo donde actuan las anotaciones
1-4: cielo, contornos, pinceladas y paleta. Es la prueba visual de que el
cambio existe y de donde esta, sin fiarse de la vista en paneles
pequenos.</figcaption></figure>
</div>
"""
rep('<div class="grid">', hero + '<div class="grid">')

# --- Intensidad 100 por defecto ---
rep('id="intensity" type="range" min="0" max="100" value="85"',
    'id="intensity" type="range" min="0" max="100" value="100"')

# --- Nucleo: diffStats verificable ---
rep("/*CORE-END*/",
    "function diffStats(a,b){let changed=0,sum=0,max=0;const n=Math.min(a.length,b.length);\n"
    " for(let i=0;i+3<n;i+=4){const d=Math.max(Math.abs(a[i]-b[i]),\n"
    "  Math.abs(a[i+1]-b[i+1]),Math.abs(a[i+2]-b[i+2]));\n"
    "  if(d>24)changed++;sum+=d;if(d>max)max=d}\n"
    " const px=Math.floor(n/4);return{changed:px?changed/px:0,\n"
    "  mean:px?sum/px:0,max,pixels:px}}\n/*CORE-END*/")

# --- Estilo editado mas marcado (que se aprecie) ---
rep("warm:.16*inten", "warm:.24*inten")
rep("c.globalAlpha=.13*inten", "c.globalAlpha=.30*inten")
rep("c.globalAlpha=.20*inten", "c.globalAlpha=.38*inten")
rep("c.lineWidth=2.4;c.stroke()} // contorno-tinta",
    "c.lineWidth=4;c.stroke()} // contorno-tinta")
rep("c.lineWidth=2;c.strokeRect(bx,top,bw,bh)",
    "c.lineWidth=3.4;c.strokeRect(bx,top,bw,bh)")
rep("c.lineWidth=2.6;c.stroke()}",
    "c.lineWidth=4;c.stroke()}")
rep("c.fillStyle=`rgba(255,150,90,${pal.warm})`;c.fillRect(0,0,W,H)}",
    "c.fillStyle=`rgba(255,150,90,${pal.warm})`;c.fillRect(0,0,W,H);\n"
    "  c.globalCompositeOperation='overlay';\n"
    "  c.fillStyle=`rgba(255,70,140,${.20*inten})`;c.fillRect(0,0,W,H);\n"
    "  c.globalCompositeOperation='source-over'}")

# --- JS: cortina, parpadeo y mapa de diferencias ---
rep("function frame(now){const t=(now-t0)/1000;",
    "let wipe=.5,wipeAuto=true,blinkOn=false,frameNo=0;\n"
    "const heroEl=$('hero');\n"
    "function setWipe(ev){const r=heroEl.getBoundingClientRect();\n"
    " wipe=Math.min(.98,Math.max(.02,(ev.clientX-r.left)/r.width));wipeAuto=false}\n"
    "if(heroEl&&heroEl.addEventListener){heroEl.addEventListener('pointerdown',setWipe);\n"
    " heroEl.addEventListener('pointermove',ev=>{if(ev.buttons)setWipe(ev)})}\n"
    "$('blink').onclick=()=>{blinkOn=!blinkOn;\n"
    " $('blink').textContent=blinkOn?'Parpadeo A/B: ON':'Parpadeo A/B'};\n"
    "$('sweep').onclick=()=>{wipeAuto=true;blinkOn=false};\n"
    "function drawHero(t){const cv=$('cv-hero'),c=cv.getContext('2d');\n"
    " const W=cv.width,H=cv.height;\n"
    " if(blinkOn){const showEdit=Math.floor(t*1.7)%2===0;\n"
    "  c.drawImage(showEdit?$('cv-edit'):$('cv-base'),0,0,W,H);\n"
    "  $('wipe-label').textContent=showEdit?'Viendo: DESPUES':'Viendo: ANTES';return}\n"
    " if(wipeAuto)wipe=.5+.38*Math.sin(t*.7);\n"
    " c.drawImage($('cv-edit'),0,0,W,H);\n"
    " c.save();c.beginPath();c.rect(0,0,W*wipe,H);c.clip();\n"
    " c.drawImage($('cv-base'),0,0,W,H);c.restore();\n"
    " c.fillStyle='#ffd54f';c.fillRect(W*wipe-2,0,4,H);\n"
    " c.beginPath();c.arc(W*wipe,H/2,22,0,7);c.fill();\n"
    " c.fillStyle='#221a00';c.font='900 20px system-ui';c.textAlign='center';\n"
    " c.fillText('<>',W*wipe,H/2+7);\n"
    " $('wipe-label').textContent='Cortina al '+Math.round(wipe*100)+'% · arrastra sobre la imagen'}\n"
    "function drawDiff(){if(!document.createElement)return;\n"
    " const w=320,h=200,mk=src=>{const cv=document.createElement('canvas');\n"
    "  cv.width=w;cv.height=h;const c=cv.getContext('2d');\n"
    "  c.drawImage(src,0,0,w,h);return c.getImageData(0,0,w,h)};\n"
    " const A=mk($('cv-base')),B=mk($('cv-edit'));\n"
    " if(!A||!B||!A.data||!B.data)return;\n"
    " const st=diffStats(A.data,B.data);\n"
    " const out=document.createElement('canvas');out.width=w;out.height=h;\n"
    " const oc=out.getContext('2d');const img=oc.createImageData(w,h);\n"
    " for(let i=0;i<img.data.length;i+=4){const d=Math.max(\n"
    "   Math.abs(A.data[i]-B.data[i]),Math.abs(A.data[i+1]-B.data[i+1]),\n"
    "   Math.abs(A.data[i+2]-B.data[i+2]));\n"
    "  img.data[i]=Math.min(255,d*4);img.data[i+1]=Math.min(255,Math.max(0,d*4-120));\n"
    "  img.data[i+2]=Math.min(255,Math.max(0,d*2-60));img.data[i+3]=255}\n"
    " oc.putImageData(img,0,0);\n"
    " const dc=$('cv-diff');dc.getContext('2d').drawImage(out,0,0,dc.width,dc.height);\n"
    " $('m-diff').textContent=' '+Math.round(st.changed*100)+'% de pixeles cambiados'}\n"
    "function frame(now){const t=(now-t0)/1000;frameNo++;")
rep("draw($('cv-plac'),t,'plac',inten);",
    "draw($('cv-plac'),t,'plac',inten);drawHero(t);\n"
    " if(frameNo%6===1)drawDiff();")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w", encoding="utf-8").write(html)
print("pagina", len(html.encode()), "bytes")
