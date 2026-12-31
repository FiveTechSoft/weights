#!/usr/bin/env python3
"""Portada: flechas a cada lado del ejemplo para pasar al
anterior o siguiente (carrusel circular, 12 ejemplos).

Genera parche/docs/index.html (instrucción exacta para el
repo) y expone transform_preview() para la vista previa.
Solo toca el recuadro hero y su script de arranque; las
páginas embebidas no se tocan. Exige exactamente un bloque
de cada.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

OLD_STAGE = (
    '<div class="stage" data-marker="portada:movilidad-en-vez-de-pesos '
    'portada:movilidad-recuadro-grande"><h3>Movilidad viva, aprendiendo '
    'ahora</h3>\n'
    '<iframe id="hero-movilidad" title="Piloto Movilidad 3D en vivo" '
    'style="width:100%;height:auto;aspect-ratio:16/8.6;min-height:340px;'
    'border:0;border-radius:16px;background:#0a0d22;display:block" '
    'loading="eager" scrolling="no"></iframe>\n'
    '<p style="margin:.8rem 0 0;color:var(--mut);font-size:.92rem">Red de '
    '7 calles en ángulo aéreo diagonal, en marcha al abrir: predice la '
    'congestión y reescribe sus pesos episodio a episodio. '
    '<strong style="color:var(--ink)">R² sellado 0,986 · 14 bytes</strong>'
    ' · <button onclick="openPage(\'piloto-movilidad\',\'Piloto Movilidad '
    'sin colisiones 3D\')" style="background:none;border:0;'
    'color:var(--cyan);font-weight:800;cursor:pointer;padding:0;'
    'font-size:.92rem">Abrir a pantalla completa →</button></p></div>\n'
)

OLD_SCRIPT = (
    "// Portada: movilidad recuadro grande, solo animación al abrir\n"
    "(function(){const f=document.getElementById('hero-movilidad');"
    "if(!f||!PAGES['piloto-movilidad'])return;"
    "const bin=atob(PAGES['piloto-movilidad']);"
    "const bytes=new Uint8Array(bin.length);"
    "for(let i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i);"
    "const html=new TextDecoder().decode(bytes);"
    "const css='<style id=\"hero-solo-animacion\">"
    "html,body{overflow:hidden!important}body{margin:0}"
    ".wrap{max-width:none!important;padding:0!important}"
    "nav,.hero,.grid,footer{display:none!important}"
    ".stage{margin:0!important;border:0!important;"
    "border-radius:16px!important;box-shadow:none!important}"
    "canvas{width:100%!important;height:auto!important;"
    "aspect-ratio:16/8.6!important;display:block}</style>';"
    "f.srcdoc=html.replace('</head>',css+'</head>');})();\n"
)

ARROW = (
    "position:absolute;top:50%;transform:translateY(-50%);z-index:5;"
    "width:52px;height:52px;border-radius:50%;border:1px solid "
    "rgba(255,255,255,.35);background:rgba(10,13,34,.72);color:#fff;"
    "font-size:2rem;line-height:1;cursor:pointer;backdrop-filter:"
    "blur(6px);box-shadow:0 6px 24px rgba(0,0,0,.45)"
)

NEW_STAGE = (
    '<div class="stage" data-marker="portada:movilidad-en-vez-de-pesos '
    'portada:movilidad-recuadro-grande portada:flechas-ejemplos">'
    '<h3 id="hero-titulo">Movilidad viva, aprendiendo ahora</h3>\n'
    '<div style="position:relative">'
    '<iframe id="hero-ejemplo" title="Ejemplo WSPLang en vivo" '
    'style="width:100%;height:auto;aspect-ratio:16/8.6;min-height:340px;'
    'border:0;border-radius:16px;background:#0a0d22;display:block" '
    'loading="eager" scrolling="no"></iframe>'
    '<button id="hero-prev" aria-label="Ejemplo anterior" '
    'title="Ejemplo anterior" style="' + ARROW + ';left:14px">‹</button>'
    '<button id="hero-next" aria-label="Ejemplo siguiente" '
    'title="Ejemplo siguiente" style="' + ARROW + ';right:14px">›</button>'
    '</div>\n'
    '<p style="margin:.8rem 0 0;color:var(--mut);font-size:.92rem">'
    '<span id="hero-desc-texto">Red de 7 calles en ángulo aéreo '
    'diagonal, en marcha al abrir: predice la congestión y reescribe '
    'sus pesos episodio a episodio. <strong style="color:var(--ink)">'
    'R² sellado 0,986 · 14 bytes</strong></span>'
    ' · <button id="hero-full" style="background:none;border:0;'
    'color:var(--cyan);font-weight:800;cursor:pointer;padding:0;'
    'font-size:.92rem">Abrir a pantalla completa →</button>'
    ' <span id="hero-contador" style="float:right;font-weight:800;'
    'color:var(--mut)">1 / 12</span></p></div>\n'
)

NEW_SCRIPT = r"""// Portada: carrusel de ejemplos con flechas, solo animación
/*carrusel-ejemplos*/
const EJEMPLOS=[
['piloto-movilidad','Movilidad viva, aprendiendo ahora','Piloto Movilidad sin colisiones 3D','Red de 7 calles en ángulo aéreo diagonal, en marcha al abrir: predice la congestión y reescribe sus pesos episodio a episodio. <strong style="color:var(--ink)">R² sellado 0,986 · 14 bytes</strong>'],
['piloto-logistica','Logística viva: el puerto que anticipa','Piloto Logística 3D','Barco, grúas y camiones obedecen a la congestión que el modelo vivo predice turno a turno. <strong style="color:var(--ink)">R² sellado 0,990 · 14 bytes</strong>'],
['piloto-agro','Agrotech vivo: el invernadero que aprende su clima','Piloto Agrotech — invernadero realista','Ventilación, riego y niebla según el clima que el modelo vivo anticipa. <strong style="color:var(--ink)">R² sellado 0,983 · 14 bytes</strong>'],
['piloto-gaming','Gaming vivo: el NPC que se adapta a ti','Piloto Gaming 3D','El jefe y la arena cambian con tu forma de jugar, aprendida en tiempo real. <strong style="color:var(--ink)">R² sellado 0,981 · 14 bytes</strong>'],
['ajedrez-3d','Ajedrez realista jugando consigo mismo','Ajedrez realista 3D','Piezas Staunton 3D y pesos que aprenden jugando: 905 jugadas selladas, 0 ilegales. <strong style="color:var(--ink)">87,5 % frente a cero</strong>'],
['go-3d','Go en un tablero gigante 64×64','Go 64×64 3D','4.096 intersecciones, captura real y pesos reescritos episodio a episodio. <strong style="color:var(--ink)">0 jugadas ilegales selladas</strong>'],
['rubik-3d','Rubik 3x3 vivo','Rubik 3x3','Aprende la distancia al cubo resuelto y deshace mezclas que nunca vio. <strong style="color:var(--ink)">20/20 selladas exactas</strong>'],
['sudoku-3d','Sudoku 3D paso a paso','Sudoku 3D','Deduce en los pesos y declara su búsqueda cuando duda. <strong style="color:var(--ink)">20/20 sellados</strong>'],
['mundo3d','Mundo 3D vivo: la ciudad que aprende a llegar','Mundo 3D calidad','El agente camina solo hacia la luz con lo aprendido viviendo la ciudad. <strong style="color:var(--ink)">100 % llega en 80 episodios sellados</strong>'],
['paridad','Paridad: base estática frente a modelo vivo','Paridad wspx','Base, modelo vivo y placebo de igual norma, sincronizados lado a lado. <strong style="color:var(--ink)">R² sellado 0,9942 · 28 bytes</strong>'],
['foto-animada','Foto animada con WSPLang','Foto animada WSPLang','Cortina antes/después: solo cambian unos pesos, sin gradiente. <strong style="color:var(--ink)">Distancia 2,256 → 0,002</strong>'],
['forma-geometrica','La forma que evoluciona y gana complejidad','Forma geométrica que evoluciona 3D','De esfera lisa a forma con estructura, reescribiendo sus 25 pesos. <strong style="color:var(--ink)">100 % sellado · R² 0,998</strong>']];
let ejemploActual=0;
function heroSolo(html){
  const css='<style id="hero-solo-animacion">html,body{overflow:hidden!important}body{margin:0}.wrap,main{max-width:none!important;padding:0!important;margin:0!important}.stage{margin:0!important;border:0!important;border-radius:16px!important;box-shadow:none!important}canvas{width:100%!important;height:auto!important;aspect-ratio:16/8.6!important;display:block}</style>';
  const js='<scr'+'ipt>(function(){var c=document.querySelector("canvas");if(!c)return;var n=c.parentElement;while(n&&n!==document.body){var p=n.parentElement;if(p){for(var i=0;i<p.children.length;i++){if(p.children[i]!==n)p.children[i].style.display="none";}}n=p;}window.dispatchEvent(new Event("resize"));})();</scr'+'ipt>';
  return html.replace('</head>',css+'</head>').replace('</body>',js+'</body>');
}
function muestraEjemplo(i){
  ejemploActual=((i%EJEMPLOS.length)+EJEMPLOS.length)%EJEMPLOS.length;
  const e=EJEMPLOS[ejemploActual];
  const f=document.getElementById('hero-ejemplo');
  if(f&&PAGES[e[0]]){
    const bin=atob(PAGES[e[0]]);const bytes=new Uint8Array(bin.length);
    for(let k=0;k<bin.length;k++)bytes[k]=bin.charCodeAt(k);
    f.srcdoc=heroSolo(new TextDecoder().decode(bytes));
    f.title=e[2]+' en vivo';
  }
  document.getElementById('hero-titulo').textContent=e[1];
  document.getElementById('hero-desc-texto').innerHTML=e[3];
  document.getElementById('hero-contador').textContent=(ejemploActual+1)+' / '+EJEMPLOS.length;
  document.getElementById('hero-full').onclick=function(){openPage(e[0],e[2]);};
  return ejemploActual;
}
function siguienteEjemplo(){return muestraEjemplo(ejemploActual+1);}
function anteriorEjemplo(){return muestraEjemplo(ejemploActual-1);}
document.getElementById('hero-next').onclick=siguienteEjemplo;
document.getElementById('hero-prev').onclick=anteriorEjemplo;
document.addEventListener('keydown',function(ev){
  if(ev.key==='ArrowRight')siguienteEjemplo();
  else if(ev.key==='ArrowLeft')anteriorEjemplo();
});
muestraEjemplo(0);
/*fin-carrusel-ejemplos*/
"""

REPO_SNIPPET = """<!-- Portada: flechas ejemplos (2026-12-31)
     En docs/index.html, en el recuadro grande de la portada
     (data-marker portada:movilidad-recuadro-grande), envuelve
     el iframe en un div position:relative y añade a cada lado
     un botón circular absoluto: ‹ id=hero-prev a la izquierda
     y › id=hero-next a la derecha, con aria-label anterior/
     siguiente. Título, descripción, contador n/12 y botón a
     pantalla completa llevan id hero-titulo, hero-desc-texto,
     hero-contador y hero-full. El script de arranque pasa a
     ser el carrusel EJEMPLOS (12 ejemplos embebidos, movilidad
     por defecto) de lateral-flechas-ejemplos-web-20261231/
     build_page.py: muestraEjemplo/siguienteEjemplo/
     anteriorEjemplo circulares, teclas ←/→, misma limpieza
     «solo animación» generalizada por ancestros del canvas.
     Las páginas embebidas no se tocan. -->
"""


def transform_preview(src):
    assert src.count(OLD_STAGE) == 1, (
        f"stage esperado 1, encontrado {src.count(OLD_STAGE)}"
    )
    assert src.count(OLD_SCRIPT) == 1, (
        f"script esperado 1, encontrado {src.count(OLD_SCRIPT)}"
    )
    out = src.replace(OLD_STAGE, NEW_STAGE, 1)
    out = out.replace(OLD_SCRIPT, NEW_SCRIPT, 1)
    return out


if __name__ == "__main__":
    out = os.path.join(HERE, "parche/docs/index.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write(REPO_SNIPPET)
    print("parche", out, len(REPO_SNIPPET.encode()))
