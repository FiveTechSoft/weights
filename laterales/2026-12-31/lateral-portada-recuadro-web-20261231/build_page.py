#!/usr/bin/env python3
"""Portada: recuadro movilidad mayor, animación visible por defecto.

Hero a una columna, iframe a todo el ancho con aspect-ratio
16/8.6 (el de la escena) y, dentro del iframe, solo la
animación: se inyecta el estilo hero-solo-animacion en el
srcdoc sin tocar la página piloto-movilidad embebida (PAGES).
Genera parche/docs/index.html y expone transform_preview().
Idempotente.
"""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))

SOLO_CSS = (
    "html,body{overflow:hidden!important}body{margin:0}"
    ".wrap{max-width:none!important;padding:0!important}"
    "nav,.hero,.grid,footer{display:none!important}"
    ".stage{margin:0!important;border:0!important;"
    "border-radius:16px!important;box-shadow:none!important}"
    "canvas{width:100%!important;height:auto!important;"
    "aspect-ratio:16/8.6!important;display:block}"
)

HERO_PREVIEW = (
    '<div class="stage" data-marker="portada:movilidad-en-vez-de-pesos '
    'portada:movilidad-recuadro-grande">'
    '<h3>Movilidad viva, aprendiendo ahora</h3>\n'
    '<iframe id="hero-movilidad" title="Piloto Movilidad 3D en vivo" '
    'style="width:100%;height:auto;aspect-ratio:16/8.6;min-height:340px;'
    'border:0;border-radius:16px;background:#0a0d22;display:block" '
    'loading="eager" scrolling="no"></iframe>\n'
    '<p style="margin:.8rem 0 0;color:var(--mut);font-size:.92rem">'
    'Red de 7 calles en ángulo aéreo diagonal, en marcha al abrir: '
    'predice la congestión y reescribe sus pesos episodio a episodio. '
    '<strong style="color:var(--ink)">R² sellado 0,986 · 14 bytes</strong> · '
    '<button onclick="openPage(\'piloto-movilidad\','
    '\'Piloto Movilidad ángulo aéreo diagonal 3D\')" '
    'style="background:none;border:0;color:var(--cyan);font-weight:800;'
    'cursor:pointer;padding:0;font-size:.92rem">'
    'Abrir a pantalla completa →</button></p></div>'
)

HERO_SCRIPT = (
    "// Portada: movilidad recuadro grande, solo animación al abrir\n"
    "(function(){const f=document.getElementById('hero-movilidad');"
    "if(!f||!PAGES['piloto-movilidad'])return;"
    "const bin=atob(PAGES['piloto-movilidad']);"
    "const bytes=new Uint8Array(bin.length);"
    "for(let i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i);"
    "const html=new TextDecoder().decode(bytes);"
    "const css='<style id=\"hero-solo-animacion\">" + SOLO_CSS + "</style>';"
    "f.srcdoc=html.replace('</head>',css+'</head>');})();\n"
)

REPO_SNIPPET = """<!-- Portada hero: recuadro movilidad grande, animación visible (2026-12-31)
     Hero a una columna en docs/index.html:
       .hero{grid-template-columns:1fr;gap:1.6rem}
     Sustituye el bloque .stage de movilidad (iframe 420px) por este:
     todo el ancho, aspect-ratio de la escena y, al cargar, estilo
     hero-solo-animacion inyectado same-origin para ver solo la
     animación por defecto, sin scroll. La demo va en marcha al abrir. -->
<div class="stage" data-marker="portada:movilidad-en-vez-de-pesos portada:movilidad-recuadro-grande"><h3>Movilidad viva, aprendiendo ahora</h3>
<iframe id="hero-movilidad" title="Piloto Movilidad 3D en vivo" src="libro/piloto-movilidad-3d.html" style="width:100%;height:auto;aspect-ratio:16/8.6;min-height:340px;border:0;border-radius:16px;background:#0a0d22;display:block" loading="eager" scrolling="no" onload="try{var d=this.contentDocument,s=d.createElement('style');s.id='hero-solo-animacion';s.textContent='__SOLO_CSS__';d.head.appendChild(s)}catch(e){}"></iframe>
<p style="margin:.8rem 0 0;color:var(--mut);font-size:.92rem">Red de 7 calles en ángulo aéreo diagonal, en marcha al abrir: predice la congestión y reescribe sus pesos episodio a episodio. <strong style="color:var(--ink)">R² sellado 0,986 · 14 bytes</strong></p></div>
""".replace("__SOLO_CSS__", SOLO_CSS)


def transform_preview(src):
    # Hero a una columna: recuadro a todo el ancho
    src = src.replace("grid-template-columns:1.05fr .95fr;gap:2.5rem",
                      "grid-template-columns:1fr;gap:1.6rem", 1)
    # CSS del iframe: aspect-ratio de la escena, sin alto fijo
    src = re.sub(r"#hero-movilidad\{[^}]*\}",
                 "#hero-movilidad{width:100%;height:auto;"
                 "aspect-ratio:16/8.6;min-height:340px;border:0;"
                 "border-radius:16px;background:#0a0d22;display:block}",
                 src, count=1)
    # Bloque stage del hero
    i = src.find('<div class="stage"')
    assert i >= 0, "sin stage en hero"
    j = src.find("</section>", i)
    assert j > i, "sin cierre de hero"
    src = src[:i] + HERO_PREVIEW + "\n" + src[j:]
    # Script de arranque: solo animación dentro del iframe
    for marker in ("// Portada: movilidad", "// Canvas vivo"):
        k = src.find(marker)
        if k >= 0:
            e = src.find("</script>", k)
            assert e > k
            src = src[:k] + HERO_SCRIPT + src[e:]
            break
    else:
        raise AssertionError("sin script del hero")
    return src


if __name__ == "__main__":
    out = os.path.join(HERE, "parche/docs/index.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write(REPO_SNIPPET)
    print("parche", out, len(REPO_SNIPPET.encode()))
