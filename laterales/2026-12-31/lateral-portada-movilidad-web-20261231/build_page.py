#!/usr/bin/env python3
"""Portada: movilidad en vez de pesos vivos.

Genera parche/docs/index.html (bloque hero para el repo, iframe
a libro/piloto-movilidad-3d.html) y expone transform_preview()
para la vista previa (iframe srcdoc desde PAGES, sin duplicar
la demo). Idempotente.
"""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))

HERO_PREVIEW = (
    '<div class="stage" data-marker="portada:movilidad-en-vez-de-pesos">'
    '<h3>Movilidad viva, aprendiendo ahora</h3>\n'
    '<iframe id="hero-movilidad" title="Piloto Movilidad 3D en vivo" '
    'style="width:100%;height:420px;border:0;border-radius:16px;'
    'background:#0a0d22;display:block" loading="eager"></iframe>\n'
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
    "// Portada: movilidad en vez de pesos vivos, en marcha al abrir\n"
    "(function(){const f=document.getElementById('hero-movilidad');"
    "if(!f||!PAGES['piloto-movilidad'])return;"
    "const bin=atob(PAGES['piloto-movilidad']);"
    "const bytes=new Uint8Array(bin.length);"
    "for(let i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i);"
    "f.srcdoc=new TextDecoder().decode(bytes);})();\n"
)

REPO_SNIPPET = """<!-- Portada hero: movilidad en vez de pesos vivos (2026-12-31)
     Sustituye el bloque .stage de «Pesos vivos, reescribiéndose
     ahora» (canvas #live + barras peso 1..6) en docs/index.html.
     La demo va en marcha al abrir, sin clic. -->
<div class="stage" data-marker="portada:movilidad-en-vez-de-pesos"><h3>Movilidad viva, aprendiendo ahora</h3>
<iframe id="hero-movilidad" title="Piloto Movilidad 3D en vivo" src="libro/piloto-movilidad-3d.html" style="width:100%;height:420px;border:0;border-radius:16px;background:#0a0d22;display:block" loading="eager"></iframe>
<p style="margin:.8rem 0 0;color:var(--mut);font-size:.92rem">Red de 7 calles en ángulo aéreo diagonal, en marcha al abrir: predice la congestión y reescribe sus pesos episodio a episodio. <strong style="color:var(--ink)">R² sellado 0,986 · 14 bytes</strong></p></div>
"""


def transform_preview(src):
    # CSS: fuera #live/wbars, dentro hero-movilidad
    src = re.sub(r"#live\{[^}]*\}.*?\.fill\{[^}]*\}",
                 "#hero-movilidad{width:100%;height:420px;border:0;"
                 "border-radius:16px;background:#0a0d22;display:block}",
                 src, count=1, flags=re.S)
    # Hero stage: desde <div class="stage" hasta </section>
    i = src.find('<div class="stage"')
    assert i >= 0, "sin stage en hero"
    j = src.find("</section>", i)
    assert j > i, "sin cierre de hero"
    src = src[:i] + HERO_PREVIEW + "\n" + src[j:]
    # Script: fuera canvas de pesos, dentro arranque movilidad
    for marker in ("// Canvas vivo", "// Portada: movilidad"):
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
