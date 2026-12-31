#!/usr/bin/env python3
"""Portada: flechas de ejemplos fuera del recuadro de animacion.

Genera parche/docs/index.html (instruccion exacta para el
repo) y expone transform_preview() para la vista previa.
Solo toca el bloque del recuadro: las flechas dejan de estar
superpuestas (position:absolute sobre el iframe) y pasan a
sendos carriles laterales en una fila flex, fuera del iframe.
Exige exactamente un bloque viejo.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

IFRAME = ('<iframe id="hero-ejemplo" title="Ejemplo WSPLang en vivo" '
          'style="width:100%;height:auto;aspect-ratio:16/8.6;'
          'min-height:340px;border:0;border-radius:16px;'
          'background:#0a0d22;display:block" loading="eager" '
          'scrolling="no"></iframe>')

BTN_OLD = ('style="position:absolute;top:50%;transform:translateY(-50%);'
           'z-index:5;width:52px;height:52px;border-radius:50%;'
           'border:1px solid rgba(255,255,255,.35);'
           'background:rgba(10,13,34,.72);color:#fff;font-size:2rem;'
           'line-height:1;cursor:pointer;backdrop-filter:blur(6px);'
           'box-shadow:0 6px 24px rgba(0,0,0,.45);{lado}"')
BTN_NEW = ('style="flex:0 0 auto;width:clamp(40px,6vw,52px);'
           'height:clamp(40px,6vw,52px);border-radius:50%;'
           'border:1px solid var(--line);background:var(--card2);'
           'color:var(--ink);font-size:2rem;line-height:1;'
           'cursor:pointer;box-shadow:0 6px 24px rgba(0,0,0,.25)"')

OLD = ('<div style="position:relative">' + IFRAME +
       '<button id="hero-prev" aria-label="Ejemplo anterior" '
       'title="Ejemplo anterior" ' +
       BTN_OLD.format(lado="left:14px") + '>‹</button>' +
       '<button id="hero-next" aria-label="Ejemplo siguiente" '
       'title="Ejemplo siguiente" ' +
       BTN_OLD.format(lado="right:14px") + '>›</button></div>')

NEW = ('<div style="display:flex;align-items:center;gap:.8rem">'
       '<button id="hero-prev" aria-label="Ejemplo anterior" '
       'title="Ejemplo anterior" ' + BTN_NEW + '>‹</button>'
       '<div style="position:relative;flex:1 1 auto;min-width:0">' +
       IFRAME + '</div>'
       '<button id="hero-next" aria-label="Ejemplo siguiente" '
       'title="Ejemplo siguiente" ' + BTN_NEW + '>›</button></div>')

PARCHE = """<!-- Portada: flechas fuera del recuadro (2026-12-31)
     En docs/index.html, en el bloque .stage de la portada,
     las flechas #hero-prev/#hero-next dejan de estar
     superpuestas sobre la animacion (position:absolute con
     left:14px/right:14px dentro del contenedor relativo del
     iframe). El bloque pasa a una fila flex:
       <div style="display:flex;align-items:center;gap:.8rem">
         <button id="hero-prev" ... style="flex:0 0 auto;
           width:clamp(40px,6vw,52px);height:clamp(40px,6vw,52px);
           border-radius:50%;border:1px solid var(--line);
           background:var(--card2);color:var(--ink);font-size:2rem;
           line-height:1;cursor:pointer;
           box-shadow:0 6px 24px rgba(0,0,0,.25)">‹</button>
         <div style="position:relative;flex:1 1 auto;min-width:0">
           <iframe id="hero-ejemplo" ...></iframe></div>
         <button id="hero-next" ... (mismo estilo)>›</button>
       </div>
     Asi cada flecha vive en su carril lateral, fuera del
     recuadro de animacion, sin solaparlo. Ids, aria-labels,
     JS de ejemplos, titulo, descripcion y contador intactos.
-->
"""


def transform_preview(src):
    n = src.count(OLD)
    assert n == 1, f"bloque recuadro viejo: {n} (esperado 1)"
    assert src.count(NEW) == 0, "bloque nuevo ya presente"
    return src.replace(OLD, NEW, 1)


if __name__ == "__main__":
    destino = os.path.join(HERE, "parche", "docs", "index.html")
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    open(destino, "w", encoding="utf-8").write(PARCHE)
    print("parche ok", destino, len(PARCHE.encode()), "bytes")
