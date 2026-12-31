#!/usr/bin/env python3
"""Genera parche/docs/libro/piloto-agrotech-3d.html desde la pagina
del invernadero realista (con el nombre WSPLang ya aplicado,
como en la vista previa), solo camara/dibujo: pitch hasta
1.52 rad (vista desde arriba), boton cenital, fondo de campo
cenital y centro de proyeccion adaptado. Nucleo intacto."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "lateral-invernadero-realista-web-20261231",
                    "parche/docs/libro/piloto-agrotech-3d.html")
page = open(BASE, encoding="utf-8").read().replace("WSP-Lang", "WSPLang")

def rep(old, new, n=1):
    global page
    assert page.count(old) == n, (old[:70], page.count(old))
    page = page.replace(old, new)

# boton cenital sobre el escenario + pista
rep(".hint{position:absolute;",
    ".cenital{position:absolute;right:14px;top:12px;margin:0;"
    "background:rgba(4,18,9,.78);color:#dff5df;border:1px solid var(--line);"
    "border-radius:999px;padding:.45rem .95rem;font-size:.9rem}\n"
    ".hint{position:absolute;")
rep('<div class="hint">Demo en marcha · arrastra para girar · rueda para acercar</div>',
    '<button id="cenital" class="cenital">Vista desde arriba</button>\n'
    '<div class="hint">Demo en marcha · arrastra para girar hasta verlo '
    'desde arriba · rueda para acercar</div>')
# limite de pitch: 1.05 -> 1.52 (87 grados, casi cenital)
rep("pitch=Math.max(0.08,Math.min(1.05,pitch+(e.clientY-drag.y)*0.005));",
    "pitch=Math.max(0.08,Math.min(1.52,pitch+(e.clientY-drag.y)*0.005));"
    "/* vista-desde-arriba: pitch hasta 1.52 rad */")
# boton: plano apaisado entero / vuelta a vista normal
rep('document.getElementById("pausa").onclick=function(){playing=!playing;',
    'document.getElementById("cenital").onclick=function(){userCam=true;'
    'if(pitch>1.4){pitch=0.34;yaw=-0.42;zoom=1;'
    'this.textContent="Vista desde arriba";}'
    'else{pitch=1.52;yaw=Math.PI/2;zoom=1;'
    'this.textContent="Vista normal";}};\n'
    'document.getElementById("pausa").onclick=function(){playing=!playing;')
# centro de proyeccion sube en cenital para que el plano quepa
rep("var s=zoom*560/(16+z2); return [W/2+x1*s,H*0.62-y2*s,z2,s];}",
    "var s=zoom*560/(16+z2),"
    "cen=Math.max(0,Math.min(1,(pitch-1.15)/0.37));"
    "return [W/2+x1*s,H*(0.62-0.12*cen)-y2*s,z2,s];}")
# fondo: cielo/montanas solo en vista baja; campo cenital en alta
rep("  /* cielo-fisico: degradado segun sol, horizonte calido */",
    "  var cenital=pitch>1.15; /* fondo-cenital por umbral */\n"
    "  if(!cenital){\n"
    "  /* cielo-fisico: degradado segun sol, horizonte calido */")
rep("  /* suelo interior: surcos segun sequedad */",
    "  }else{\n"
    "  /* campo-cenital: verde con franjas y caminos desde arriba */\n"
    "  c.fillStyle=\"#6f9a52\";c.fillRect(0,0,W,H);\n"
    "  for(var cf=0;cf<10;cf++)poly([[cf*140-80,0],[cf*140-10,0],"
    "[cf*140+190,H],[cf*140+120,H]],"
    "cf%2?\"rgba(84,134,58,.55)\":\"rgba(146,182,92,.45)\");\n"
    "  poly([[0,H*.46],[W,H*.40],[W,H*.47],[0,H*.53]],"
    "\"rgba(196,178,140,.85)\");\n"
    "  poly([[W*.44,0],[W*.50,0],[W*.56,H],[W*.50,H]],"
    "\"rgba(196,178,140,.70)\");\n"
    "  for(var ct=0;ct<26;ct++){var ctx2=rnd(ct*7.3)*W,cty=rnd(ct*3.9)*H;\n"
    "    ell([ctx2+5,cty+6],17,13,\"rgba(30,60,26,.35)\");\n"
    "    ell([ctx2,cty],16,13,\"rgba(52,105,55,.92)\");\n"
    "    ell([ctx2-5,cty-4],9,7,\"rgba(86,150,74,.92)\");}\n"
    "  }\n"
    "  /* suelo interior: surcos segun sequedad */")
# pantalla termica mas transparente en cenital: se ve el cultivo
rep('"rgba(235,240,225,.30)");',
    '"rgba(235,240,225,"+(cenital?0.10:0.30)+")");')
# primer plano desenfocado no tapa el plano cenital
rep("  /* primer-plano-desenfocado: hojas cercanas en las esquinas */\n"
    "  c.save();c.globalAlpha=0.55;",
    "  /* primer-plano-desenfocado: hojas cercanas en las esquinas */\n"
    "  if(!cenital){c.save();c.globalAlpha=0.55;")
rep('      "rgba(24,84,34,.85)");}\n  c.restore();',
    '      "rgba(24,84,34,.85)");}\n  c.restore();}')

out = os.path.join(HERE, "parche/docs/libro/piloto-agrotech-3d.html")
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w", encoding="utf-8").write(page)
print("pagina", len(page.encode()), "bytes")
