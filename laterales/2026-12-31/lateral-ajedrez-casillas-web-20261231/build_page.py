"""Genera ajedrez-realista.html con las casillas bien coloreadas:
paridad correcta (a1 oscura, h1 clara), clara #f7ead0 y oscura
#8a5a33 separadas del marco #4a2c17, rejilla marcada y sombra
suave. Nucleo byte-identico; solo dibujo. Determinista."""
import os
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "..", "lateral-solo-titulo-web-20261231",
                        "parche/docs/libro/ajedrez-realista.html"),
           encoding="utf-8").read()

reps = [
    # colores: clara calida y oscura nogal, lejos del marco
    ('const SQ_LIGHT="#f6e3b4",SQ_DARK="#6e3b1e"; // 32 claras, 32 oscuras',
     'const SQ_LIGHT="#f7ead0",SQ_DARK="#8a5a33"; // 32 claras, 32 oscuras\n'
     'const SQ_FRAME="#4a2c17"; // marco distinto de la casilla oscura'),
    # paridad correcta: a1 oscura, h1 clara
    ("const x=f-4,y=r-4,light=(r+f)%2===0;",
     "const x=f-4,y=r-4,light=(r+f)%2===1; // a1 oscura, h1 clara"),
    # marco mas oscuro que la casilla oscura
    ('face([[-F,-F,0],[F,-F,0],[F,F,0],[-F,F,0]],"#5d3a22");',
     'face([[-F,-F,0],[F,-F,0],[F,F,0],[-F,F,0]],SQ_FRAME);'),
    ('face([[-F,F,0],[F,F,0],[F,F,-0.32],[-F,F,-0.32]],"#3f2716");',
     'face([[-F,F,0],[F,F,0],[F,F,-0.32],[-F,F,-0.32]],"#33200f");'),
    ('face([[F,-F,0],[F,F,0],[F,F,-0.32],[F,-F,-0.32]],"#4c2f1b");',
     'face([[F,-F,0],[F,F,0],[F,F,-0.32],[F,-F,-0.32]],"#3d2513");'),
    # rejilla mas marcada para leer cada casilla
    ('line3([i-4,-4,0.002],[i-4,4,0.002],"rgba(43,24,10,.55)",i%8?1:2.4);',
     'line3([i-4,-4,0.002],[i-4,4,0.002],"rgba(43,24,10,.72)",i%8?1.2:2.6);'),
    ('line3([-4,i-4,0.002],[4,i-4,0.002],"rgba(43,24,10,.55)",i%8?1:2.4);}',
     'line3([-4,i-4,0.002],[4,i-4,0.002],"rgba(43,24,10,.72)",i%8?1.2:2.6);}'),
    # coordenadas en el color de la casilla clara
    ('ctx.fillStyle="#f6e3b4";ctx.font="bold 13px system-ui";',
     'ctx.fillStyle=SQ_LIGHT;ctx.font="bold 13px system-ui";'),
    # sombra de pieza suave: no ensucia el color de la casilla
    ('ctx.fillStyle="rgba(30,16,8,.38)";ctx.fill();',
     'ctx.fillStyle="rgba(30,16,8,.22)";ctx.fill();'),
]
for old, new in reps:
    assert old in src, old
    assert src.count(old) == 1, old
    src = src.replace(old, new)

out = os.path.join(here, "parche/docs/libro/ajedrez-realista.html")
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w", encoding="utf-8").write(src)
print("bytes", len(src.encode()))
