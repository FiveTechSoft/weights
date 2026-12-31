"""Genera ajedrez-realista.html con las 64 casillas pintadas
encima del marco: capas separadas (marco, luego casillas) para
que el orden por profundidad no tape media tabla con el color
del marco. Nucleo byte-identico; solo dibujo. Determinista."""
import os
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "..", "lateral-gaming-titulo-web-20261231",
                        "parche/docs/libro/ajedrez-realista.html"),
           encoding="utf-8").read()

old = (' face([[F,-F,0],[F,F,0],[F,F,-0.32],[F,-F,-0.32]],"#3d2513");\n'
       ' for(let r=0;r<8;r++)for(let f=0;f<8;f++){')
new = (' face([[F,-F,0],[F,F,0],[F,F,-0.32],[F,-F,-0.32]],"#3d2513");\n'
       ' flush(); // capa del marco: nunca tapa las casillas\n'
       ' for(let r=0;r<8;r++)for(let f=0;f<8;f++){')
assert src.count(old) == 1, old
src = src.replace(old, new)

out = os.path.join(here, "parche/docs/libro/ajedrez-realista.html")
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w", encoding="utf-8").write(src)
print("bytes", len(src.encode()))
