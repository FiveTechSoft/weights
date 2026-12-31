"""Genera ajedrez-realista.html con tablero completo: encuadre con
margen, 64 casillas claras/oscuras de contraste fuerte, rejilla y
coordenadas. Nucleo byte-identico; solo dibujo. Determinista."""
import os
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "..", "lateral-ajedrez-realista-web-20261231",
                        "parche/docs/libro/ajedrez-realista.html"),
           encoding="utf-8").read()

# Camara inicial: tablero entero con margen en 860x560.
old_cam = "let yaw=-0.65,pitch=0.92,SCALE=52,CX=430,CY=340;"
new_cam = "let yaw=-0.5,pitch=0.95,SCALE=48,CX=430,CY=300;"
assert old_cam in src
src = src.replace(old_cam, new_cam)

old_board = """function board(){
 // marco de madera
 const F=4.55;
 face([[-F,-F,0],[F,-F,0],[F,F,0],[-F,F,0]],"#5d3a22");
 face([[-F,F,0],[F,F,0],[F,F,-0.32],[-F,F,-0.32]],"#3f2716");
 face([[F,-F,0],[F,F,0],[F,F,-0.32],[F,-F,-0.32]],"#4c2f1b");
 for(let r=0;r<8;r++)for(let f=0;f<8;f++){
  const x=f-4,y=r-4,light=(r+f)%2===0;
  face([[x,y,0.001],[x+1,y,0.001],[x+1,y+1,0.001],[x,y+1,0.001]],
       light?"#ecd7ae":"#9a6544");}
 flush();}"""
new_board = """const SQ_LIGHT="#f6e3b4",SQ_DARK="#6e3b1e"; // 32 claras, 32 oscuras
function line3(a,b,color,w){const p=proj(a[0],a[1],a[2]),
 q=proj(b[0],b[1],b[2]);ctx.beginPath();ctx.moveTo(p[0],p[1]);
 ctx.lineTo(q[0],q[1]);ctx.strokeStyle=color;ctx.lineWidth=w||1.4;
 ctx.stroke();}
function board(){
 // Tablero completo: marco de madera y las 64 casillas enteras,
 // claras y oscuras con contraste fuerte, rejilla y coordenadas.
 const F=4.55;
 face([[-F,-F,0],[F,-F,0],[F,F,0],[-F,F,0]],"#5d3a22");
 face([[-F,F,0],[F,F,0],[F,F,-0.32],[-F,F,-0.32]],"#3f2716");
 face([[F,-F,0],[F,F,0],[F,F,-0.32],[F,-F,-0.32]],"#4c2f1b");
 for(let r=0;r<8;r++)for(let f=0;f<8;f++){
  const x=f-4,y=r-4,light=(r+f)%2===0;
  face([[x,y,0.001],[x+1,y,0.001],[x+1,y+1,0.001],[x,y+1,0.001]],
       light?SQ_LIGHT:SQ_DARK);}
 flush();
 // rejilla entre casillas y borde interior del area de juego
 for(let i=0;i<=8;i++){
  line3([i-4,-4,0.002],[i-4,4,0.002],"rgba(43,24,10,.55)",i%8?1:2.4);
  line3([-4,i-4,0.002],[4,i-4,0.002],"rgba(43,24,10,.55)",i%8?1:2.4);}
 // coordenadas a-h y 1-8 sobre el marco
 ctx.fillStyle="#f6e3b4";ctx.font="bold 13px system-ui";
 ctx.textAlign="center";ctx.textBaseline="middle";
 for(let f=0;f<8;f++){const p=proj(f-3.5,4.28,0);
  ctx.fillText("abcdefgh"[f],p[0],p[1]);}
 for(let r=0;r<8;r++){const p=proj(-4.28,r-3.5,0);
  ctx.fillText(String(r+1),p[0],p[1]);}}"""
assert old_board in src
src = src.replace(old_board, new_board)
src = src.replace(
    "Piezas Staunton torneadas en 3D — peón, torre almenada,",
    "Tablero completo de 64 casillas claras y oscuras con piezas\n"
    "Staunton torneadas en 3D — peón, torre almenada,")
out = os.path.join(here, "parche/docs/libro/ajedrez-realista.html")
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w", encoding="utf-8").write(src)
print("bytes", len(src.encode()))
