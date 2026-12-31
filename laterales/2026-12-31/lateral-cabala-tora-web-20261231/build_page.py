#!/usr/bin/env python3
"""Genera parche/docs/libro/cabala-tora.html con core.js embebido."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
core = open(os.path.join(HERE, "core.js"), encoding="utf-8").read()
html = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cábala de la Torá — el círculo de las 22 letras · WSPLang</title>
<style>
body{margin:0;background:#f7f3ea;color:#1c1a16;font-family:system-ui,sans-serif}
h1{font-size:20px;margin:14px 18px 4px}
.wrap{max-width:1180px;margin:0 auto;padding:8px 14px 22px}
.stage{display:flex;gap:18px;flex-wrap:wrap;align-items:flex-start}
canvas{width:min(640px,100%);height:auto;background:#f7f3ea}
.panel{flex:1;min-width:270px;background:#fff;border:1px solid #e3dccb;border-radius:14px;padding:16px 18px;box-shadow:0 10px 30px #0001}
.word{font-size:54px;font-weight:800;line-height:1.1}
.gem{font-size:20px;color:#a41623;font-weight:800}
.row{margin:8px 0;font-size:15px;line-height:1.55}
.tag{display:inline-block;border:1px solid #d8d0ba;border-radius:999px;padding:2px 10px;margin:2px;font-size:14px;background:#fbf8f0}
button{border:1px solid #cbbf9f;background:#fff;border-radius:999px;padding:7px 14px;font-weight:700;cursor:pointer;margin:3px}
button:hover{background:#f3ead2}
input{font-size:20px;padding:7px 12px;border:1px solid #cbbf9f;border-radius:10px;width:170px}
.madre{color:#9a6b00;font-weight:800}.doble{color:#a41623;font-weight:800}.simple{color:#24506b;font-weight:800}
.note{font-size:13px;color:#6b6455;line-height:1.5}
</style></head><body>
<h1>Cábala de la Torá — el círculo de las 22 letras</h1>
<div class="wrap"><div class="stage">
<canvas id="cv" width="720" height="600"></canvas>
<div class="panel">
<div class="word" id="word"></div>
<div class="gem" id="gem"></div>
<div class="row" id="breakdown"></div>
<div class="row" id="geom"></div>
<div class="row" id="conn"></div>
<div class="row" id="weights"></div>
<div class="row" id="presets"></div>
<div class="row"><input id="inp" value="חמה" aria-label="Palabra en hebreo">
<button id="go">Leer palabra</button><button id="live">Vivir palabra</button>
<button id="spin">Girar</button></div>
<p class="note">Séfer Yetzirá: <span class="madre">3 madres</span> (א מ ש),
<span class="doble">7 dobles</span> (ב ג ד כ פ ר ת),
<span class="simple">12 simples</span> · 231 puertas entre pares de letras.
Geometría, guematría y estadística de letras: no afirmamos lectura
cabalística alguna. Los pesos de trigramas viven Génesis 1 y se
reescriben al vivir palabras, sin entrenamiento costoso.</p>
</div></div></div>
<script>
__CORE__
const cv=document.getElementById('cv'), ctx=cv.getContext('2d');
let word='חמה', t0=performance.now(), spinning=false, rot=0;
const T=newTri(); GENESIS.forEach(w=>liveTri(T,w));
let lived=GENESIS.length, changed=0;
const PRESETS=['חמה','בראשית','אור','שלום','תורה','חיים','אהבה','יצירה','אלהים','שבת'];
const presets=document.getElementById('presets');
PRESETS.forEach(w=>{ const b=document.createElement('button'); b.textContent=w;
  b.onclick=()=>setWord(w); presets.appendChild(b); });
function setWord(w){ const ls=normWord(w); if(!ls.length) return;
  word=ls.join(''); t0=performance.now(); renderPanel(); }
function classColor(c){ const k=letterClass(c);
  return k==='madre'?'#9a6b00':(k==='doble'?'#a41623':'#24506b'); }
function renderPanel(){
  const g=wordGeometry(word), cn=connections(word);
  document.getElementById('word').textContent=word;
  document.getElementById('gem').textContent='Guematría '+g.gematria;
  document.getElementById('breakdown').innerHTML=g.letters.map(c=>
    '<span class="tag"><b style="font-size:19px">'+c+'</b> '+NAMES[LETTERS.indexOf(c)]+
    ' · '+VALUES[LETTERS.indexOf(c)]+' · <span class="'+letterClass(c)+'">'+
    letterClass(c)+'</span></span>').join('');
  document.getElementById('geom').innerHTML='<b>Geometría:</b> perímetro de cuerdas '+
    g.perimeter.toFixed(3)+' · área '+g.area.toFixed(3)+
    ' (círculo unidad) · puertas de la palabra: '+cn.pairs.join(' ');
  document.getElementById('conn').innerHTML='<b>Raíz aprox.:</b> '+cn.root+
    (cn.sameRoot.length?' · misma raíz: '+cn.sameRoot.join(' '):'')+
    '<br><b>Comparten letras:</b> '+(cn.shared.join(' ')||'—')+
    '<br><b>Gemelas de guematría ('+g.gematria+'):</b> '+(cn.twins.join(' ')||'—');
  const idx=g.idx, perm=[...idx].reverse();
  document.getElementById('weights').innerHTML='<b>Pesos vivos:</b> '+lived+
    ' palabras vividas · esta palabra puntúa '+triScore(T,idx).toFixed(2)+
    ' frente a '+triScore(T,perm).toFixed(2)+' revuelta'+
    (changed?' · pesos reescritos en esta sesión: '+changed:'');
}
document.getElementById('go').onclick=()=>setWord(document.getElementById('inp').value);
document.getElementById('live').onclick=()=>{ const before=T.reduce((a,b)=>a+b,0);
  liveTri(T,word); lived++; changed+=Math.round(T.reduce((a,b)=>a+b,0)-before);
  renderPanel(); };
document.getElementById('spin').onclick=e=>{ spinning=!spinning;
  e.target.textContent=spinning?'Parar':'Girar'; };
function draw(now){
  const W=cv.width,H=cv.height,cx=W/2,cy=H/2,R=225;
  if(spinning) rot+=0.0022;
  ctx.clearRect(0,0,W,H);
  // disco negro con anillos rojos concéntricos, como en la captura
  ctx.beginPath(); ctx.arc(cx,cy,R,0,7); ctx.fillStyle='#111'; ctx.fill();
  for(let i=0;i<9;i++){ ctx.beginPath(); ctx.arc(cx,cy,R-14-i*22,0,7);
    ctx.strokeStyle=i%3===1?'rgba(200,30,45,.85)':'rgba(255,255,255,.28)';
    ctx.lineWidth=i%3===1?7:1.4; ctx.stroke(); }
  // red fina de puertas (231 pares, tenues)
  ctx.strokeStyle='rgba(255,255,255,.10)'; ctx.lineWidth=1;
  for(let i=0;i<22;i++)for(let j=i+1;j<22;j++){
    const [x1,y1]=point(i,R-16),[x2,y2]=point(j,R-16);
    const ca=Math.cos(rot),sa=Math.sin(rot);
    ctx.beginPath();
    ctx.moveTo(cx+x1*ca-y1*sa,cy+x1*sa+y1*ca);
    ctx.lineTo(cx+x2*ca-y2*sa,cy+x2*sa+y2*ca); ctx.stroke(); }
  const ls=normWord(word), idx=ls.map(c=>LETTERS.indexOf(c));
  const P=idx.map(i=>{ const [x,y]=point(i,R-16);
    const ca=Math.cos(rot),sa=Math.sin(rot);
    return [cx+x*ca-y*sa,cy+x*sa+y*ca]; });
  // cuerdas de la palabra, dibujándose en secuencia y en bucle
  const cycle=2600, ph=((now-t0)%cycle)/cycle;
  const total=Math.max(1,P.length-1), upto=ph*total;
  ctx.lineCap='round';
  for(let k=0;k+1<P.length;k++){
    const f=Math.min(1,Math.max(0,upto-k)); if(f<=0) continue;
    ctx.beginPath(); ctx.moveTo(P[k][0],P[k][1]);
    ctx.lineTo(P[k][0]+(P[k+1][0]-P[k][0])*f,P[k][1]+(P[k+1][1]-P[k][1])*f);
    ctx.strokeStyle='#fff'; ctx.lineWidth=3; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(P[k][0],P[k][1]);
    ctx.lineTo(P[k][0]+(P[k+1][0]-P[k][0])*f,P[k][1]+(P[k+1][1]-P[k][1])*f);
    ctx.strokeStyle='rgba(200,30,45,.55)'; ctx.lineWidth=1.4; ctx.stroke(); }
  // pulso viajero
  if(P.length>1){ const k=Math.min(P.length-2,Math.floor(upto)), f=upto-k;
    const x=P[k][0]+(P[k+1][0]-P[k][0])*f, y=P[k][1]+(P[k+1][1]-P[k][1])*f;
    ctx.beginPath(); ctx.arc(x,y,7,0,7); ctx.fillStyle='#ffd166'; ctx.fill(); }
  // letras alrededor; las de la palabra en disco negro, como en la captura
  ctx.textAlign='center'; ctx.textBaseline='middle';
  for(let i=0;i<22;i++){ const [x,y]=point(i,R+34);
    const ca=Math.cos(rot),sa=Math.sin(rot);
    const X=cx+x*ca-y*sa, Y=cy+x*sa+y*ca, c=LETTERS[i], hot=idx.includes(i);
    if(hot){ ctx.beginPath(); ctx.arc(X,Y,19,0,7); ctx.fillStyle='#111'; ctx.fill();
      ctx.fillStyle='#fff'; }
    else ctx.fillStyle=classColor(c);
    ctx.font='700 24px system-ui'; ctx.fillText(c,X,Y); }
  // nodos de la palabra sobre el anillo
  P.forEach(([x,y],k)=>{ ctx.beginPath(); ctx.arc(x,y,9,0,7);
    ctx.fillStyle='#a41623'; ctx.fill(); ctx.strokeStyle='#fff';
    ctx.lineWidth=2.5; ctx.stroke();
    ctx.fillStyle='#fff'; ctx.font='700 11px system-ui';
    ctx.fillText(String(k+1),x,y); });
  requestAnimationFrame(draw);
}
renderPanel(); requestAnimationFrame(draw);
</script></body></html>
"""
out = html.replace("__CORE__", core)
dest = os.path.join(HERE, "parche/docs/libro/cabala-tora.html")
os.makedirs(os.path.dirname(dest), exist_ok=True)
open(dest, "w", encoding="utf-8").write(out)
print("pagina", len(out.encode()), "bytes")
