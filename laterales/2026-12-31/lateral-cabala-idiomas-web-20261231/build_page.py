#!/usr/bin/env python3
"""Genera parche/docs/libro/cabala-tora.html: core intacto +
idiomas.js (ES/EN) + interfaz bilingüe."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
core = open(os.path.join(HERE, "core.js"), encoding="utf-8").read()
idiomas = open(os.path.join(HERE, "idiomas.js"), encoding="utf-8").read()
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
button.on{background:#a41623;color:#fff;border-color:#a41623}
input{font-size:20px;padding:7px 12px;border:1px solid #cbbf9f;border-radius:10px;width:200px}
.madre{color:#9a6b00;font-weight:800}.doble{color:#a41623;font-weight:800}.simple{color:#24506b;font-weight:800}
.note{font-size:13px;color:#6b6455;line-height:1.5}
.origin{font-size:14px;color:#6b6455}
.langrow{text-align:right}
</style></head><body>
<h1 id="title">Cábala de la Torá — el círculo de las 22 letras</h1>
<div class="wrap"><div class="stage">
<canvas id="cv" width="720" height="600"></canvas>
<div class="panel">
<div class="row langrow"><button id="lang-es" class="on">Español</button><button id="lang-en">English</button></div>
<div class="word" id="word"></div>
<div class="gem" id="gem"></div>
<div class="row origin" id="origin"></div>
<div class="row" id="breakdown"></div>
<div class="row" id="geom"></div>
<div class="row" id="conn"></div>
<div class="row" id="weights"></div>
<div class="row" id="presets"></div>
<div class="row"><input id="inp" value="חמה" aria-label="Palabra en español, inglés o hebreo">
<button id="go">Leer palabra</button><button id="live">Vivir palabra</button>
<button id="spin">Girar</button></div>
<p class="note" id="note"></p>
</div></div></div>
<script>
__CORE__
__IDIOMAS__
const cv=document.getElementById('cv'), ctx=cv.getContext('2d');
let word='חמה', t0=performance.now(), spinning=false, rot=0;
let lang='es', origin={source:'hebrew',fromLang:'he',input:'חמה'};
const T=newTri(); GENESIS.forEach(w=>liveTri(T,w));
let lived=GENESIS.length, changed=0;
const presets=document.getElementById('presets');
const presetBtns=PRESET_LABELS.map(([heb,es,en])=>{
  const b=document.createElement('button');
  b.onclick=()=>{ origin={source:'dictionary',fromLang:lang,
    input:(lang==='es'?es:en)}; setWord(heb); };
  presets.appendChild(b); return [b,heb,es,en]; });
function setWord(w){ const ls=normWord(w); if(!ls.length) return;
  word=ls.join(''); t0=performance.now(); renderPanel(); }
function readInput(){
  const r=resolveWord(document.getElementById('inp').value, lang);
  if(!r.hebrew) return; origin=r; setWord(r.hebrew); }
function classColor(c){ const k=letterClass(c);
  return k==='madre'?'#9a6b00':(k==='doble'?'#a41623':'#24506b'); }
function setLang(l){ lang=l; const s=STR[lang];
  document.documentElement.lang=lang;
  document.title=s.title+' · WSPLang';
  document.getElementById('title').textContent=s.title;
  document.getElementById('lang-es').className=lang==='es'?'on':'';
  document.getElementById('lang-en').className=lang==='en'?'on':'';
  document.getElementById('go').textContent=s.read;
  document.getElementById('live').textContent=s.live;
  document.getElementById('spin').textContent=spinning?s.stop:s.spin;
  const inp=document.getElementById('inp');
  inp.placeholder=s.placeholder; inp.setAttribute('aria-label',s.aria);
  document.getElementById('note').innerHTML=s.note;
  presetBtns.forEach(([b,heb,es,en])=>{
    b.textContent=heb+' · '+(lang==='es'?es:en); });
  renderPanel(); }
function renderPanel(){
  const s=STR[lang];
  const g=wordGeometry(word), cn=connections(word);
  document.getElementById('word').textContent=word;
  document.getElementById('gem').textContent=s.gematria+' '+g.gematria;
  const originTxt = origin.source==='dictionary'
    ? s.originFrom+' «'+origin.input+'» ('+origin.fromLang.toUpperCase()+') · '+s.originDict
    : origin.source==='transliteration'
    ? s.originFrom+' «'+origin.input+'» · '+s.originTrans
    : s.originHebrew;
  document.getElementById('origin').textContent=originTxt;
  const names = lang==='es' ? NAMES : NAMES_EN;
  document.getElementById('breakdown').innerHTML=g.letters.map(c=>
    '<span class="tag"><b style="font-size:19px">'+c+'</b> '+names[LETTERS.indexOf(c)]+
    ' · '+VALUES[LETTERS.indexOf(c)]+' · <span class="'+letterClass(c)+'">'+
    (lang==='es'?letterClass(c):CLASS_EN[letterClass(c)])+'</span></span>').join('');
  document.getElementById('geom').innerHTML='<b>'+s.geometry+':</b> '+s.perimeter+' '+
    g.perimeter.toFixed(3)+' · '+s.area+' '+g.area.toFixed(3)+
    ' ('+s.unit+') · '+s.gatesWord+': '+cn.pairs.join(' ');
  document.getElementById('conn').innerHTML='<b>'+s.root+':</b> '+cn.root+
    (cn.sameRoot.length?' · '+s.sameRoot+': '+cn.sameRoot.join(' '):'')+
    '<br><b>'+s.shared+':</b> '+(cn.shared.join(' ')||'—')+
    '<br><b>'+s.twins+' ('+g.gematria+'):</b> '+(cn.twins.join(' ')||'—');
  const idx=g.idx, perm=[...idx].reverse();
  document.getElementById('weights').innerHTML='<b>'+s.weights+':</b> '+lived+
    ' '+s.lived+' · '+s.scores+' '+triScore(T,idx).toFixed(2)+
    ' / '+triScore(T,perm).toFixed(2)+' '+s.vsShuffled+
    (changed?' · '+s.rewritten+': '+changed:'');
}
document.getElementById('go').onclick=readInput;
document.getElementById('inp').addEventListener('keydown',e=>{
  if(e.key==='Enter') readInput(); });
document.getElementById('live').onclick=()=>{ const before=T.reduce((a,b)=>a+b,0);
  liveTri(T,word); lived++; changed+=Math.round(T.reduce((a,b)=>a+b,0)-before);
  renderPanel(); };
document.getElementById('spin').onclick=e=>{ spinning=!spinning;
  e.target.textContent=spinning?STR[lang].stop:STR[lang].spin; };
document.getElementById('lang-es').onclick=()=>setLang('es');
document.getElementById('lang-en').onclick=()=>setLang('en');
function draw(now){
  const W=cv.width,H=cv.height,cx=W/2,cy=H/2,R=225;
  if(spinning) rot+=0.0022;
  ctx.clearRect(0,0,W,H);
  ctx.beginPath(); ctx.arc(cx,cy,R,0,7); ctx.fillStyle='#111'; ctx.fill();
  for(let i=0;i<9;i++){ ctx.beginPath(); ctx.arc(cx,cy,R-14-i*22,0,7);
    ctx.strokeStyle=i%3===1?'rgba(200,30,45,.85)':'rgba(255,255,255,.28)';
    ctx.lineWidth=i%3===1?7:1.4; ctx.stroke(); }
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
  if(P.length>1){ const k=Math.min(P.length-2,Math.floor(upto)), f=upto-k;
    const x=P[k][0]+(P[k+1][0]-P[k][0])*f, y=P[k][1]+(P[k+1][1]-P[k][1])*f;
    ctx.beginPath(); ctx.arc(x,y,7,0,7); ctx.fillStyle='#ffd166'; ctx.fill(); }
  ctx.textAlign='center'; ctx.textBaseline='middle';
  for(let i=0;i<22;i++){ const [x,y]=point(i,R+34);
    const ca=Math.cos(rot),sa=Math.sin(rot);
    const X=cx+x*ca-y*sa, Y=cy+x*sa+y*ca, c=LETTERS[i], hot=idx.includes(i);
    if(hot){ ctx.beginPath(); ctx.arc(X,Y,19,0,7); ctx.fillStyle='#111'; ctx.fill();
      ctx.fillStyle='#fff'; }
    else ctx.fillStyle=classColor(c);
    ctx.font='700 24px system-ui'; ctx.fillText(c,X,Y); }
  P.forEach(([x,y],k)=>{ ctx.beginPath(); ctx.arc(x,y,9,0,7);
    ctx.fillStyle='#a41623'; ctx.fill(); ctx.strokeStyle='#fff';
    ctx.lineWidth=2.5; ctx.stroke();
    ctx.fillStyle='#fff'; ctx.font='700 11px system-ui';
    ctx.fillText(String(k+1),x,y); });
  requestAnimationFrame(draw);
}
setLang('es'); requestAnimationFrame(draw);
</script></body></html>
"""
out = html.replace("__CORE__", core).replace("__IDIOMAS__", idiomas)
dest = os.path.join(HERE, "parche/docs/libro/cabala-tora.html")
os.makedirs(os.path.dirname(dest), exist_ok=True)
open(dest, "w", encoding="utf-8").write(out)
print("pagina", len(out.encode()), "bytes ->", dest)
