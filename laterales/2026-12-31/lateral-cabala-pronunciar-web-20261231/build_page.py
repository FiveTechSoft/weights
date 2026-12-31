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
canvas{width:min(640px,100%);height:auto;background:#f7f3ea;cursor:grab;touch-action:none}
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
#pronounce{font-size:17px;padding:9px 20px;background:#a41623;color:#fff;border-color:#a41623}
#pronounce:hover{background:#c11d2e}
</style></head><body>
<h1 id="title">Cábala de la Torá — el círculo de las 22 letras</h1>
<div class="wrap"><div class="stage">
<div><canvas id="cv" width="720" height="600"></canvas>
<p class="note" id="mousehelp"></p></div>
<div class="panel">
<div class="row langrow"><button id="lang-es" class="on">Español</button><button id="lang-en">English</button></div>
<div class="word" id="word"></div>
<div class="row"><button id="pronounce">🔊 Pronunciar</button>
<span class="note" id="pronstatus"></span></div>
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
let lang='es', hover=-1, origin={source:'hebrew',fromLang:'he',input:'חמה'};
const T=newTri(); GENESIS.forEach(w=>liveTri(T,w));
let lived=GENESIS.length, changed=0;
const presets=document.getElementById('presets');
const presetBtns=PRESET_LABELS.map(([heb,es,en])=>{
  const b=document.createElement('button');
  b.onclick=()=>{ origin={source:'dictionary',fromLang:lang,
    input:(lang==='es'?es:en)}; setWord(heb); };
  presets.appendChild(b); return [b,heb,es,en]; });
function setWord(w){ const ls=normWord(w); if(!ls.length) return;
  word=ls.join(''); t0=performance.now();
  document.getElementById('pronstatus').textContent='';
  renderPanel(); draw(performance.now()); }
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
  document.getElementById('pronounce').textContent=s.pronounce;
  document.getElementById('pronstatus').textContent='';
  document.getElementById('go').textContent=s.read;
  document.getElementById('live').textContent=s.live;
  document.getElementById('spin').textContent=spinning?s.stop:s.spin;
  const inp=document.getElementById('inp');
  inp.placeholder=s.placeholder; inp.setAttribute('aria-label',s.aria);
  document.getElementById('note').innerHTML=s.note;
  document.getElementById('mousehelp').textContent=s.mouse;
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
function speakWord(){
  const s=STR[lang], st=document.getElementById('pronstatus');
  if(typeof speechSynthesis==='undefined' ||
     typeof SpeechSynthesisUtterance==='undefined'){
    st.textContent=s.pronounceUnsupported; return; }
  const u=new SpeechSynthesisUtterance(pronounceText(word));
  u.lang='he-IL'; u.rate=0.75; u.pitch=1;
  let heVoice=null;
  try{ heVoice=(speechSynthesis.getVoices()||[])
    .find(v=>/^he/i.test(v.lang||''))||null; }catch(_){}
  if(heVoice) u.voice=heVoice;
  st.textContent=heVoice?s.pronouncing:s.pronounceNoVoice;
  speechSynthesis.cancel();
  speechSynthesis.speak(u); }
document.getElementById('pronounce').onclick=speakWord;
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

const GEO={cx:360,cy:300,R:208};
function letterPos(i,r){ const [x,y]=point(i,r);
  const ca=Math.cos(rot),sa=Math.sin(rot);
  return [GEO.cx+x*ca-y*sa, GEO.cy+x*sa+y*ca]; }
function canvasPos(e){ const rect=(cv.getBoundingClientRect?
    cv.getBoundingClientRect():{left:0,top:0,width:cv.width,height:cv.height});
  return [(e.clientX-rect.left)*cv.width/(rect.width||cv.width),
          (e.clientY-rect.top)*cv.height/(rect.height||cv.height)]; }
function letterAt(x,y){ for(let i=0;i<22;i++){
    const [X,Y]=letterPos(i,GEO.R+42);
    if(Math.hypot(x-X,y-Y)<=27) return i;
    const [x2,y2]=letterPos(i,GEO.R-16);
    if(Math.hypot(x-x2,y2-y2)<=18) return i; }
  return -1; }
let drag=null;
cv.addEventListener('pointerdown',e=>{ const [x,y]=canvasPos(e);
  drag={x,y,moved:0,ang:Math.atan2(y-GEO.cy,x-GEO.cx)};
  cv.style.cursor='grabbing';
  if(cv.setPointerCapture&&e.pointerId!==undefined)
    try{ cv.setPointerCapture(e.pointerId); }catch(_){} });
cv.addEventListener('pointermove',e=>{ const [x,y]=canvasPos(e);
  if(drag){ const ang=Math.atan2(y-GEO.cy,x-GEO.cx);
    let d=ang-drag.ang;
    if(d>Math.PI)d-=2*Math.PI; if(d<-Math.PI)d+=2*Math.PI;
    rot+=d; drag.ang=ang;
    drag.moved+=Math.hypot(x-drag.x,y-drag.y); drag.x=x; drag.y=y;
    draw(performance.now()); }
  else { const h=letterAt(x,y);
    if(h!==hover){ hover=h; cv.style.cursor=h>=0?'pointer':'grab';
      draw(performance.now()); } } });
function endDrag(e){ if(!drag) return;
  const wasClick=drag.moved<6; drag=null; cv.style.cursor='grab';
  if(wasClick){ const [x,y]=canvasPos(e), i=letterAt(x,y);
    if(i>=0 && normWord(word).length<16){
      origin={source:'hebrew',fromLang:'he',input:word+LETTERS[i]};
      setWord(word+LETTERS[i]);
      document.getElementById('inp').value=word; } } }
cv.addEventListener('pointerup',endDrag);
cv.addEventListener('pointerleave',()=>{ if(hover!==-1){ hover=-1;
  draw(performance.now()); } });
cv.addEventListener('wheel',e=>{ if(e.preventDefault)e.preventDefault();
  rot+=(e.deltaY||0)*0.0012; draw(performance.now()); },{passive:false});
function draw(now){
  const W=cv.width,H=cv.height,cx=GEO.cx,cy=GEO.cy,R=GEO.R;
  if(spinning) rot+=0.0022;
  const ca=Math.cos(rot),sa=Math.sin(rot);
  const RP=(i,r)=>{ const [x,y]=point(i,r);
    return [cx+x*ca-y*sa,cy+x*sa+y*ca]; };
  ctx.clearRect(0,0,W,H);
  // disco negro de la esfera, como en el video
  ctx.beginPath(); ctx.arc(cx,cy,R,0,7); ctx.fillStyle='#0d0d0f'; ctx.fill();
  ctx.beginPath(); ctx.arc(cx,cy,R,0,7);
  ctx.strokeStyle='rgba(255,255,255,.55)'; ctx.lineWidth=2; ctx.stroke();
  // red completa: las 231 puertas, bien visibles (telarana del video)
  ctx.lineWidth=1;
  for(let i=0;i<22;i++)for(let j=i+1;j<22;j++){
    const [x1,y1]=RP(i,R-16),[x2,y2]=RP(j,R-16);
    ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2);
    ctx.strokeStyle='rgba(235,230,220,.38)'; ctx.stroke(); }
  // radios centro -> cada letra
  ctx.lineWidth=1;
  for(let i=0;i<22;i++){ const [x,y]=RP(i,R-16);
    ctx.beginPath(); ctx.moveTo(cx,cy); ctx.lineTo(x,y);
    ctx.strokeStyle='rgba(235,230,220,.30)'; ctx.stroke(); }
  // anillos concentricos + anillo rojo grueso, encima de la red
  for(let i=0;i<9;i++){ ctx.beginPath(); ctx.arc(cx,cy,R-14-i*22,0,7);
    ctx.strokeStyle=i%3===1?'rgba(215,35,55,.95)':'rgba(255,255,255,.45)';
    ctx.lineWidth=i%3===1?8:1.6; ctx.stroke(); }
  ctx.beginPath(); ctx.arc(cx,cy,10,0,7); ctx.fillStyle='#f7f3ea'; ctx.fill();

  const ls=normWord(word), idx=ls.map(c=>LETTERS.indexOf(c));
  const P=idx.map(i=>RP(i,R-16));
  // conexiones de la letra bajo el raton con las de la palabra
  if(hover>=0){ const [hx,hy]=RP(hover,R-16);
    ctx.lineCap='round';
    for(const i of idx){ if(i===hover) continue;
      const [x,y]=RP(i,R-16);
      ctx.beginPath(); ctx.moveTo(hx,hy); ctx.lineTo(x,y);
      ctx.strokeStyle='rgba(255,209,102,.95)'; ctx.lineWidth=3; ctx.stroke(); }
    ctx.beginPath(); ctx.arc(hx,hy,15,0,7);
    ctx.strokeStyle='#ffd166'; ctx.lineWidth=3; ctx.stroke(); }
  // cuerdas de la palabra: SIEMPRE completas, blanco grueso con halo rojo
  ctx.lineCap='round'; ctx.lineJoin='round';
  if(P.length>1){
    ctx.beginPath(); ctx.moveTo(P[0][0],P[0][1]);
    for(let k=1;k<P.length;k++) ctx.lineTo(P[k][0],P[k][1]);
    ctx.strokeStyle='rgba(215,35,55,.85)'; ctx.lineWidth=8; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(P[0][0],P[0][1]);
    for(let k=1;k<P.length;k++) ctx.lineTo(P[k][0],P[k][1]);
    ctx.strokeStyle='#ffffff'; ctx.lineWidth=3.5; ctx.stroke();
    // punto de luz recorriendo las cuerdas (no las borra)
    const cycle=2600, ph=((now-t0)%cycle)/cycle;
    const total=P.length-1, upto=ph*total;
    const k=Math.min(total-1,Math.floor(upto)), f=upto-k;
    const x=P[k][0]+(P[k+1][0]-P[k][0])*f, y=P[k][1]+(P[k+1][1]-P[k][1])*f;
    ctx.beginPath(); ctx.arc(x,y,8,0,7); ctx.fillStyle='#ffd166'; ctx.fill();
    ctx.strokeStyle='#111'; ctx.lineWidth=2; ctx.stroke(); }
  // letras alrededor; las de la palabra en circulo negro con letra blanca
  ctx.textAlign='center'; ctx.textBaseline='middle';
  for(let i=0;i<22;i++){ const [X,Y]=RP(i,R+42);
    const c=LETTERS[i], hot=idx.includes(i);
    ctx.beginPath(); ctx.arc(X,Y,20,0,7);
    ctx.fillStyle=hot?'#111':(i===hover?'#ffd166':'#fff8e7'); ctx.fill();
    ctx.strokeStyle=hot?'#d72337':classColor(c);
    ctx.lineWidth=hot?3:2.2; ctx.stroke();
    ctx.fillStyle=hot?'#fff':classColor(c);
    ctx.font='700 28px Arial,"Noto Sans Hebrew",sans-serif';
    ctx.fillText(c,X,Y); }
  // nodos numerados de la palabra sobre la esfera
  P.forEach(([x,y],k)=>{ ctx.beginPath(); ctx.arc(x,y,11,0,7);
    ctx.fillStyle='#d72337'; ctx.fill(); ctx.strokeStyle='#fff';
    ctx.lineWidth=3; ctx.stroke();
    ctx.fillStyle='#fff'; ctx.font='700 12px system-ui';
    ctx.fillText(String(k+1),x,y); });
}
setLang('es'); draw(performance.now());
let rafOn=false;
function loop(now){ rafOn=true; draw(now); requestAnimationFrame(loop); }
requestAnimationFrame(loop);
setInterval(()=>{ draw(performance.now()); },500);
</script></body></html>
"""
out = html.replace("__CORE__", core).replace("__IDIOMAS__", idiomas)
dest = os.path.join(HERE, "parche/docs/libro/cabala-tora.html")
os.makedirs(os.path.dirname(dest), exist_ok=True)
open(dest, "w", encoding="utf-8").write(out)
print("pagina", len(out.encode()), "bytes ->", dest)
