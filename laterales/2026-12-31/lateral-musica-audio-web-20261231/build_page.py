#!/usr/bin/env python3
import os
HERE=os.path.dirname(os.path.abspath(__file__))
core=open(os.path.join(HERE,'core.js'),encoding='utf-8').read()
html='''<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Música clásica que se vuelve más inteligente — WSPLang</title>
<style>
body{margin:0;background:#0b0e1a;color:#eef;font-family:system-ui,sans-serif}
h1{font-size:clamp(20px,3.4vw,34px);margin:14px 18px 6px}
.wrap{max-width:1150px;margin:0 auto;padding:0 14px 18px}
canvas{width:100%;height:auto;display:block;border-radius:18px;background:#12162b}
.bar{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}
button{background:#1d2447;color:#eef;border:1px solid #46508c;border-radius:999px;padding:8px 14px;cursor:pointer}
button.on{background:#ff7eb6;color:#20102a;border-color:#ff7eb6;font-weight:700}
#snd{background:#ff7eb6;color:#20102a;border-color:#ff7eb6;font-size:19px;font-weight:800;padding:13px 24px;box-shadow:0 4px 22px rgba(255,126,182,.45)}
#snd.on{background:#7ee0a3;border-color:#7ee0a3}
.chip{background:#171d3d;border:1px solid #333d75;border-radius:12px;padding:8px 12px;font-size:14px}
small{color:#aab3d9}
</style></head><body>
<h1>Música clásica que se vuelve más inteligente</h1>
<div class="wrap">
<canvas id="cv" width="1100" height="560"></canvas>
<div class="bar" id="emos"></div>
<div class="bar">
<button id="snd">🔊 Escuchar</button>
<button id="live">Vivir 20 frases</button>
<span class="chip" id="info"></span>
</div>
<small><strong>Pulsa «Escuchar» o toca la demo:</strong> sonará una confirmación inmediata
y después la melodía. Empieza con una escala sencilla y gana inteligencia viviendo frases: escala completa,
cambios de acorde, espacios y saltos, modulaciones y emociones. Reescribe sus 63 pesos
(252 bytes) en fórmula cerrada, sin gradientes. Deducción sellada 79,5 % en 4.160 pasos
nunca vividos frente a 22,4 % revuelto. Ley clásica en miniatura, datos simulados declarados.</small>
</div>
<script>
__CORE__
var cv=document.getElementById('cv'),ctx=cv.getContext('2d');
var L=new Learner(),rng=mulberry32(4242),val=sealedRows(777000,60);
var thresholds=[0.35,0.50,0.62,0.72];
var STAGES=['escala sencilla','escala completa','cambios de acorde','espacios y saltos','modulación y emoción'];
var emo=0,keyShift=0,bar=0,state=newState(0),notes=[],audio=null,master=null,soundOn=false,audioNotes=0,frame=0,lastNote=0;
var MAJ=[0,2,4,5,7,9,11],MIN=[0,2,3,5,7,8,10];
function midi(deg){var sc=EMO[emo].mode?MAJ:MIN;return 57+keyShift+sc[deg%7]+12*Math.floor(deg/7)}
function freq(m){return 440*Math.pow(2,(m-69)/12)}
function play(m,vel,dur,when){if(!audio||!soundOn||audio.state!=='running')return;
 var t=audio.currentTime+(when||0),peak=Math.max(0.16,Math.min(0.62,vel*0.58));
 var g=audio.createGain();g.gain.setValueAtTime(0.0001,t);
 g.gain.exponentialRampToValueAtTime(peak,t+0.015);
 g.gain.exponentialRampToValueAtTime(0.001,t+(dur?1.05:0.62));g.connect(master);
 var o=audio.createOscillator();o.type='triangle';o.frequency.value=freq(m);o.connect(g);
 var h=audio.createOscillator(),hg=audio.createGain();h.type='sine';h.frequency.value=freq(m)*2;
 hg.gain.value=0.32;h.connect(hg);hg.connect(g);
 o.start(t);h.start(t);o.stop(t+1.15);h.stop(t+1.15);audioNotes++}
function sndButton(txt,on){var b=document.getElementById('snd');b.textContent=txt;b.className=on?'on':''}
function ensureAudio(){var AC=window.AudioContext||window.webkitAudioContext;
 if(!AC)return Promise.reject(new Error('WebAudio no disponible'));
 if(!audio){audio=new AC();master=audio.createGain();master.gain.value=0.95;
  var comp=audio.createDynamicsCompressor();comp.threshold.value=-14;comp.ratio.value=8;
  master.connect(comp);comp.connect(audio.destination)}
 return Promise.resolve(audio.resume()).then(function(){
  if(audio.state!=='running')throw new Error('audio '+audio.state);return audio})}
function confirmSound(){[7,9,11,14].forEach(function(d,i){play(midi(d),0.98,1,i*0.14)})}
function toggleSound(forceOn){if(soundOn&&!forceOn){soundOn=false;sndButton('🔊 Escuchar',false);
  if(audio&&audio.suspend)audio.suspend();return Promise.resolve(false)}
 sndButton('🔊 Activando sonido…',false);
 return ensureAudio().then(function(){soundOn=true;sndButton('🔊 Sonando · Pausar',true);
  confirmSound();lastNote=(window.performance?performance.now():0)+650;return true})
 .catch(function(e){soundOn=false;sndButton('⚠ Toca para activar el sonido',false);
  document.getElementById('info').textContent='El navegador no activó el audio: toca «Escuchar» otra vez.';
  return false})}
function livePhrase(){var p=L.lived;L.live(genPhrase(rng,p%4,true,p<40));
 if(L.lived%10===0){var va=accuracy(L,val);while(L.stage<4&&va>=thresholds[L.stage])L.stage++}}
function nextNote(){livePhrase();state.emo=emo;
 var o=L.predict(features(state));
 if(L.stage===0)o.step=Math.max(-1,Math.min(1,o.step)); // escala sencilla, pasos cortos
 var deg=Math.max(0,Math.min(14,state.deg+o.step));
 notes.push({deg:deg,chord:state.chord,vel:o.vel,dur:o.dur,beat:state.beat,key:keyShift});
 if(notes.length>28)notes.shift();
 play(midi(deg),o.vel,o.dur);
 if(L.stage>=2&&state.beat%4===0){var r=CHORDS[state.chord].root;
  [r,r+2,r+4].forEach(function(d){play(midi(Math.max(0,d-7)),o.vel*0.5,1)})}
 advance(state,{step:o.step},bar);
 if(state.beat===0){bar++;if(L.stage>=4&&bar%4===0)keyShift=((keyShift+7)%12);emo=(bar%4)}
 document.getElementById('info').textContent='Etapa '+L.stage+'/4 · '+STAGES[L.stage]+
  ' · frases vividas '+L.lived+' · acorde '+CHORDS[state.chord].name+
  ' · emoción '+EMO[emo].name+' · '+EMO[emo].tempo+' bpm · tonalidad +'+keyShift+' semitonos';
 var eb=document.getElementById('emos').children;
 for(var i=0;i<eb.length;i++)eb[i].className=(i===emo?'on':'')}
var emosEl=document.getElementById('emos');
EMO.forEach(function(e,i){var b=document.createElement('button');b.textContent=e.name;
 b.onclick=function(){emo=i;state.emo=i};emosEl.appendChild(b)});
document.getElementById('snd').onclick=function(){return toggleSound(false)};
cv.addEventListener('pointerdown',function(){if(!soundOn)toggleSound(true)});
emosEl.addEventListener('pointerdown',function(){if(!soundOn)toggleSound(true)});
document.getElementById('live').onclick=function(){for(var i=0;i<20;i++)livePhrase();nextNote()};
function draw(ts){frame++;var W=cv.width,H=cv.height;
 var g=ctx.createLinearGradient(0,0,0,H);g.addColorStop(0,'#1a1440');g.addColorStop(1,'#0d1026');
 ctx.fillStyle=g;ctx.fillRect(0,0,W,H);
 // focos de sala de conciertos
 for(var s=0;s<3;s++){var x=200+s*350;var rg=ctx.createRadialGradient(x,40,10,x,300,340);
  rg.addColorStop(0,'rgba(255,214,150,0.35)');rg.addColorStop(1,'rgba(255,214,150,0)');
  ctx.fillStyle=rg;ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x-190,380);ctx.lineTo(x+190,380);ctx.fill()}
 // pentagrama doble
 ctx.strokeStyle='rgba(220,226,255,0.55)';ctx.lineWidth=1.4;
 for(var staff=0;staff<2;staff++)for(var li=0;li<5;li++){var y=110+staff*120+li*16;
  ctx.beginPath();ctx.moveTo(50,y);ctx.lineTo(W-50,y);ctx.stroke()}
 ctx.fillStyle='#ffd6a5';ctx.font='64px serif';ctx.fillText('𝄞',58,190);ctx.fillText('𝄢',58,310);
 // notas que fluyen
 notes.forEach(function(n,i){var x=150+i*33,y=300-n.deg*11,cur=(i===notes.length-1);
  ctx.strokeStyle=cur?'#ff7eb6':'rgba(160,200,255,0.8)';ctx.lineWidth=2;
  ctx.beginPath();ctx.moveTo(x+9,y);ctx.lineTo(x+9,y-42);ctx.stroke();
  ctx.fillStyle=cur?'#ff7eb6':'#cfe0ff';ctx.beginPath();
  ctx.ellipse(x,y,10,7,-0.4,0,7);ctx.fill();
  if(n.beat%4===0){ctx.fillStyle='#ffd6a5';ctx.font='bold 17px system-ui';
   ctx.fillText(CHORDS[n.chord].name,x-8,92)}});
 // piano
 var pw=W-100,kw=pw/28;
 for(var k=0;k<28;k++){var m=45+k,black=[1,3,6,8,10].indexOf(m%12)>=0;
  var curM=notes.length?midi(notes[notes.length-1].deg):-1;
  ctx.fillStyle=(m===curM)?'#ff7eb6':(black?'#171a2e':'#f4f1e8');
  var kh=black?62:104;ctx.fillRect(50+k*kw,430,kw-2,kh);
  ctx.strokeStyle='#333';ctx.strokeRect(50+k*kw,430,kw-2,kh)}
 // pesos vivos
 ctx.fillStyle='#aab3d9';ctx.font='14px system-ui';ctx.fillText('pesos reescribiéndose',50,392);
 for(var wi=0;wi<21;wi++){var v=Math.max(-1,Math.min(1,L.W[wi][0]));
  ctx.fillStyle=v>=0?'#7ee0ff':'#ff7eb6';
  ctx.fillRect(230+wi*38,386-Math.abs(v)*26,24,Math.abs(v)*26+2)}
 // etapas
 for(var st=0;st<5;st++){ctx.fillStyle=st<=L.stage?'#ffd6a5':'#39406e';
  ctx.beginPath();ctx.arc(90+st*46,52,15,0,7);ctx.fill();
  ctx.fillStyle='#141830';ctx.font='bold 14px system-ui';ctx.fillText(String(st),86+st*46,57)}
 ctx.fillStyle='#eef';ctx.font='16px system-ui';ctx.fillText(STAGES[L.stage],330,58);
 if(ts-lastNote>60000/EMO[emo].tempo/2){lastNote=ts;nextNote()}
 requestAnimationFrame(draw)}
requestAnimationFrame(draw);
</script></body></html>
'''
html=html.replace('__CORE__',core)
out=os.path.join(HERE,'parche/docs/libro/musica-clasica.html')
open(out,'w',encoding='utf-8').write(html)
print(out,len(html.encode()))
