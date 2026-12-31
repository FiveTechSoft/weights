const fs=require('fs'),path=require('path');
const here=__dirname,core=require(path.join(here,'core.js'));
const r1=core.runExperiment(),r2=core.runExperiment();
const page=fs.readFileSync(path.join(here,'parche/docs/libro/musica-clasica.html'),'utf8');
const coreSrc=fs.readFileSync(path.join(here,'core.js'),'utf8');
let frames=0,rafCb=null;
const grad={addColorStop(){}};
const ctxStub=new Proxy({},{get:(t,p)=>p==='createLinearGradient'||p==='createRadialGradient'?()=>grad:()=>{},set:()=>true});
const el=()=>({children:[],style:{},textContent:'',className:'',listeners:{},
 appendChild(c){this.children.push(c)},addEventListener(n,f){this.listeners[n]=f},
 getContext:()=>ctxStub,width:1100,height:560});
let _snd=el(),_live=el(),_info=el(),_emos=el(),_cv=el();
global.document={getElementById:id=>({cv:_cv,emos:_emos,snd:_snd,live:_live,info:_info}[id]),createElement:()=>el()};
let oscStarted=0,peakGains=[],compressors=0;
class FakeParam{constructor(){this.value=0}
 setValueAtTime(v){this.value=v}
 exponentialRampToValueAtTime(v){peakGains.push(v);this.value=v}}
class FakeAudioContext{
 constructor(){this.state='suspended';this.currentTime=10;this.destination={}}
 resume(){this.state='running';return Promise.resolve()}
 suspend(){this.state='suspended';return Promise.resolve()}
 createGain(){return{gain:new FakeParam(),connect(){}}}
 createDynamicsCompressor(){compressors++;return{threshold:new FakeParam(),ratio:new FakeParam(),connect(){}}}
 createOscillator(){return{type:'',frequency:new FakeParam(),connect(){},
  start(){oscStarted++},stop(){}}}
}
global.window={AudioContext:FakeAudioContext,performance:{now:()=>1000}};
global.performance=global.window.performance;
global.requestAnimationFrame=cb=>{rafCb=cb};
const script=page.match(/<script>([\s\S]*)<\/script>/)[1];
eval(script);
(async()=>{
 for(let i=0;i<180;i++){const cb=rafCb;rafCb=null;cb(i*120);frames++}
 const beforeNotes=audioNotes,beforeOsc=oscStarted;
 await _snd.onclick();
 const confirmNotes=audioNotes-beforeNotes,confirmOsc=oscStarted-beforeOsc;
 const stateAfterClick=audio&&audio.state,buttonAfterClick=_snd.textContent;
 for(let i=180;i<220;i++){const cb=rafCb;rafCb=null;cb(100000+i*120);frames++}
 const notesAfterFrames=audioNotes;
 await _snd.onclick();
 const paused=!soundOn&&audio.state==='suspended'&&_snd.textContent.includes('Escuchar');
 const maxPeak=Math.max(...peakGains);
 const checks={
  gate_acc:r1.acc>=0.75,gate_revuelto:r1.revuelto<=0.40,
  gate_constante:r1.acc>r1.constante&&r1.acc>r1.zero,
  gate_growth:(r1.acc-r1.acc20)>=0.25,gate_stages:r1.stage===4&&r1.stages.join()=='0,1,2,3,4',
  gate_emo:r1.emoOk===4,gate_sealed:r1.sealedSteps>=4000,
  determinism:r1.acc===r2.acc&&r1.revuelto===r2.revuelto,
  core_verbatim:page.includes(coreSrc),no_network:!/(https?:|fetch\(|XMLHttpRequest)/.test(page),
  solo_titulo:(page.match(/<h1>/g)||[]).length===1&&!page.includes('está muerto'),
  frames220:frames===220,info:_info.textContent.includes('Etapa'),
  audio_running:stateAfterClick==='running',confirm_notes:confirmNotes>=3,
  two_osc_per_note:confirmOsc===confirmNotes*2,volume:maxPeak>=0.45,
  compressor:compressors===1,melody_continues:notesAfterFrames>confirmNotes,
  touch_activation:typeof _cv.listeners.pointerdown==='function',
  pause_works:paused,button_state:buttonAfterClick.includes('Sonando')
 };
 const ok=Object.values(checks).every(Boolean);
 const results={verdict:ok?'POSITIVO':'NEGATIVO',checks,
  sealedSteps:r1.sealedSteps,acc:r1.acc,acc20:r1.acc20,growth:r1.acc-r1.acc20,
  revuelto:r1.revuelto,zero:r1.zero,constante:r1.constante,stage:r1.stage,stages:r1.stages,
  history:r1.history,emoStats:r1.emoStats,emoOk:r1.emoOk,weights:r1.weights,bytes:r1.bytes,
  pageBytes:Buffer.byteLength(page),frames,confirmNotes,confirmOsc,notesAfterFrames,
  maxPeak,stateAfterClick,buttonAfterClick};
 fs.writeFileSync(path.join(here,'results.json'),JSON.stringify(results,null,2));
 console.log(JSON.stringify(results,null,1));
 if(!ok)process.exit(1);
})().catch(e=>{console.error(e);process.exit(1)});
