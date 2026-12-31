// Verificación node: núcleo, Séfer Yetzirá, sellado y frames de página.
const fs=require('fs'), path=require('path');
const c=require('./core.js');
let ok=0, tot=0; const chk=(name,cond)=>{ tot++; if(cond)ok++; else console.log('FALLO',name); };
chk('22 letras', c.LETTERS.length===22);
chk('3 madres', c.MOTHERS.length===3 && c.MOTHERS.join('')==='אמש');
chk('7 dobles', c.DOUBLES.length===7);
chk('12 simples', c.SIMPLES.length===12);
chk('231 puertas', c.GATES===231);
chk('guematria חמה=53', c.gematria('חמה')===53);
chk('guematria שלום=376', c.gematria('שלום')===376);
chk('guematria תורה=611', c.gematria('תורה')===611);
chk('finales normalizan', c.gematria('שלום')===c.gematria('שלומ'));
chk('cuerda diametro', Math.abs(c.chordLen(0,11)-2)<1e-9);
chk('cuerda formula', Math.abs(c.chordLen(7,12)-2*Math.sin(5*Math.PI/22))<1e-9);
const g=c.wordGeometry('חמה');
chk('geometria חמה', g.letters.length===3 && g.perimeter>3 && g.area>0.4);
const cn=c.connections('חמה');
chk('gemelas חמה', cn.twins.includes('גן') && cn.twins.includes('אבן'));
chk('pares חמה', cn.pairs.length===3);
const e=c.sealedEval();
console.log('sellado', JSON.stringify(e));
chk('sellado aprendiz>revuelto', e.aprendiz.acc>e.revuelto.acc);
chk('sellado aprendiz>50', e.aprendiz.acc>0.5);
// página: sin red, solo título, frames sin errores con stubs
const page=fs.readFileSync(path.join(__dirname,'parche/docs/libro/cabala-tora.html'),'utf8');
chk('sin red', !/https?:\/\//.test(page));
chk('un h1', (page.match(/<h1>/g)||[]).length===1);
chk('palabra חמה', page.includes("let word='חמה'"));
chk('sefer yetzira', page.includes('Séfer Yetzirá') && page.includes('231 puertas'));
const script=page.split('<script>')[1].split('</script>')[0];
let frames=0;
const ctxStub=new Proxy({},{get:(t,k)=>k in t?t[k]:(()=>{}),set:(t,k,v)=>{t[k]=v;return true;}});
const el=()=>({style:{},children:[],appendChild(){},addEventListener(){},
  getContext:()=>ctxStub,width:720,height:600,textContent:'',innerHTML:'',value:'חמה'});
global.document={getElementById:()=>el(),createElement:()=>el()};
global.performance={now:()=>0};
global.requestAnimationFrame=cb=>{ if(frames<180){ frames++; cb(frames*16); } };
eval(script);
chk('180 frames sin errores', frames>=180);
console.log(`puerta ${ok}/${tot}`);
fs.writeFileSync(path.join(__dirname,'results.json'), JSON.stringify({
  verdict:'PARCIAL', reproduction:'POSITIVO', sealed:e,
  gematria_jama:53, gates:231, classes:{madres:3,dobles:7,simples:12},
  checks:`${ok}/${tot}`, frames,
  passes:['7.9','5.6','4.0','1.8','2.5','5.1','6.2','13.3 sin empate medio','3.3','1.5','6.8','3.6','0.5']
},null,2));
if(ok!==tot) process.exit(1);
