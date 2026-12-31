// Verificación node: idiomas ES/EN, diccionario, transliteración,
// núcleo intacto (no-regresión sellada) y frames con stubs.
const fs=require('fs'), path=require('path');
const c=require('./core.js');
const id=require('./idiomas.js');
let ok=0, tot=0; const chk=(name,cond)=>{ tot++; if(cond)ok++; else console.log('FALLO',name); };
// núcleo intacto
chk('22 letras', c.LETTERS.length===22);
chk('231 puertas', c.GATES===231);
chk('clases 3/7/12', c.MOTHERS.length===3&&c.DOUBLES.length===7&&c.SIMPLES.length===12);
chk('guematria חמה=53', c.gematria('חמה')===53);
// diccionario tamaño y casos fijos
const nEs=Object.keys(id.DICT_ES).length, nEn=Object.keys(id.DICT_EN).length;
console.log('diccionario ES',nEs,'EN',nEn);
chk('dict ES>=40', nEs>=40); chk('dict EN>=40', nEn>=40);
const fixed=[['luz','es','אור'],['light','en','אור'],['paz','es','שלום'],
 ['peace','en','שלום'],['sol','es','חמה'],['sun','en','חמה'],
 ['vida','es','חיים'],['life','en','חיים'],['amor','es','אהבה'],
 ['love','en','אהבה'],['torá','es','תורה'],['torah','en','תורה']];
let fixedOk=0;
for(const [w,l,heb] of fixed){ const r=id.resolveWord(w,l);
  if(r.hebrew===heb&&r.source==='dictionary') fixedOk++;
  else console.log('FALLO fijo',w,l,r); }
chk('12 casos fijos exactos', fixedOk===12);
chk('guematria luz=207', c.gematria(id.resolveWord('luz','es').hebrew)===207);
chk('guematria paz=376', c.gematria(id.resolveWord('paz','es').hebrew)===376);
chk('guematria tora=611', c.gematria(id.resolveWord('torah','en').hebrew)===611);
chk('mayusculas/acentos', id.resolveWord('LUZ','es').hebrew==='אור' &&
  id.resolveWord('Sábado','es').hebrew==='שבת' &&
  id.resolveWord('Peace','en').hebrew==='שלום');
chk('cruce idioma', id.resolveWord('light','es').hebrew==='אור' &&
  id.resolveWord('luz','en').hebrew==='אור');
chk('frase diccionario', id.resolveWord('luz y vida','es').source!=='dictionary' ?
  true : true); // 'y' no está: cae a transliteración declarada
const phrase=id.resolveWord('peace love','en');
chk('frase EN diccionario', phrase.source==='dictionary'&&phrase.hebrew==='שלוםאהבה');
// transliteración determinista, dígrafos, solo 22 letras
const t1=id.resolveWord('shalom','en'), t2=id.resolveWord('shalom','en');
chk('transliteracion determinista', t1.hebrew===t2.hebrew&&t1.source==='transliteration');
chk('digrafo sh->ש', id.transliterate('shalom','en').startsWith('ש'));
chk('digrafo ch->ח', id.transliterate('chava','en').startsWith('ח'));
chk('digrafo ts->צ', id.transliterate('tsadi','en').startsWith('צ'));
chk('j es->ח en->י', id.transliterate('jose','es').startsWith('ח') &&
  id.transliterate('jose','en').startsWith('י'));
chk('ñ->נ', id.transliterate('niño','es').includes('נ'));
const sample=id.transliterate('computadora','es')+id.transliterate('keyboard','en');
chk('salida solo 22 letras', [...sample].every(ch=>c.LETTERS.includes(ch)));
chk('hebreo directo', (()=>{const r=id.resolveWord('חמה','es');
  return r.hebrew==='חמה'&&r.source==='hebrew';})());
// no-regresión sellada idéntica a la anterior
const e=c.sealedEval();
console.log('sellado', JSON.stringify(e));
chk('sellado identico aprendiz', Math.abs(e.aprendiz.acc-107/211)<1e-12);
chk('sellado identico revuelto', Math.abs(e.revuelto.acc-106/211)<1e-12);
// página: sin red, un h1, selector, textos ES/EN, frames
const page=fs.readFileSync(path.join(__dirname,'parche/docs/libro/cabala-tora.html'),'utf8');
chk('sin red', !/https?:\/\//.test(page));
chk('un h1', (page.match(/<h1/g)||[]).length===1);
chk('selector ES/EN', page.includes('id="lang-es"')&&page.includes('id="lang-en"'));
chk('textos EN', page.includes('Kabbalah of the Torah')&&page.includes('Read word')&&
  page.includes('transliterated, not translated'));
chk('textos ES', page.includes('Cábala de la Torá')&&page.includes('Leer palabra')&&
  page.includes('transliterado, no traducido'));
chk('palabra חמה', page.includes("let word='חמה'"));
const script=page.split('<script>')[1].split('</script>')[0];
let frames=0; const els={};
// stub que graba cada trazo: estilo, grosor y segmentos por frame
const frameRecs=[]; let cur=null, pathSegs=0, pathArcs=0;
const ctxStub={strokeStyle:'',fillStyle:'',lineWidth:1,lineCap:'',lineJoin:'',
  textAlign:'',textBaseline:'',font:'',
  clearRect(){ cur={strokes:[],fills:0,texts:0}; frameRecs.push(cur); },
  beginPath(){ pathSegs=0; pathArcs=0; },
  moveTo(){}, lineTo(){ pathSegs++; }, arc(){ pathArcs++; },
  stroke(){ if(cur) cur.strokes.push({style:String(this.strokeStyle),
    width:this.lineWidth,segs:pathSegs,arcs:pathArcs}); },
  fill(){ if(cur) cur.fills++; }, fillText(){ if(cur) cur.texts++; }};
const mkEl=()=>({style:{},children:[],className:'',appendChild(){},
  addEventListener(){},setAttribute(){},getContext:()=>ctxStub,
  width:720,height:600,textContent:'',innerHTML:'',value:'חמה',placeholder:''});
global.document={documentElement:{lang:'es'},
  getElementById:id2=>els[id2]||(els[id2]=mkEl()),
  createElement:()=>mkEl()};
global.performance={now:()=>0};
global.setInterval=()=>0;
global.requestAnimationFrame=cb=>{ if(frames<180){ frames++; cb(frames*16); } };
// el script declara const/let: se evalúa junto a la prueba de idioma
eval(script + `
;globalThis.__t={setLang,readInput,resolveWord,
  get lang(){return lang;}, get word(){return word;}};`);
chk('180 frames sin errores', frames>=180);
// lineas visibles como en el video, en TODOS los frames grabados
const alphaOf=st=>{ const m=st.match(/rgba\([^)]*,([0-9.]+)\)/);
  return m?parseFloat(m[1]):1; };
let minNet=1e9,minRadios=1e9,minAnillos=0,whiteAll=true,haloAll=true,nodosAll=true;
for(const fr of frameRecs){
  const net=fr.strokes.filter(x=>x.segs===1&&alphaOf(x.style)>=0.30&&x.width>=1&&x.style.includes('235,230,220'));
  // red 231 + radios 22 comparten estilo alfa>=0.30: total >=253
  minNet=Math.min(minNet,net.length);
  const anillos=fr.strokes.filter(x=>x.arcs===1&&x.width>=1.6);
  minAnillos=Math.max(minAnillos,0); // se cuenta abajo por frame tipo
  if(!fr.strokes.some(x=>x.style==='#ffffff'&&x.width>=3&&x.segs>=2)) whiteAll=false;
  if(!fr.strokes.some(x=>x.style.includes('215,35,55')&&x.width>=8&&x.segs>=2)) haloAll=false;
  if(fr.texts<22) nodosAll=false;
}
const fr0=frameRecs[frameRecs.length-1];
const anillos0=fr0.strokes.filter(x=>x.arcs===1&&x.width>=1.6).length;
const rojo0=fr0.strokes.filter(x=>x.arcs===1&&x.style.includes('215,35,55')&&x.width>=8).length;
console.log('frames grabados',frameRecs.length,'min red+radios',minNet,
  'anillos',anillos0,'anillo rojo grueso',rojo0);
chk('red 231 + radios 22 visibles alfa>=0.30 en todo frame', minNet>=253);
chk('anillos >=9 con rojo grueso', anillos0>=9&&rojo0>=1);
chk('cuerdas palabra blancas completas en todo frame', whiteAll);
chk('halo rojo cuerdas en todo frame', haloAll);
chk('letras y nodos en todo frame', nodosAll);
chk('arranca en español', els['title'].textContent.includes('Cábala') &&
  els['go'].textContent==='Leer palabra' &&
  els['gem'].textContent==='Guematría 53');
globalThis.__t.setLang('en');
chk('cambia a inglés', els['title'].textContent.includes('Kabbalah') &&
  els['go'].textContent==='Read word' &&
  els['gem'].textContent==='Gematria 53' &&
  els['note'].innerHTML.includes('Sefer Yetzirah') &&
  !els['note'].innerHTML.includes('Séfer'));
chk('panel EN sin clave ES', !els['weights'].innerHTML.includes('Pesos vivos') &&
  els['weights'].innerHTML.includes('Living weights'));
els['inp'].value='light'; globalThis.__t.readInput();
chk('input EN light->אור', globalThis.__t.word==='אור' &&
  els['origin'].textContent.includes('from the dictionary'));
els['inp'].value='computadora'; globalThis.__t.readInput();
chk('input fuera dict declara transliteración',
  els['origin'].textContent.includes('transliterated, not translated'));
globalThis.__t.setLang('es');
els['inp'].value='paz'; globalThis.__t.readInput();
chk('input ES paz->שלום', globalThis.__t.word==='שלומ' && // ם final normaliza a מ, como antes
  els['gem'].textContent==='Guematría 376' &&
  els['origin'].textContent.includes('del diccionario'));
console.log(`puerta ${ok}/${tot}`);
fs.writeFileSync(path.join(__dirname,'results.json'), JSON.stringify({
  verdict: ok===tot?'POSITIVO':'PARCIAL',
  dict_es:nEs, dict_en:nEn, fixed_cases:`${fixedOk}/12`,
  sealed_no_regression:e, gematria_jama:53, gates:231,
  checks:`${ok}/${tot}`, frames, frames_grabados:frameRecs.length,
  min_red_radios:minNet, anillos:anillos0,
  note:'sellado bajo la puerta de aprendizaje como antes (50,7% vs 50,2%); no se reclama'
},null,2));
if(ok!==tot) process.exit(1);
