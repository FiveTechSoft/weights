// Verifica invernadero realista: nucleo identico, sellado,
// marcadores de realismo y 150 frames dibujados en node (stub).
const fs=require("fs"),crypto=require("crypto"),path=require("path");
const here=__dirname;
const page=fs.readFileSync(path.join(here,"parche/docs/libro/piloto-agrotech-3d.html"),"utf8");
const corePrev=fs.readFileSync(path.join(here,"../lateral-pilotos-categorias-web-20261231/core.js"),"utf8").replace(/\n$/,"");
const m=page.match(/\/\/CORE-BEGIN\n([\s\S]*?)\n\/\/CORE-END/);
if(!m){console.error("sin marcadores");process.exit(1);}
const core=m[1];
const h=s=>crypto.createHash("sha256").update(s).digest("hex");
const markers=["cielo-fisico","rayos-volumetricos","nubes-multicapa",
"montanas-atmosfera","paneles-cristal","marco-aluminio","juntas",
"reflejo-especular","condensacion","ventilacion-cenital",
"pantalla-termica","arcos","correas","canalon","pilares","tirantes",
"ventiladores-rejilla","aspas-desenfoque","cono-aire","hilos-tutores",
"hojas-dentadas","foliolos","flores-amarillas","racimos-tomates",
"brillo-especular","sacos-sustrato","perlita","canaleta",
"pasillo-hormigon","textura-suelo","charcos-reflejo","surcos","grietas",
"goteo-goteros","suelo-humedo","nebulizacion","particulas-niebla",
"arcoiris","tanque","bomba-filtros","tuberias","manometro",
"sensores-led","abejas","sombras-proyectadas","sombra-contacto",
"primer-plano-desenfocado","vineta","grano","dpr-alta-resolucion",
"deriva-camara"];
const present=markers.filter(k=>page.includes(k));
// --- stub DOM/canvas: ejecuta el script de escena de verdad ---
const scripts=[...page.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(x=>x[1]);
let ops=0;
const grad=()=>({addColorStop(){ops++;}});
const ctx=new Proxy({},{get:(t,k)=>{
  if(k==="createLinearGradient"||k==="createRadialGradient")
    return (...a)=>{ops++;return grad();};
  return (...a)=>{ops++;};
},set:()=>true});
const els={};
function mkEl(id){return {id,style:{},children:[],textContent:"",innerHTML:"",
  value:50,width:1120,height:560,
  appendChild(ch){this.children.push(ch);},
  addEventListener(){},setPointerCapture(){},
  getContext:()=>ctx};}
const document={getElementById:id=>els[id]||(els[id]=mkEl(id)),
  createElement:()=>mkEl("")};
let rafCb=null;
const sandbox={document,console,performance:{now:()=>0},
  devicePixelRatio:2,
  requestAnimationFrame:cb=>{rafCb=cb;}};
const vm=require("vm");
vm.createContext(sandbox);
let frames=0,opsPerFrame=0,frameError=null;
try{
  for(const s of scripts)vm.runInContext(s,sandbox);
  let tms=0;
  for(let f=0;f<150;f++){
    const before=ops,t0=Date.now();
    const cb=rafCb;rafCb=null;tms+=16.7;cb(tms);
    if(f===149)opsPerFrame=ops-before;
    frames++;
  }
}catch(e){frameError=String(e&&e.stack||e);}
// --- nucleo sellado ---
const mod={exports:{}}; new Function("module","exports",core)(mod,mod.exports);
const r1=mod.exports.correr("agro"), r2=mod.exports.correr("agro");
const I=(r1.aprendiz.r2-r1.revuelto_m.r2)/r1.bytes*1000;
const checks={
 pagina_sin_red: !/(src=|href="http)/.test(page.replace('href="https://github.com/FiveTechSoft/weights"','')),
 canvas_3d_arrastrable: page.includes('id="escena"')&&page.includes("pointerdown")&&page.includes("yaw"),
 deslizadores_6: page.includes("cfg.rasgos.forEach"),
 boton_vivir: page.includes("Vivir 20 episodios"),
 demo_en_marcha: page.includes("demo en marcha al abrir")&&page.includes("playing=true"),
 pesos_visibles: page.includes("Pesos del modelo vivo"),
 frase: page.includes("Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos."),
 slogan: page.includes("Tecnología para mejorar la vida de todos"),
 realismo_marcadores: present.length>=38,
 frames_sin_errores: frames===150&&!frameError,
 ops_por_frame: opsPerFrame>=2500,
 nucleo_identico: h(core)===h(corePrev),
 r2_sellado: r1.aprendiz.r2>=0.80, mae: r1.aprendiz.mae<=0.08,
 revuelto_peor: r1.revuelto_m.r2<=r1.aprendiz.r2-0.30,
 constante_peor: r1.constante.r2<=0.10,
 pesos_se_mueven: r1.distancia_lotes>0.01,
 determinismo: JSON.stringify(r1)===JSON.stringify(r2),
 tamano: Buffer.byteLength(page)<110*1024,
};
const results={clave:"agro",bytes:r1.bytes,I,pesos:r1.pesos,revuelto:r1.revuelto,
 distancia_lotes:r1.distancia_lotes,aprendiz:r1.aprendiz,revuelto_m:r1.revuelto_m,
 constante:r1.constante,base:r1.base,pagina_bytes:Buffer.byteLength(page),
 marcadores_realismo:present,frames,ops_por_frame:opsPerFrame,
 frame_error:frameError,core_sha256:h(core),checks,
 veredicto:Object.values(checks).every(Boolean)?"POSITIVO":"PARCIAL/NEGATIVO"};
fs.writeFileSync(path.join(here,"results.json"),JSON.stringify(results,null,2)+"\n");
console.log(JSON.stringify(results,null,2));
if(results.veredicto!=="POSITIVO")process.exit(2);
