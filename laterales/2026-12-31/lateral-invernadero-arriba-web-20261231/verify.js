// Verifica invernadero vista desde arriba: pitch cenital,
// geometria del plano, fondo cenital, nucleo intacto y sellado.
const fs=require("fs"),crypto=require("crypto"),path=require("path");
const here=__dirname;
const page=fs.readFileSync(path.join(here,"parche/docs/libro/piloto-agrotech-3d.html"),"utf8");
const corePrev=fs.readFileSync(path.join(here,"../lateral-pilotos-categorias-web-20261231/core.js"),"utf8").replace(/\n$/,"");
const m=page.match(/\/\/CORE-BEGIN\n([\s\S]*?)\n\/\/CORE-END/);
if(!m){console.error("sin marcadores");process.exit(1);}
const core=m[1];
const h=s=>crypto.createHash("sha256").update(s).digest("hex");
// --- geometria cenital con la misma formula P de la pagina ---
function P(x,y,z,yaw,pitch,zoom){
  const cz=z-7,cx=x,cy=y-1.6;
  const x1=cx*Math.cos(yaw)-cz*Math.sin(yaw),z1=cx*Math.sin(yaw)+cz*Math.cos(yaw);
  const y2=cy*Math.cos(pitch)-z1*Math.sin(pitch),z2=cy*Math.sin(pitch)+z1*Math.cos(pitch);
  const s=zoom*560/(16+z2),cen=Math.max(0,Math.min(1,(pitch-1.15)/0.37));
  return [1120/2+x1*s,560*(0.62-0.12*cen)-y2*s];}
const esquinas=[[-6.4,-1],[6.4,-1],[6.4,15],[-6.4,15]]
  .map(([x,z])=>P(x,0,z,Math.PI/2,1.52,1));
const xs=esquinas.map(p=>p[0]),ys=esquinas.map(p=>p[1]);
const plano={ancho:Math.max(...xs)-Math.min(...xs),
  alto:Math.max(...ys)-Math.min(...ys),
  min_x:Math.min(...xs),max_x:Math.max(...xs),
  min_y:Math.min(...ys),max_y:Math.max(...ys),
  esquinas:esquinas.map(p=>p.map(v=>Math.round(v)))};
// --- stub DOM/canvas con handlers para arrastrar y boton ---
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
  value:50,width:1120,height:560,handlers:{},
  appendChild(ch){this.children.push(ch);},
  addEventListener(n,f){this.handlers[n]=f;},
  setPointerCapture(){},getContext:()=>ctx};}
const document={getElementById:id=>els[id]||(els[id]=mkEl(id)),
  createElement:()=>mkEl("")};
let rafCb=null;
const sandbox={document,console,performance:{now:()=>0},
  devicePixelRatio:2,requestAnimationFrame:cb=>{rafCb=cb;}};
const vm=require("vm");vm.createContext(sandbox);
let frames=0,opsNormal=0,opsCenital=0,frameError=null,etiqueta=null;
try{
  for(const s of scripts)vm.runInContext(s,sandbox);
  let tms=0;
  const runFrames=n=>{let last=0;
    for(let f=0;f<n;f++){const before=ops;const cb=rafCb;rafCb=null;
      tms+=16.7;cb(tms);last=ops-before;frames++;}return last;};
  opsNormal=runFrames(75);
  els["cenital"].onclick.call(els["cenital"]);
  etiqueta=els["cenital"].textContent;
  opsCenital=runFrames(75);
  const cv=els["escena"];
  cv.handlers.pointerdown({clientX:0,clientY:0,pointerId:1});
  cv.handlers.pointermove({clientX:0,clientY:100000});
  runFrames(5);
  cv.handlers.pointermove({clientX:0,clientY:-100000});
  runFrames(5);
}catch(e){frameError=String(e&&e.stack||e);}
// --- nucleo sellado ---
const mod={exports:{}};new Function("module","exports",core)(mod,mod.exports);
const r1=mod.exports.correr("agro"),r2=mod.exports.correr("agro");
const I=(r1.aprendiz.r2-r1.revuelto_m.r2)/r1.bytes*1000;
const checks={
 pitch_arrastre_152: page.includes("Math.min(1.52,pitch+"),
 boton_cenital: page.includes('id="cenital"')&&
   page.includes("pitch=1.52;yaw=Math.PI/2"),
 etiqueta_boton: etiqueta==="Vista normal",
 plano_desplegado: plano.alto>=300&&plano.ancho>=500,
 plano_en_lienzo: plano.min_x>=0&&plano.max_x<=1120&&
   plano.min_y>=0&&plano.max_y<=560,
 fondo_cenital: page.includes("var cenital=pitch>1.15")&&
   page.includes("campo-cenital"),
 frames_sin_errores: frames===160&&!frameError,
 ops_cenital: opsCenital>=2000,
 nucleo_identico: h(core.replace(/WSPLang/g,"WSP-Lang"))===h(corePrev),
 r2_sellado: r1.aprendiz.r2>=0.80,mae: r1.aprendiz.mae<=0.08,
 revuelto_peor: r1.revuelto_m.r2<=r1.aprendiz.r2-0.30,
 constante_peor: r1.constante.r2<=0.10,
 determinismo: JSON.stringify(r1)===JSON.stringify(r2),
 tamano: Buffer.byteLength(page)<110*1024,
 sin_red: !/(src=|href="http)/.test(
   page.replace('href="https://github.com/FiveTechSoft/weights"','')),
 demo_en_marcha: page.includes("demo en marcha al abrir"),
};
const results={clave:"agro",bytes:r1.bytes,I,pitch_max_rad:1.52,
 pitch_max_grados:1.52*180/Math.PI,plano_cenital:plano,
 aprendiz:r1.aprendiz,revuelto_m:r1.revuelto_m,
 constante:r1.constante,base:r1.base,
 pagina_bytes:Buffer.byteLength(page),frames,
 ops_normal:opsNormal,ops_cenital:opsCenital,
 frame_error:frameError,core_sha256:h(core),checks,
 veredicto:Object.values(checks).every(Boolean)?"POSITIVO":"PARCIAL/NEGATIVO"};
fs.writeFileSync(path.join(here,"results.json"),JSON.stringify(results,null,2)+"\n");
console.log(JSON.stringify(results,null,2));
if(results.veredicto!=="POSITIVO")process.exit(2);
