// Verifica invernadero ligeramente desde arriba en perspectiva:
// pitch por defecto, geometria del suelo, nucleo y sellado.
const fs=require("fs"),crypto=require("crypto"),path=require("path");
const here=__dirname;
const page=fs.readFileSync(path.join(here,"parche/docs/libro/piloto-agrotech-3d.html"),"utf8");
const corePrev=fs.readFileSync(path.join(here,"../lateral-pilotos-categorias-web-20261231/core.js"),"utf8").replace(/\n$/,"");
const m=page.match(/\/\/CORE-BEGIN\n([\s\S]*?)\n\/\/CORE-END/);
if(!m){console.error("sin marcadores");process.exit(1);}
const core=m[1];
const h=s=>crypto.createHash("sha256").update(s).digest("hex");
// --- geometria con la misma formula P de la pagina ---
function P(x,y,z,yaw,pitch,zoom){
  const cz=z-7,cx=x,cy=y-1.6;
  const x1=cx*Math.cos(yaw)-cz*Math.sin(yaw),z1=cx*Math.sin(yaw)+cz*Math.cos(yaw);
  const y2=cy*Math.cos(pitch)-z1*Math.sin(pitch),z2=cy*Math.sin(pitch)+z1*Math.cos(pitch);
  const s=zoom*560/(16+z2),cen=Math.max(0,Math.min(1,(pitch-1.15)/0.37));
  return [1120/2+x1*s,560*(0.62-0.12*cen)-y2*s];}
function suelo(pitch){
  const e=[[-6.4,-1],[6.4,-1],[6.4,15],[-6.4,15]]
    .map(([x,z])=>P(x,0,z,-0.42,pitch,1));
  const xs=e.map(p=>p[0]),ys=e.map(p=>p[1]);
  return {ancho:Math.max(...xs)-Math.min(...xs),
    alto:Math.max(...ys)-Math.min(...ys),
    min_x:Math.min(...xs),max_x:Math.max(...xs),
    min_y:Math.min(...ys),max_y:Math.max(...ys),
    esquinas:e.map(p=>p.map(v=>Math.round(v)))};}
const sueloNuevo=suelo(0.58),sueloViejo=suelo(0.34);
// --- stub DOM/canvas con boton cenital real ---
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
let frames=0,opsDefecto=0,opsCenital=0,frameError=null,etiqueta=null;
try{
  for(const s of scripts)vm.runInContext(s,sandbox);
  let tms=0;
  const runFrames=n=>{let last=0;
    for(let f=0;f<n;f++){const before=ops;const cb=rafCb;rafCb=null;
      tms+=16.7;cb(tms);last=ops-before;frames++;}return last;};
  opsDefecto=runFrames(75);
  els["cenital"].onclick.call(els["cenital"]);
  etiqueta=els["cenital"].textContent;
  opsCenital=runFrames(75);
  els["cenital"].onclick.call(els["cenital"]); // vuelta a vista normal 0.58
  runFrames(10);
}catch(e){frameError=String(e&&e.stack||e);}
// --- nucleo sellado ---
const mod={exports:{}};new Function("module","exports",core)(mod,mod.exports);
const r1=mod.exports.correr("agro"),r2=mod.exports.correr("agro");
const I=(r1.aprendiz.r2-r1.revuelto_m.r2)/r1.bytes*1000;
const checks={
 pitch_inicial_058: page.includes("yaw=-0.42,pitch=0.58,zoom=1"),
 pitch_deriva_058: page.includes("pitch=0.58+Math.sin(t*0.05)*0.03"),
 pitch_vuelta_058: page.includes("if(pitch>1.4){pitch=0.58;yaw=-0.42;zoom=1;"),
 sin_pitch_viejo_034: !page.includes("pitch=0.34"),
 rango_deriva: (0.58-0.03)>=0.55-1e-9&&(0.58+0.03)<=0.70&&(0.58+0.03)<1.15,
 perspectiva_yaw: (page.match(/yaw=-0\.42/g)||[]).length>=3,
 boton_cenital_intacto: page.includes('id="cenital"')&&
   page.includes("pitch=1.52;yaw=Math.PI/2")&&etiqueta==="Vista normal",
 suelo_en_lienzo: sueloNuevo.min_x>=0&&sueloNuevo.max_x<=1120&&
   sueloNuevo.min_y>=0&&sueloNuevo.max_y<=560,
 suelo_mas_desplegado: sueloNuevo.alto>=1.15*sueloViejo.alto,
 frames_sin_errores: frames===160&&!frameError,
 ops_defecto: opsDefecto>=2000,ops_cenital: opsCenital>=2000,
 nucleo_identico: h(core.replace(/WSPLang/g,"WSP-Lang"))===h(corePrev),
 r2_sellado: r1.aprendiz.r2>=0.80,mae: r1.aprendiz.mae<=0.08,
 revuelto_peor: r1.revuelto_m.r2<=r1.aprendiz.r2-0.30,
 constante_peor: r1.constante.r2<=0.10,
 determinismo: JSON.stringify(r1)===JSON.stringify(r2),
 tamano: Buffer.byteLength(page)<110*1024,
 sin_red: !/(src=|href="http)/.test(
   page.replace('href="https://github.com/FiveTechSoft/weights"','')),
};
const results={clave:"agro",bytes:r1.bytes,I,
 pitch_defecto_rad:0.58,pitch_defecto_grados:0.58*180/Math.PI,
 pitch_viejo_rad:0.34,rango_deriva_rad:[0.55,0.61],
 suelo_nuevo:sueloNuevo,suelo_viejo:sueloViejo,
 razon_alto_suelo:sueloNuevo.alto/sueloViejo.alto,
 aprendiz:r1.aprendiz,revuelto_m:r1.revuelto_m,
 constante:r1.constante,base:r1.base,
 pagina_bytes:Buffer.byteLength(page),frames,
 ops_defecto:opsDefecto,ops_cenital:opsCenital,
 frame_error:frameError,core_sha256:h(core),checks,
 veredicto:Object.values(checks).every(Boolean)?"POSITIVO":"PARCIAL/NEGATIVO"};
fs.writeFileSync(path.join(here,"results.json"),JSON.stringify(results,null,2)+"\n");
console.log(JSON.stringify(results,null,2));
if(results.veredicto!=="POSITIVO")process.exit(2);
