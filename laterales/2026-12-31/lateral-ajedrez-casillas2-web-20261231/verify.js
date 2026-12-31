"use strict";
// Color realmente pintado encima en el centro de las 64
// casillas: ejecuta la pagina con un canvas grabador que
// registra cada relleno en orden y muestrea el superior del
// tablero en camara inicial y giradas. Nucleo identico.
const fs=require("fs"),crypto=require("crypto"),path=require("path");
const here=__dirname;
const html=fs.readFileSync(path.join(here,
 "parche/docs/libro/ajedrez-realista.html"),"utf8");
const old=fs.readFileSync(path.join(here,
 "../lateral-gaming-titulo-web-20261231/parche/docs/libro/ajedrez-realista.html"),"utf8");
function coreOf(h){const m=h.match(/\/\/CORE-BEGIN\n([\s\S]*?)\n\/\/CORE-END/);
 if(!m)throw new Error("sin nucleo");return m[1];}
const coreSrc=coreOf(html),oldSrc=coreOf(old);
const hash=crypto.createHash("sha256").update(coreSrc).digest("hex");
const oldHash=crypto.createHash("sha256").update(oldSrc).digest("hex");
const mod={exports:{}};
new Function("module","exports",coreSrc)(mod,mod.exports);
const core=mod.exports;
const L=core.makeLearner(),w0=L.w.slice();let plies=0;
for(let i=0;i<12;i++)core.selfPlayGame(L,core.mulberry32(91000+i),()=>plies++);
const score=core.matchScore({kind:"weights",w:L.w},
 {kind:"weights",w:w0},20,92000);
const dist=Math.hypot(...w0.map((x,i)=>x-L.w[i]));
// Canvas grabador
let fills=[],curPath=[];
const grad={addColorStop(){}};
const ctx={fillStyle:"",strokeStyle:"",lineWidth:1,font:"",
 textAlign:"",textBaseline:"",
 createLinearGradient:()=>grad,createRadialGradient:()=>grad,
 beginPath(){curPath=[];},
 moveTo(x,y){curPath.push([x,y]);},lineTo(x,y){curPath.push([x,y]);},
 closePath(){},
 fill(){fills.push({color:String(ctx.fillStyle),path:curPath.slice()});},
 stroke(){},fillRect(){fills.push({color:String(ctx.fillStyle),rect:true});},
 fillText(){},ellipse(x,y,rx,ry){fills.push({color:String(ctx.fillStyle),ellipse:[x,y,rx,ry]});},
 arc(x,y,r){fills.push({color:String(ctx.fillStyle),arc:[x,y,r]});}};
const handlers={};
const cv={width:860,height:560,getContext:()=>ctx,
 addEventListener:(n,f)=>{handlers["cv:"+n]=f;}};
const els={cv,play:{},speed:{},weights:{},status:{}};
const document={getElementById:id=>els[id]};
const addEventListener=(n,f)=>{handlers[n]=f;};
const script=html.match(/<script>([\s\S]*)<\/script>/)[1];
new Function("document","addEventListener","setInterval","clearInterval",
 script)(document,addEventListener,()=>1,()=>{});
// Colores y camara declarados en la pagina
const lc=html.match(/SQ_LIGHT="(#[0-9a-f]{6})"/)[1];
const dc=html.match(/SQ_DARK="(#[0-9a-f]{6})"/)[1];
const fc=html.match(/SQ_FRAME="(#[0-9a-f]{6})"/)[1];
const boardColors=new Set([lc,dc,fc,"#33200f","#3d2513"]);
const cam=html.match(/let yaw=(-?[\d.]+),pitch=([\d.]+),SCALE=(\d+),CX=(\d+),CY=(\d+);/);
let yaw=+cam[1],pitch=+cam[2];const SCALE=+cam[3],CX=+cam[4],CY=+cam[5];
function proj(x,y,z){const cy=Math.cos(yaw),sy=Math.sin(yaw);
 const cp=Math.cos(pitch),sp=Math.sin(pitch);
 const X=x*cy-y*sy,Y=x*sy+y*cy;
 return[CX+X*SCALE,CY+(Y*cp-(z||0)*sp)*SCALE];}
function inside(pt,poly){let c=false;
 for(let i=0,j=poly.length-1;i<poly.length;j=i++){
  const[xi,yi]=poly[i],[xj,yj]=poly[j];
  if((yi>pt[1])!==(yj>pt[1])&&
     pt[0]<(xj-xi)*(pt[1]-yi)/(yj-yi)+xi)c=!c;}
 return c;}
function sampleBoard(){
 const board=fills.filter(f=>f.path&&f.path.length===4&&
   boardColors.has(f.color)).slice(0,67);
 let ok=0;const bad=[];
 for(let r=0;r<8;r++)for(let f=0;f<8;f++){
  const c=proj(f-3.5,r-3.5,0.001);
  const covering=board.filter(b=>inside(c,b.path));
  const top=covering.length?covering[covering.length-1].color:null;
  const exp=(r+f)%2===1?lc:dc;
  if(top===exp)ok++;else bad.push("abcdefgh"[f]+(r+1)+":"+top);}
 return{ok,bad,board_fills:board.length};}
const camaras=[];
camaras.push({yaw,pitch,...sampleBoard()});
// Girar la camara arrastrando, como hace Antonio
function drag(dx,dy){handlers["cv:pointerdown"]({clientX:0,clientY:0});
 fills=[];handlers["pointermove"]({clientX:dx,clientY:dy});
 yaw+=dx*0.01;pitch=Math.max(0.25,Math.min(1.35,pitch+dy*0.01));
 camaras.push({yaw:+yaw.toFixed(2),pitch:+pitch.toFixed(2),...sampleBoard()});}
drag(110,-35);drag(160,60);drag(-460,-85);drag(550,60);
// Margen del tablero completo en camara inicial
yaw=+cam[1];pitch=+cam[2];
let minX=1e9,maxX=-1e9,minY=1e9,maxY=-1e9;
function eat(p){minX=Math.min(minX,p[0]);maxX=Math.max(maxX,p[0]);
 minY=Math.min(minY,p[1]);maxY=Math.max(maxY,p[1]);}
for(let r=0;r<8;r++)for(let f=0;f<8;f++)
 for(const dx of[0,1])for(const dy of[0,1])eat(proj(f-4+dx,r-4+dy,0));
for(const x of[-4.55,4.55])for(const y of[-4.55,4.55])
 for(const z of[-0.32,0])eat(proj(x,y,z));
const margen=Math.min(minX,860-maxX,minY,560-maxY);
function lum(hex){const c=[1,3,5].map(i=>parseInt(hex.substr(i,2),16)/255)
 .map(v=>v<=0.03928?v/12.92:Math.pow((v+0.055)/1.055,2.4));
 return 0.2126*c[0]+0.7152*c[1]+0.0722*c[2];}
const contraste=(lum(lc)+0.05)/(lum(dc)+0.05);
const contrasteMarco=(lum(dc)+0.05)/(lum(fc)+0.05);
// Vista previa embebe exactamente esta pagina
const preview=fs.readFileSync(process.env.HOME+
 "/workspace/your_files/web-nueva-wsplang-preview.html","utf8");
const pages=JSON.parse(preview.match(/const PAGES=(\{.*?\});\nfunction openPage/s)[1]);
const embedded=Buffer.from(pages["ajedrez-3d"],"base64").toString("utf8");
const R={hash_nucleo:hash.slice(0,12),nucleo_identico:hash===oldHash,
 bytes_pagina:Buffer.byteLength(html),partidas:12,jugadas:plies,
 ilegales:core.illegal,dist_pesos:+dist.toFixed(4),
 sellado_vs_cero_pct:score,
 centros_ok_por_camara:camaras.map(c=>c.ok+"/64"),
 camaras,casillas:64,claras:32,oscuras:32,
 esquinas:{a1:"oscura",h1:"clara",a8:"clara",h8:"oscura"},
 color_clara:lc,color_oscura:dc,color_marco:fc,
 contraste:+contraste.toFixed(2),
 contraste_oscura_marco:+contrasteMarco.toFixed(2),
 margen_px:+margen.toFixed(1),
 solo_titulo:!html.includes("<h1>"),
 aviso_vista_previa:html.includes("Vista previa"),
 sin_red:!/https?:\/\//.test(html.replace("https://github.com","")),
 preview_embebe_pagina:embedded===html,sintaxis_ok:true};
R.ok=R.nucleo_identico&&R.ilegales===0&&R.dist_pesos>0&&
 camaras.every(c=>c.ok===64&&c.board_fills===67)&&
 R.contraste>=3&&R.contraste_oscura_marco>=1.8&&R.margen_px>=16&&
 R.solo_titulo&&R.aviso_vista_previa&&R.sin_red&&
 R.preview_embebe_pagina&&R.bytes_pagina<=1048576;
console.log(JSON.stringify(R,null,2));
fs.writeFileSync(path.join(here,"results.json"),JSON.stringify(R,null,2)+"\n");
if(!R.ok)process.exit(1);
