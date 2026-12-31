"use strict";
// Nucleo identico al verificado + tablero completo: 64 casillas
// (32 claras, 32 oscuras) dentro del lienzo con margen, contraste.
const fs=require("fs"),crypto=require("crypto"),path=require("path");
const here=__dirname;
const html=fs.readFileSync(path.join(here,
 "parche/docs/libro/ajedrez-realista.html"),"utf8");
const old=fs.readFileSync(path.join(here,
 "../lateral-ajedrez-realista-web-20261231/parche/docs/libro/ajedrez-realista.html"),"utf8");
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
new Function(html.match(/<script>([\s\S]*)<\/script>/)[1]); // sintaxis
// Camara inicial declarada en la pagina
const cam=html.match(/let yaw=(-?[\d.]+),pitch=([\d.]+),SCALE=(\d+),CX=(\d+),CY=(\d+);/);
const yaw=+cam[1],pitch=+cam[2],SCALE=+cam[3],CX=+cam[4],CY=+cam[5];
function proj(x,y,z){const cy=Math.cos(yaw),sy=Math.sin(yaw);
 const cp=Math.cos(pitch),sp=Math.sin(pitch);
 const X=x*cy-y*sy,Y=x*sy+y*cy;
 return[CX+X*SCALE,CY+(Y*cp-(z||0)*sp)*SCALE];}
let minX=1e9,maxX=-1e9,minY=1e9,maxY=-1e9,claras=0,oscuras=0;
function eat(p){minX=Math.min(minX,p[0]);maxX=Math.max(maxX,p[0]);
 minY=Math.min(minY,p[1]);maxY=Math.max(maxY,p[1]);}
for(let r=0;r<8;r++)for(let f=0;f<8;f++){
 if((r+f)%2===0)claras++;else oscuras++;
 for(const dx of[0,1])for(const dy of[0,1])eat(proj(f-4+dx,r-4+dy,0));}
for(const x of[-4.55,4.55])for(const y of[-4.55,4.55])
 for(const z of[-0.32,0])eat(proj(x,y,z));
const margen=Math.min(minX,860-maxX,minY,560-maxY);
function lum(hex){const c=[1,3,5].map(i=>parseInt(hex.substr(i,2),16)/255)
 .map(v=>v<=0.03928?v/12.92:Math.pow((v+0.055)/1.055,2.4));
 return 0.2126*c[0]+0.7152*c[1]+0.0722*c[2];}
const lc=html.match(/SQ_LIGHT="(#[0-9a-f]{6})"/)[1];
const dc=html.match(/SQ_DARK="(#[0-9a-f]{6})"/)[1];
const contraste=(lum(lc)+0.05)/(lum(dc)+0.05);
const R={hash_nucleo:hash.slice(0,12),nucleo_identico:hash===oldHash,
 bytes_pagina:Buffer.byteLength(html),partidas:12,jugadas:plies,
 ilegales:core.illegal,dist_pesos:+dist.toFixed(4),
 sellado_vs_cero_pct:score,casillas:claras+oscuras,claras,oscuras,
 color_clara:lc,color_oscura:dc,contraste:+contraste.toFixed(2),
 tablero_px:{x:[+minX.toFixed(1),+maxX.toFixed(1)],
             y:[+minY.toFixed(1),+maxY.toFixed(1)]},
 margen_px:+margen.toFixed(1),
 rejilla:html.includes("rejilla entre casillas"),
 coordenadas:html.includes('"abcdefgh"[f]'),
 frase:html.includes("Un modelo estático de IA está muerto. "+
   "Los modelos de IA nuestros están vivos."),
 slogan:html.includes("Tecnología para mejorar la vida de todos"),
 sin_red:!/https?:\/\//.test(html.replace("https://github.com","")),
 sintaxis_ok:true};
R.ok=R.nucleo_identico&&R.ilegales===0&&R.dist_pesos>0&&
 R.casillas===64&&R.claras===32&&R.oscuras===32&&R.margen_px>=16&&
 R.contraste>=3&&R.rejilla&&R.coordenadas&&R.frase&&R.slogan&&
 R.sin_red&&R.bytes_pagina<=1048576;
console.log(JSON.stringify(R,null,2));
fs.writeFileSync(path.join(here,"results.json"),JSON.stringify(R,null,2)+"\n");
if(!R.ok)process.exit(1);
