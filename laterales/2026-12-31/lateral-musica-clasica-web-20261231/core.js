// Nucleo musica clasica viva WSPLang: ley oculta en miniatura,
// aprendiz con pesos reescritos por ridge cerrado tras cada frase.
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;var t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
var EMO=[{name:'alegre',dir:0.55,tempo:138,vel:0.85,mode:1},{name:'triste',dir:-0.55,tempo:72,vel:0.45,mode:0},
{name:'calmo',dir:0.05,tempo:84,vel:0.55,mode:1},{name:'tenso',dir:0.25,tempo:152,vel:0.95,mode:0}];
var CHORDS=[{name:'I',root:0},{name:'IV',root:3},{name:'V',root:4},{name:'vi',root:5}];
var PROG=[0,3,1,2,0,3,2,0]; // I vi IV V ...
function chordToneDiff(deg,ch){var r=CHORDS[ch].root,best=99;for(var o=-7;o<=14;o+=7)for(var iv of[0,2,4]){var d=(r+iv+o)-deg;if(Math.abs(d)<Math.abs(best))best=d}return best}
function features(s){var e=EMO[s.emo],down=(s.beat%4===0)?1:0,ct=chordToneDiff(s.deg,s.chord);
 var f=[1,s.prev/2,(s.deg-7)/7,Math.sin(s.deg*0.9),Math.cos(s.deg*0.9),s.beat/8,down,ct/4,down*ct/4,e.dir,s.prev*e.dir/2,(s.deg-7)*e.dir/7];
 for(var i=0;i<4;i++)f.push(s.chord===i?1:0);
 for(var j=0;j<4;j++)f.push(s.emo===j?1:0);
 f.push(s.prev*down/2);return f} // 21 rasgos
var NF=21,NO=3;
function lawStep(s,rng){var e=EMO[s.emo],down=(s.beat%4===0)?1:0,ct=chordToneDiff(s.deg,s.chord);
 var base=0.9*s.prev-0.16*(s.deg-7)+0.35*Math.sin(s.deg*0.9)+0.8*down*(ct/2)+e.dir;
 var noise=(rng()+rng()-1)*0.45;
 var step=Math.round(Math.max(-4,Math.min(4,base+noise)));
 var vel=Math.max(0.15,Math.min(1,e.vel+0.12*down+(rng()-0.5)*0.08));
 var dur=(rng()<(s.beat%4===0?0.65:0.25)+(s.emo===1?0.2:0)-(s.emo===3?0.15:0))?1:0;
 return{step:step,vel:vel,dur:dur}}
function newState(emo){return{deg:7,prev:0,beat:0,chord:0,emo:emo}}
function advance(s,out,bar){s.deg=Math.max(0,Math.min(14,s.deg+out.step));s.prev=out.step;s.beat=(s.beat+1)%8;
 if(s.beat%4===0)s.chord=PROG[(bar+ (s.beat===4?1:0))%PROG.length];return s}
function genPhrase(rng,emo,collect,simple){var s=newState(simple?2:emo),rows=[];
 for(var bar=0;bar<2;bar++)for(var b=0;b<8;b++){var f=features(s),o=lawStep(s,rng);
  if(collect)rows.push({f:f,y:[o.step,o.vel,o.dur],deg:s.deg,chord:s.chord,emo:emo,beat:s.beat});
  advance(s,o,bar);if(simple)s.chord=0}
 return rows}
function solve(A,B){var n=A.length,m=B[0].length,M=A.map(function(r,i){return r.concat(B[i])});
 for(var c=0;c<n;c++){var p=c;for(var r=c+1;r<n;r++)if(Math.abs(M[r][c])>Math.abs(M[p][c]))p=r;
  var t=M[c];M[c]=M[p];M[p]=t;var d=M[c][c]||1e-9;
  for(var j=c;j<n+m;j++)M[c][j]/=d;
  for(var r2=0;r2<n;r2++){if(r2===c)continue;var k=M[r2][c];if(k)for(var j2=c;j2<n+m;j2++)M[r2][j2]-=k*M[c][j2]}}
 return M.map(function(r){return r.slice(n)})}
function Learner(){this.XtX=[];this.XtY=[];this.W=[];this.lived=0;this.stage=0;this.history=[];
 for(var i=0;i<NF;i++){this.XtX.push(new Array(NF).fill(0));this.XtY.push(new Array(NO).fill(0));this.W.push(new Array(NO).fill(0))}}
Learner.prototype.live=function(rows){for(var r of rows){for(var i=0;i<NF;i++){for(var j=0;j<NF;j++)this.XtX[i][j]+=r.f[i]*r.f[j];
  for(var k=0;k<NO;k++)this.XtY[i][k]+=r.f[i]*r.y[k]}}this.lived++;
 var A=this.XtX.map(function(row,i){return row.map(function(v,j){return v+(i===j?60:0)})});
 this.W=solve(A,this.XtY.map(function(r){return r.slice()}))};
Learner.prototype.predict=function(f,W){W=W||this.W;var o=[0,0,0];
 for(var i=0;i<NF;i++)for(var k=0;k<NO;k++)o[k]+=f[i]*W[i][k];
 return{step:Math.round(Math.max(-4,Math.min(4,o[0]))),vel:Math.max(0.15,Math.min(1,o[1])),dur:o[2]>0.5?1:0,raw:o}};
function sealedRows(seed,nPhrases){var rng=mulberry32(seed),rows=[];
 for(var p=0;p<nPhrases;p++)rows=rows.concat(genPhrase(rng,p%4,true));return rows}
function accuracy(learner,rows,W){var ok=0;for(var r of rows)if(learner.predict(r.f,W).step===r.y[0])ok++;return ok/rows.length}
function revuelto(W,seed){var rng=mulberry32(seed),idx=W.map(function(_,i){return i});
 for(var i=idx.length-1;i>0;i--){var j=Math.floor(rng()*(i+1)),t=idx[i];idx[i]=idx[j];idx[j]=t}
 return idx.map(function(i){return W[i].slice()})}
function runExperiment(){var L=new Learner(),rng=mulberry32(12345);
 var val=sealedRows(777000,60),sealed=sealedRows(900000,260); // 4160 pasos sellados
 var acc20=null,stages=[0],thresholds=[0.35,0.50,0.62,0.72];
 for(var p=0;p<240;p++){L.live(genPhrase(rng,p%4,true,p<40));
  if(p===19)acc20=accuracy(L,sealed);
  if((p+1)%20===0){var va=accuracy(L,val);L.history.push({phrases:p+1,val:va});
   while(L.stage<4&&va>=thresholds[L.stage]){L.stage++;stages.push(L.stage)}}}
 var acc=accuracy(L,sealed),rev=accuracy(L,sealed,revuelto(L.W,99));
 var zero=new Learner(),accZero=accuracy(zero,sealed);
 var constOk=sealed.filter(function(r){return r.y[0]===0}).length/sealed.length;
 // emociones: generar con el aprendiz por emocion y medir direccion/velocidad
 var emoStats=EMO.map(function(e,ei){var s=newState(ei),steps=0,vels=0,n=64;
  for(var i=0;i<n;i++){var o=L.predict(features(s));steps+=o.step;vels+=o.vel;advance(s,o,Math.floor(i/8))}
  return{name:e.name,tempo:e.tempo,mode:e.mode?'mayor':'menor',meanStep:steps/n,meanVel:vels/n}});
 var emoOk=(emoStats[0].meanStep>emoStats[1].meanStep&&emoStats[3].tempo>emoStats[2].tempo&&
  emoStats[3].meanVel>emoStats[1].meanVel&&emoStats[0].mode!==emoStats[1].mode)?4:0;
 return{sealedSteps:sealed.length,acc:acc,acc20:acc20,revuelto:rev,zero:accZero,constante:constOk,
  stage:L.stage,stages:stages,history:L.history,emoStats:emoStats,emoOk:emoOk,
  weights:NF*NO,bytes:NF*NO*4,learner:L}}
if(typeof module!=='undefined')module.exports={mulberry32:mulberry32,EMO:EMO,CHORDS:CHORDS,features:features,
 lawStep:lawStep,newState:newState,advance:advance,genPhrase:genPhrase,Learner:Learner,
 sealedRows:sealedRows,accuracy:accuracy,revuelto:revuelto,runExperiment:runExperiment,NF:NF,NO:NO};
