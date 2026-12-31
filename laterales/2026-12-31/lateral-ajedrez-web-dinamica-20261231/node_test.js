
const C=require('./core.js');
const learner=C.makeLearner();const gens=[];let seed=1000;
const dist=(a,b)=>Math.sqrt(a.reduce((s,v,i)=>s+(v-b[i])**2,0));
let prev=learner.w.slice();
for(let g=0;g<3;g++){
  for(let i=0;i<30;i++)C.selfPlayGame(learner,C.mulberry32(seed++),null);
  gens.push({gen:g,pesos:learner.w.map(v=>+v.toFixed(4)),
             cambio:+dist(learner.w,prev).toFixed(4)});
  prev=learner.w.slice();}
const antes=learner.w.slice();
C.selfPlayGame(learner,C.mulberry32(seed++),null);
const cambio_partida=+dist(learner.w,antes).toFixed(6);
const sellado=C.matchScore({kind:'weights',w:learner.w},
                           {kind:'random'},20,7000);
console.log(JSON.stringify({gens,cambio_partida,sellado,
  ilegales:C.illegal,partidas:learner.games,
  posiciones:learner.positions}));
