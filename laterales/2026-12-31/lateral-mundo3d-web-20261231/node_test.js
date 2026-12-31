const {Learner,runEpisode,evaluate}=require("./core.js");
const L=new Learner();const hist=[[...L.w]];
for(let i=0;i<300;i++){runEpisode(L.w,1000+i,0.25,L);if((i+1)%100===0)hist.push([...L.w]);}
const sealed=Array.from({length:60},(_,i)=>9000+i);
console.log(JSON.stringify({weights:L.w.map(x=>Math.round(x*10000)/10000),
 history:hist,episodes:L.episodes,
 sealed_learner:evaluate(L.w,sealed),sealed_zero:evaluate([0,0,0,0,0,0],sealed),
 sealed_shuffled:evaluate([...L.w.slice(1),L.w[0]],sealed)},null,2));
