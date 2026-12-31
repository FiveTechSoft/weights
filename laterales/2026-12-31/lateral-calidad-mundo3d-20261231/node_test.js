const C=require("./core.js");
const learner=new C.Learner();
for(let i=0;i<600;i++)C.runEpisode(learner.w,2000+i,0.2,learner);
const sealed=Array.from({length:80},(_,i)=>12000+i);
const out={weights:learner.w.map(x=>Math.round(x*10000)/10000),
 stages:C.STAGES.map(C.visualIndex),
 sealed_learner:C.evaluate(learner.w,sealed),
 sealed_zero:C.evaluate(Array(10).fill(0),sealed),
 sealed_shuffled:C.evaluate([...learner.w.slice(1),learner.w[0]],sealed)};
console.log(JSON.stringify(out,null,2));
