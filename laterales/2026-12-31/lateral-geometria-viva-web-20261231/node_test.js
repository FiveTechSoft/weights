const C=require("./core.js");
const gens=[0,5,10,20,40,80,160];let prev=null;const out={generations:[]};
for(const n of gens){const W=n===0?C.zeroW():C.train(n,424242);
  const m=C.metrics(W);
  let dist=null;if(prev){let s=0;for(let i=0;i<C.NF;i++)for(let j=0;j<2;j++)s+=(W[i][j]-prev[i][j])**2;dist=Math.sqrt(s);}
  out.generations.push({n,...m,dist_prev:dist});prev=W;
  if(n===160){out.final_W=W;out.shuffled=C.metrics(C.shuffledW(W,99));
    out.constant=C.metrics(C.zeroW());out.base=C.metrics(C.trueW());}}
console.log(JSON.stringify(out,null,1));
