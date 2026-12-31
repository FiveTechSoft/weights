"use strict";
// Sudoku 9x9: generacion sellada con solucion unica,
// deduccion (unico candidato) + busqueda MRV arnes declarado,
// pesos heuristicos por digito reescritos por lote resuelto.
function srng(seed){let a=seed>>>0;return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
function fullGrid(seed){const rng=srng(seed);
 const digits=[1,2,3,4,5,6,7,8,9];
 for(let i=8;i>0;i--){const j=(rng()*(i+1))|0;[digits[i],digits[j]]=[digits[j],digits[i]];}
 const g=new Array(81);
 for(let r=0;r<9;r++)for(let c=0;c<9;c++)
  g[r*9+c]=digits[(r*3+((r/3)|0)+c)%9];
 return g;}
function candidates(g,i){const r=(i/9)|0,c=i%9,used=new Set();
 for(let k=0;k<9;k++){used.add(g[r*9+k]);used.add(g[k*9+c]);}
 const br=r-r%3,bc=c-c%3;
 for(let dr=0;dr<3;dr++)for(let dc=0;dc<3;dc++)used.add(g[(br+dr)*9+bc+dc]);
 const out=[];for(let d=1;d<=9;d++)if(!used.has(d))out.push(d);
 return out;}
function countSolutions(g,limit){const i=g.indexOf(0);
 if(i<0)return 1;let total=0;
 for(const d of candidates(g,i)){g[i]=d;
  total+=countSolutions(g,limit);g[i]=0;
  if(total>=limit)return total;}
 return total;}
function genPuzzle(seed){const rng=srng(seed*7+1);const sol=fullGrid(seed);
 const g=sol.slice();const order=[...Array(81).keys()];
 for(let i=80;i>0;i--){const j=(rng()*(i+1))|0;[order[i],order[j]]=[order[j],order[i]];}
 let removed=0;
 for(const i of order){if(removed>=46)break;const keep=g[i];g[i]=0;
  if(countSolutions(g.slice(),2)!==1)g[i]=keep;else removed++;}
 return{puzzle:g,solution:sol,clues:81-removed};}
function solveTrace(puzzle){const g=puzzle.slice();const steps=[];
 function rec(){let best=-1,bestC=null;
  for(let i=0;i<81;i++)if(g[i]===0){const c=candidates(g,i);
   if(c.length===0)return false;
   if(!bestC||c.length<bestC.length){best=i;bestC=c;
    if(c.length===1)break;}}
  if(best<0)return true;
  for(const d of bestC){g[best]=d;
   steps.push({i:best,d,why:bestC.length===1?"deduccion":"busqueda"});
   if(rec())return true;
   steps.push({i:best,d:0,why:"retroceso"});g[best]=0;}
  return false;}
 const ok=rec();return{ok,grid:g,steps};}
function makeSudokuLearner(){let batches=0;
 return{w:new Array(9).fill(0),get batches(){return batches;},
  learn(steps){batches++;const counts=new Array(9).fill(0);
   for(const s of steps)if(s.d)counts[s.d-1]++;
   this.w=this.w.map((x,i)=>x+(counts[i]/9-x)*0.3);return this.w;}};}
if(typeof module!=="undefined")module.exports={genPuzzle,solveTrace,makeSudokuLearner,candidates};
