// Nucleo compartido pagina/node: ciudad 24x24, agente que
// reescribe 10 pesos tras cada episodio (ridge cerrado).
"use strict";
const N=24, ACTIONS=[[1,0],[-1,0],[0,1],[0,-1]];
const NAMES=["cerca_meta","progreso","choque","trafico","trafico_cerca","calle","revisita","borde","acera_parque","recto"];
const STAGES=[
 {n:12,max_h:1,materials:6,light:1,prop_types:0,agents:5},
 {n:16,max_h:3,materials:12,light:2,prop_types:1,agents:10},
 {n:20,max_h:5,materials:18,light:3,prop_types:2,agents:16},
 {n:24,max_h:8,materials:24,light:4,prop_types:3,agents:24}];
function rng32(seed){let a=seed>>>0;return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
function isRoad(x,y){return x%6===0||y%6===0;}
function isBuilding(x,y){return !isRoad(x,y)&&[2,3].includes(x%6)&&[2,3].includes(y%6);}
function cellHash(x,y){return (Math.imul(x,73856093)^Math.imul(y,19349663))>>>0;}
function visualIndex(s){let faces=0,props=0,buildings=0;
 for(let x=0;x<s.n;x++)for(let y=0;y<s.n;y++){faces++;
  if(!isRoad(x,y)&&[2,3].includes(x%6)&&[2,3].includes(y%6)){buildings++;faces+=2*(1+cellHash(x,y)%s.max_h)+1;}
  else if(s.prop_types&&!isRoad(x,y)){const p=cellHash(x,y)%(s.prop_types+1);props+=p;faces+=3*p;}}
 const index=faces*(1+s.materials/24)*(1+s.light/4)*(1+s.prop_types/3);
 return {...s,faces,props,buildings,index:Math.round(index*10)/10};}
function freeCells(){const c=[];for(let x=0;x<N;x++)for(let y=0;y<N;y++)if(!isBuilding(x,y))c.push([x,y]);return c;}
function makeEpisode(rng){const cells=freeCells();let s,g;
 do{s=cells[Math.floor(rng()*cells.length)];g=cells[Math.floor(rng()*cells.length)];}
 while(Math.abs(s[0]-g[0])+Math.abs(s[1]-g[1])<24);
 const cars=[];for(let i=0;i<16;i++){if(i%2===0)cars.push([Math.floor(rng()*N),6*Math.floor(rng()*4),1]);else cars.push([6*Math.floor(rng()*4),Math.floor(rng()*N),0]);}
 return {pos:s,goal:g,cars};}
function features(pos,cand,goal,cars,visited,collision,prev,action){
 const dOld=Math.abs(pos[0]-goal[0])+Math.abs(pos[1]-goal[1]);
 const dNew=Math.abs(cand[0]-goal[0])+Math.abs(cand[1]-goal[1]);
 const traffic=cars.some(c=>c[0]===cand[0]&&c[1]===cand[1])?1:0;
 const near=cars.some(c=>Math.abs(c[0]-cand[0])+Math.abs(c[1]-cand[1])===1)?1:0;
 const road=isRoad(cand[0],cand[1])?1:0;
 const border=(cand[0]===0||cand[0]===N-1||cand[1]===0||cand[1]===N-1)?1:0;
 return [-dNew/46,dOld-dNew,collision?1:0,traffic,near,road,
  -Math.min(visited[cand[0]+","+cand[1]]||0,3)/3,border,1-road,
  (prev&&action[0]===prev[0]&&action[1]===prev[1])?1:0];}
function solve(A,b){const n=b.length,M=A.map((r,i)=>[...r,b[i]]);
 for(let c=0;c<n;c++){let p=c;for(let r=c;r<n;r++)if(Math.abs(M[r][c])>Math.abs(M[p][c]))p=r;
  [M[c],M[p]]=[M[p],M[c]];const piv=M[c][c]||1e-12;
  for(let r=0;r<n;r++)if(r!==c){const f=M[r][c]/piv;for(let k=c;k<=n;k++)M[r][k]-=f*M[c][k];}}
 return M.map((r,i)=>r[n]/(r[i]||1e-12));}
class Learner{constructor(){this.w=Array(10).fill(0);
  this.xtx=Array.from({length:10},()=>Array(10).fill(0));this.xty=Array(10).fill(0);this.episodes=0;}
 update(transitions){for(const [f,ret] of transitions)for(let i=0;i<10;i++){this.xty[i]+=f[i]*ret;
   for(let j=0;j<10;j++)this.xtx[i][j]+=f[i]*f[j];}
  const A=this.xtx.map((r,i)=>r.map((v,j)=>v+(i===j?1:0)));
  this.w=solve(A,[...this.xty]);this.episodes++;}}
function runEpisode(weights,seed,epsilon,learner){
 const rng=rng32(seed);let {pos,goal,cars}=makeEpisode(rng);
 const visited={};visited[pos[0]+","+pos[1]]=1;const traj=[];let prev=null,illegal=0;
 for(let step=0;step<160;step++){const cands=[];
  for(const action of ACTIONS){const nx=pos[0]+action[0],ny=pos[1]+action[1];
   const collision=!(nx>=0&&nx<N&&ny>=0&&ny<N)||isBuilding(nx,ny);
   const cand=collision?pos:[nx,ny];
   const f=features(pos,cand,goal,cars,visited,collision,prev,action);
   cands.push({score:f.reduce((a,x,i)=>a+x*weights[i],0),cand,f,collision,action});}
  let pick;if(rng()<epsilon)pick=cands[Math.floor(rng()*4)];
  else{const best=Math.max(...cands.map(c=>c.score));
   const ties=cands.filter(c=>c.score>=best-1e-12);pick=ties[Math.floor(rng()*ties.length)];}
  if(isBuilding(pick.cand[0],pick.cand[1]))illegal++;
  const dOld=Math.abs(pos[0]-goal[0])+Math.abs(pos[1]-goal[1]);
  let reward=-0.05;if(pick.collision)reward-=1;
  if(visited[pick.cand[0]+","+pick.cand[1]])reward-=0.2;
  pos=pick.cand;prev=pick.action;
  const dNew=Math.abs(pos[0]-goal[0])+Math.abs(pos[1]-goal[1]);
  reward+=0.3*(dOld-dNew);
  visited[pos[0]+","+pos[1]]=(visited[pos[0]+","+pos[1]]||0)+1;
  for(const c of cars){if(c[2]===1)c[0]=(c[0]+1)%N;else c[1]=(c[1]+1)%N;}
  if(cars.some(c=>c[0]===pos[0]&&c[1]===pos[1]))reward-=2;
  const done=pos[0]===goal[0]&&pos[1]===goal[1];if(done)reward+=10;
  traj.push([pick.f,reward]);if(done)break;}
 if(learner){const tr=[];let ret=0;
  for(let i=traj.length-1;i>=0;i--){ret=traj[i][1]+0.95*ret;tr.push([traj[i][0],ret]);}
  learner.update(tr);}
 return {success:pos[0]===goal[0]&&pos[1]===goal[1],steps:traj.length,illegal};}
function evaluate(weights,seeds){const rs=seeds.map(s=>runEpisode(weights,s,0));
 return {success_pct:Math.round(10000*rs.filter(r=>r.success).length/rs.length)/100,
  mean_steps:Math.round(100*rs.reduce((a,r)=>a+r.steps,0)/rs.length)/100,
  illegal:rs.reduce((a,r)=>a+r.illegal,0),n:rs.length};}

// API paso a paso para animar la pagina con la misma ley:
// createRun/stepRun replican runEpisode (epsilon 0 en pantalla);
// al terminar, finishRun reescribe pesos con learner.update.
function createRun(seed){const rng=rng32(seed);const ep=makeEpisode(rng);
 const visited={};visited[ep.pos[0]+","+ep.pos[1]]=1;
 return {rng,pos:ep.pos,goal:ep.goal,cars:ep.cars,visited,traj:[],prev:null,steps:0,done:false,success:false};}
function stepRun(run,weights){if(run.done)return run;const cands=[];
 for(const action of ACTIONS){const nx=run.pos[0]+action[0],ny=run.pos[1]+action[1];
  const collision=!(nx>=0&&nx<N&&ny>=0&&ny<N)||isBuilding(nx,ny);
  const cand=collision?run.pos:[nx,ny];
  const f=features(run.pos,cand,run.goal,run.cars,run.visited,collision,run.prev,action);
  cands.push({score:f.reduce((a,x,i)=>a+x*weights[i],0),cand,f,collision,action});}
 const best=Math.max(...cands.map(c=>c.score));
 const ties=cands.filter(c=>c.score>=best-1e-12);
 const pick=ties[Math.floor(run.rng()*ties.length)];
 const dOld=Math.abs(run.pos[0]-run.goal[0])+Math.abs(run.pos[1]-run.goal[1]);
 let reward=-0.05;if(pick.collision)reward-=1;
 if(run.visited[pick.cand[0]+","+pick.cand[1]])reward-=0.2;
 run.pos=pick.cand;run.prev=pick.action;run.steps++;
 const dNew=Math.abs(run.pos[0]-run.goal[0])+Math.abs(run.pos[1]-run.goal[1]);
 reward+=0.3*(dOld-dNew);
 run.visited[run.pos[0]+","+run.pos[1]]=(run.visited[run.pos[0]+","+run.pos[1]]||0)+1;
 for(const c of run.cars){if(c[2]===1)c[0]=(c[0]+1)%N;else c[1]=(c[1]+1)%N;}
 if(run.cars.some(c=>c[0]===run.pos[0]&&c[1]===run.pos[1]))reward-=2;
 run.success=run.pos[0]===run.goal[0]&&run.pos[1]===run.goal[1];
 if(run.success)reward+=10;
 run.traj.push([pick.f,reward]);
 if(run.success||run.steps>=160)run.done=true;
 return run;}
function finishRun(run,learner){const tr=[];let ret=0;
 for(let i=run.traj.length-1;i>=0;i--){ret=run.traj[i][1]+0.95*ret;tr.push([run.traj[i][0],ret]);}
 learner.update(tr);return run;}
if(typeof module!=="undefined")module.exports={N,NAMES,STAGES,visualIndex,isRoad,isBuilding,cellHash,Learner,runEpisode,evaluate,rng32,makeEpisode,createRun,stepRun,finishRun};
