// Nucleo mundo3d: misma ciudad/rasgos/ridge que experiment.py.
// Sin dependencias; en navegador y en node (verificacion).
const N=12, BUILDINGS=new Set();
for(const [bx,by] of [[2,2],[7,2],[2,7],[7,7],[5,5]])
  for(const dx of [0,1]) for(const dy of [0,1]) BUILDINGS.add((bx+dx)+","+(by+dy));
const ACTIONS=[[1,0],[-1,0],[0,1],[0,-1]];
const NAMES=["cerca_meta","choque","trafico","calle","revisita","borde"];
function rng(seed){let a=seed>>>0;return()=>{a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
function freeCells(){const c=[];for(let x=0;x<N;x++)for(let y=0;y<N;y++)if(!BUILDINGS.has(x+","+y))c.push([x,y]);return c;}
function makeEpisode(r){const cells=freeCells();let s,g;do{s=cells[Math.floor(r()*cells.length)];g=cells[Math.floor(r()*cells.length)];}while(Math.abs(s[0]-g[0])+Math.abs(s[1]-g[1])<9);
  const cars=[];for(const row of [0,5,11])cars.push([Math.floor(r()*N),row,1]);for(const col of [0,11])cars.push([col,Math.floor(r()*N),0]);return{s,g,cars};}
function features(cand,goal,cars,visited,collision){
  const dist=Math.abs(cand[0]-goal[0])+Math.abs(cand[1]-goal[1]);
  return[-dist/22,collision?1:0,cars.some(c=>c[0]===cand[0]&&c[1]===cand[1])?1:0,
    ([0,4,9,11].includes(cand[0])||[0,4,9,11].includes(cand[1]))?1:0,
    -Math.min(visited[cand[0]+","+cand[1]]||0,3)/3,
    (cand[0]===0||cand[0]===N-1||cand[1]===0||cand[1]===N-1)?1:0];}
function solve(A,b){const n=b.length,M=A.map((row,i)=>[...row,b[i]]);
  for(let c=0;c<n;c++){let p=c;for(let r=c;r<n;r++)if(Math.abs(M[r][c])>Math.abs(M[p][c]))p=r;[M[c],M[p]]=[M[p],M[c]];
    const piv=M[c][c]||1e-12;for(let r=0;r<n;r++)if(r!==c){const f=M[r][c]/piv;for(let k=c;k<=n;k++)M[r][k]-=f*M[c][k];}}
  return M.map((row,i)=>row[n]/(row[i]||1e-12));}
class Learner{constructor(){this.w=[0,0,0,0,0,0];this.xtx=Array.from({length:6},()=>[0,0,0,0,0,0]);this.xty=[0,0,0,0,0,0];this.episodes=0;}
  update(trans){for(const[f,ret]of trans)for(let i=0;i<6;i++){this.xty[i]+=f[i]*ret;for(let j=0;j<6;j++)this.xtx[i][j]+=f[i]*f[j];}
    const A=this.xtx.map((row,i)=>row.map((v,j)=>v+(i===j?1:0)));this.w=solve(A,[...this.xty]);this.episodes++;}}
function runEpisode(weights,seed,epsilon,learner){
  const r=rng(seed);let{s:pos,g:goal,cars}=makeEpisode(r);const visited={};visited[pos]=1;const traj=[];let illegal=0;
  for(let step=0;step<80;step++){
    const cands=ACTIONS.map(([dx,dy])=>{const nx=pos[0]+dx,ny=pos[1]+dy;
      const collision=!(nx>=0&&nx<N&&ny>=0&&ny<N)||BUILDINGS.has(nx+","+ny);
      const cand=collision?pos:[nx,ny];const f=features(cand,goal,cars,visited,collision);
      return{score:f.reduce((a,x,i)=>a+weights[i]*x,0),cand,f,collision};});
    let pick;if(r()<epsilon)pick=cands[Math.floor(r()*4)];
    else{const best=Math.max(...cands.map(c=>c.score));const ties=cands.filter(c=>c.score>=best-1e-12);pick=ties[Math.floor(r()*ties.length)];}
    if(BUILDINGS.has(pick.cand[0]+","+pick.cand[1]))illegal++;
    let reward=-0.05-(pick.collision?1:0);pos=pick.cand;visited[pos]=(visited[pos]||0)+1;
    for(const c of cars){if(c[2]===1)c[0]=(c[0]+1)%N;else c[1]=(c[1]+1)%N;
      if(BUILDINGS.has(c[0]+","+c[1])){if(c[2]===1)c[0]=(c[0]+1)%N;else c[1]=(c[1]+1)%N;}}
    if(cars.some(c=>c[0]===pos[0]&&c[1]===pos[1]))reward-=2;
    const done=pos[0]===goal[0]&&pos[1]===goal[1];if(done)reward+=10;
    traj.push([pick.f,reward]);if(done)break;}
  const success=pos[0]===goal[0]&&pos[1]===goal[1];
  if(learner){const trans=[];let ret=0;for(let i=traj.length-1;i>=0;i--){ret=traj[i][1]+0.95*ret;trans.push([traj[i][0],ret]);}learner.update(trans);}
  return{success,steps:traj.length,illegal};}
function evaluate(weights,seeds){let ok=0,steps=0,illegal=0;for(const s of seeds){const r=runEpisode(weights,s,0,null);ok+=r.success?1:0;steps+=r.steps;illegal+=r.illegal;}
  return{success_pct:Math.round(10000*ok/seeds.length)/100,mean_steps:Math.round(100*steps/seeds.length)/100,illegal,n:seeds.length};}
if(typeof module!=="undefined")module.exports={N,BUILDINGS,NAMES,Learner,runEpisode,evaluate,features,makeEpisode,rng};
