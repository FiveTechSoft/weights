"use strict";
// Go 7x7 self-play: captura real por libertades, ko simple,
// voraz con 6 pesos, reescritura ridge tras cada partida.
const GN=7;
function grng(seed){let a=seed>>>0;return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
function ggroup(b,start){const col=b[start],stack=[start],seen=new Set([start]),libs=new Set();
 while(stack.length){const s=stack.pop(),r=(s/GN)|0,f=s%GN;
  for(const[dr,df]of[[1,0],[-1,0],[0,1],[0,-1]]){const rr=r+dr,ff=f+df;
   if(rr<0||rr>=GN||ff<0||ff>=GN)continue;const t=rr*GN+ff;
   if(b[t]===0)libs.add(t);else if(b[t]===col&&!seen.has(t)){seen.add(t);stack.push(t);}}}
 return{cells:[...seen],libs:libs.size};}
function gtry(b,sq,col,prevKey){if(b[sq]!==0)return null;const nb=b.slice();nb[sq]=col;
 let captured=0;const r=(sq/GN)|0,f=sq%GN;
 for(const[dr,df]of[[1,0],[-1,0],[0,1],[0,-1]]){const rr=r+dr,ff=f+df;
  if(rr<0||rr>=GN||ff<0||ff>=GN)continue;const t=rr*GN+ff;
  if(nb[t]===-col){const g=ggroup(nb,t);
   if(g.libs===0){captured+=g.cells.length;for(const c of g.cells)nb[c]=0;}}}
 const own=ggroup(nb,sq);if(own.libs===0)return null;
 if(nb.join(",")===prevKey)return null;
 return{board:nb,captured,ownLibs:own.libs};}
function gfeatures(b,sq,col,res){const r=(sq/GN)|0,f=sq%GN;
 let adjOwn=0,adjFoe=0,empty=0;
 for(const[dr,df]of[[1,0],[-1,0],[0,1],[0,-1]]){const rr=r+dr,ff=f+df;
  if(rr<0||rr>=GN||ff<0||ff>=GN)continue;const v=b[rr*GN+ff];
  if(v===col)adjOwn++;else if(v===-col)adjFoe++;else empty++;}
 const edge=(r===0||f===0||r===GN-1||f===GN-1)?1:0;
 const center=1-(Math.abs(r-3)+Math.abs(f-3))/6;
 return[res.captured,Math.min(res.ownLibs,4)/4,adjFoe/4,adjOwn/4,center,edge?0:1];}
function gscore(b){let s=0;for(const v of b)s+=v;return s;}
function gplay(w,seed,onMove){const rng=grng(seed);let b=new Array(GN*GN).fill(0);
 let prevKey="",passes=0,illegal=0;const frames=[],chosen={1:[],"-1":[]};
 for(let ply=0;ply<140&&passes<2;ply++){const col=ply%2===0?1:-1;
  const options=[];
  for(let sq=0;sq<GN*GN;sq++){const res=gtry(b,sq,col,prevKey);
   if(res){const feat=gfeatures(b,sq,col,res);
    options.push({sq,res,feat,score:feat.reduce((a,x,i)=>a+w[i]*x,0)+rng()*0.35});}}
  if(!options.length){passes++;continue;}
  options.sort((a,b2)=>b2.score-a.score);const pick=options[0];
  if(b[pick.sq]!==0)illegal++;
  prevKey=b.join(",");b=pick.res.board;passes=0;
  chosen[col].push(pick.feat);frames.push({board:b.slice(),sq:pick.sq,col});
  if(onMove)onMove(b.slice(),pick.sq,col);}
 const res=gscore(b)>0?1:gscore(b)<0?-1:0;
 return{res,frames,chosen,illegal,score:gscore(b)};}
function gridge(A,c,lam){const n=c.length,M=A.map((row,i)=>row.concat([c[i]]));
 for(let i=0;i<n;i++)M[i][i]+=lam;
 for(let col=0;col<n;col++){let piv=col;
  for(let r=col+1;r<n;r++)if(Math.abs(M[r][col])>Math.abs(M[piv][col]))piv=r;
  [M[col],M[piv]]=[M[piv],M[col]];
  for(let r=0;r<n;r++){if(r===col)continue;const f=M[r][col]/M[col][col];
   for(let k=col;k<=n;k++)M[r][k]-=f*M[col][k];}}
 return M.map((row,i)=>row[n]/row[i]);}
function makeGoLearner(){const A=Array.from({length:6},()=>new Array(6).fill(0));
 const c=new Array(6).fill(0);let games=0;
 return{w:new Array(6).fill(0),get games(){return games;},
  learn(g){games++;
   for(const col of[1,-1])for(const x of g.chosen[col]){
    const y=g.res*col;for(let i=0;i<6;i++){c[i]+=x[i]*y;
     for(let j=0;j<6;j++)A[i][j]+=x[i]*x[j];}}
   this.w=gridge(A,c,8);return this.w;}};}
if(typeof module!=="undefined")module.exports={GN,gplay,makeGoLearner,grng};
