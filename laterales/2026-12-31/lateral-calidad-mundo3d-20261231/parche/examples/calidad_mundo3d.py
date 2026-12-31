"""Escalera de calidad de mundo 3D: riqueza visual medible y
comportamiento que autoaprende reescribiendo 10 pesos tras
cada episodio (ridge cerrado, sin gradientes ni maestro).
Solo stdlib. Ciudad de juguete; el indice visual es un proxy
de riqueza de escena, no fotorrealismo."""
import json, random, sys, time

N = 24
ACTIONS = [(1,0),(-1,0),(0,1),(0,-1)]
NAMES = ["cerca_meta","progreso","choque","trafico","trafico_cerca",
         "calle","revisita","borde","acera_parque","recto"]

def is_road(x,y): return x % 6 == 0 or y % 6 == 0
def is_building(x,y):
    return (not is_road(x,y)) and x % 6 in (2,3) and y % 6 in (2,3)
def cell_hash(x,y): return (x*73856093 ^ y*19349663) & 0xffffffff

STAGES = [
    {"n":12,"max_h":1,"materials":6,"light":1,"prop_types":0,"agents":5},
    {"n":16,"max_h":3,"materials":12,"light":2,"prop_types":1,"agents":10},
    {"n":20,"max_h":5,"materials":18,"light":3,"prop_types":2,"agents":16},
    {"n":24,"max_h":8,"materials":24,"light":4,"prop_types":3,"agents":24},
]

def visual_index(stage):
    n = stage["n"]; faces = 0; buildings = 0; props = 0
    for x in range(n):
        for y in range(n):
            faces += 1  # suelo
            bx = x % 6 in (2,3) and y % 6 in (2,3) and not is_road(x,y)
            if bx:
                buildings += 1
                h = 1 + cell_hash(x,y) % stage["max_h"]
                faces += 2*h + 1  # laterales por nivel + techo
            elif stage["prop_types"] and not is_road(x,y):
                p = cell_hash(x,y) % (stage["prop_types"]+1)
                props += p; faces += 3*p
    idx = (faces * (1 + stage["materials"]/24.0)
           * (1 + stage["light"]/4.0)
           * (1 + stage["prop_types"]/3.0))
    return {"faces":faces,"buildings":buildings,"props":props,
            "index":round(idx,1), **stage}

def free_cells():
    return [(x,y) for x in range(N) for y in range(N)
            if not is_building(x,y)]

def make_episode(rng):
    cells = free_cells()
    while True:
        s = rng.choice(cells); g = rng.choice(cells)
        if abs(s[0]-g[0]) + abs(s[1]-g[1]) >= 24: break
    cars = []
    for i in range(16):
        if i % 2 == 0: cars.append([rng.randrange(N), 6*rng.randrange(4), 1])
        else: cars.append([6*rng.randrange(4), rng.randrange(N), 0])
    return s, g, cars

def features(pos, cand, goal, cars, visited, collision, prev_dir, action):
    d_old = abs(pos[0]-goal[0]) + abs(pos[1]-goal[1])
    d_new = abs(cand[0]-goal[0]) + abs(cand[1]-goal[1])
    traffic = 1.0 if any((c[0],c[1]) == cand for c in cars) else 0.0
    near = 1.0 if any(abs(c[0]-cand[0])+abs(c[1]-cand[1]) == 1
                      for c in cars) else 0.0
    road = 1.0 if is_road(*cand) else 0.0
    border = 1.0 if cand[0] in (0,N-1) or cand[1] in (0,N-1) else 0.0
    return [-d_new/46.0, float(d_old-d_new), 1.0 if collision else 0.0,
            traffic, near, road, -min(visited.get(cand,0),3)/3.0,
            border, 1.0-road, 1.0 if action == prev_dir else 0.0]

def solve(A,b):
    n=len(b); M=[row[:]+[b[i]] for i,row in enumerate(A)]
    for c in range(n):
        p=max(range(c,n),key=lambda r:abs(M[r][c])); M[c],M[p]=M[p],M[c]
        piv=M[c][c] or 1e-12
        for r in range(n):
            if r!=c:
                f=M[r][c]/piv
                for k in range(c,n+1): M[r][k]-=f*M[c][k]
    return [M[i][n]/(M[i][i] or 1e-12) for i in range(n)]

class Learner:
    def __init__(self):
        self.w=[0.0]*10
        self.xtx=[[0.0]*10 for _ in range(10)]; self.xty=[0.0]*10
        self.episodes=0
    def update(self,transitions):
        for f,ret in transitions:
            for i in range(10):
                self.xty[i]+=f[i]*ret
                for j in range(10): self.xtx[i][j]+=f[i]*f[j]
        A=[[self.xtx[i][j]+(1.0 if i==j else 0.0) for j in range(10)]
           for i in range(10)]
        self.w=solve(A,self.xty[:]); self.episodes+=1

def run_episode(weights,seed,epsilon,max_steps=160,learner=None):
    rng=random.Random(seed); pos,goal,cars=make_episode(rng)
    visited={pos:1}; traj=[]; illegal=0; prev_dir=None
    for step in range(max_steps):
        cands=[]
        for action in ACTIONS:
            nx,ny=pos[0]+action[0],pos[1]+action[1]
            collision=not(0<=nx<N and 0<=ny<N) or is_building(nx,ny)
            cand=pos if collision else (nx,ny)
            f=features(pos,cand,goal,cars,visited,collision,prev_dir,action)
            cands.append((sum(w*x for w,x in zip(weights,f)),cand,f,collision,action))
        if rng.random()<epsilon:
            score,cand,f,collision,action=rng.choice(cands)
        else:
            best=max(c[0] for c in cands)
            ties=[c for c in cands if c[0]>=best-1e-12]
            score,cand,f,collision,action=rng.choice(ties)
        if is_building(*cand): illegal+=1
        d_old=abs(pos[0]-goal[0])+abs(pos[1]-goal[1])
        reward=-0.05
        if collision: reward-=1.0
        if visited.get(cand,0)>0: reward-=0.2
        pos=cand; prev_dir=action
        d_new=abs(pos[0]-goal[0])+abs(pos[1]-goal[1])
        reward+=0.3*(d_old-d_new)
        visited[pos]=visited.get(pos,0)+1
        for c in cars:
            if c[2]==1: c[0]=(c[0]+1)%N
            else: c[1]=(c[1]+1)%N
        if any((c[0],c[1])==pos for c in cars): reward-=2.0
        done=pos==goal
        if done: reward+=10.0
        traj.append((f,reward))
        if done: break
    if learner is not None:
        transitions=[]; ret=0.0
        for f,r in reversed(traj):
            ret=r+0.95*ret; transitions.append((f,ret))
        learner.update(transitions)
    return {"success":pos==goal,"steps":len(traj),"illegal":illegal}

def evaluate(weights,seeds):
    rs=[run_episode(weights,s,0.0) for s in seeds]
    return {"success_pct":round(100*sum(r["success"] for r in rs)/len(rs),2),
            "mean_steps":round(sum(r["steps"] for r in rs)/len(rs),2),
            "illegal":sum(r["illegal"] for r in rs),"n":len(rs)}

def main():
    quick="--quick" in sys.argv; t0=time.time()
    learner=Learner(); history=[learner.w[:]]
    life=120 if quick else 600
    for i in range(life):
        run_episode(learner.w,2000+i,0.2,learner=learner)
        if (i+1)%(30 if quick else 150)==0: history.append(learner.w[:])
    sealed=list(range(12000,12080))
    shuffled=learner.w[1:]+learner.w[:1]
    hand=[5.0,2.0,-5.0,-3.0,-1.0,0.5,2.0,-0.5,0.2,0.3]
    stages=[visual_index(s) for s in STAGES]
    res={"weights":[round(x,4) for x in learner.w],"weight_names":NAMES,
         "history":[[round(x,4) for x in h] for h in history],
         "life_episodes":life,"stages":stages,
         "visual_ratio":round(stages[3]["index"]/stages[0]["index"],2),
         "sealed_learner":evaluate(learner.w,sealed),
         "sealed_zero":evaluate([0.0]*10,sealed),
         "sealed_shuffled":evaluate(shuffled,sealed),
         "sealed_hand":evaluate(hand,sealed),
         "bytes":20,"cpu_seconds":round(time.time()-t0,3)}
    res["I"]=round((res["sealed_learner"]["success_pct"]
                    -res["sealed_shuffled"]["success_pct"])/20*1000,1)
    print(json.dumps(res,indent=2,ensure_ascii=False))
    if not quick:
        with open("results.json","w",encoding="utf-8") as fh:
            json.dump(res,fh,indent=2,ensure_ascii=False)

if __name__=="__main__": main()
