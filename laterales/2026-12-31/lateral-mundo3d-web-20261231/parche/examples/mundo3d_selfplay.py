"""Miniatura 3D tipo ciudad abierta: agente que autoaprende
reescribiendo sus 6 pesos tras cada episodio (ridge cerrado,
sin gradientes ni maestro). Solo stdlib. No es GTA real:
ciudad voxel de juguete 12x12, rasgos dados, valores
descubiertos viviendo episodios."""
import json, math, random, sys, time

N = 12
BUILDINGS = set()
for bx, by in [(2,2),(7,2),(2,7),(7,7),(5,5)]:
    for dx in (0,1):
        for dy in (0,1):
            BUILDINGS.add((bx+dx, by+dy))
ROADS_X = {0,4,9,11}; ROADS_Y = {0,4,9,11}
ACTIONS = [(1,0),(-1,0),(0,1),(0,-1)]
NAMES = ["cerca_meta","choque","trafico","calle","revisita","borde"]

def free_cells():
    return [(x,y) for x in range(N) for y in range(N)
            if (x,y) not in BUILDINGS]

def make_episode(rng):
    cells = free_cells()
    while True:
        s = rng.choice(cells); g = rng.choice(cells)
        if abs(s[0]-g[0]) + abs(s[1]-g[1]) >= 9:
            break
    cars = []
    for row in (0,5,11):
        cars.append([rng.randrange(N), row, 1])
    for col in (0,11):
        cars.append([col, rng.randrange(N), 0])
    return s, g, cars

def features(pos, cand, goal, cars, visited, collision):
    dist = abs(cand[0]-goal[0]) + abs(cand[1]-goal[1])
    traffic = 1.0 if any((c[0],c[1]) == cand for c in cars) else 0.0
    road = 1.0 if cand[0] in ROADS_X or cand[1] in ROADS_Y else 0.0
    border = 1.0 if cand[0] in (0,N-1) or cand[1] in (0,N-1) else 0.0
    return [-dist/22.0, 1.0 if collision else 0.0, traffic,
            road, -min(visited.get(cand,0),3)/3.0, border]

def solve(A, b):
    n = len(b); M = [row[:] + [b[i]] for i,row in enumerate(A)]
    for c in range(n):
        p = max(range(c,n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] or 1e-12
        for r in range(n):
            if r != c:
                f = M[r][c]/piv
                for k in range(c, n+1):
                    M[r][k] -= f*M[c][k]
    return [M[i][n]/(M[i][i] or 1e-12) for i in range(n)]

class Learner:
    def __init__(self):
        self.w = [0.0]*6
        self.xtx = [[0.0]*6 for _ in range(6)]
        self.xty = [0.0]*6
        self.episodes = 0
    def update(self, transitions):
        # transitions: (features, return) de sus propias vivencias
        for f, ret in transitions:
            for i in range(6):
                self.xty[i] += f[i]*ret
                for j in range(6):
                    self.xtx[i][j] += f[i]*f[j]
        A = [[self.xtx[i][j] + (1.0 if i==j else 0.0)
              for j in range(6)] for i in range(6)]
        self.w = solve(A, self.xty[:])
        self.episodes += 1

def run_episode(weights, seed, epsilon, max_steps=80, learner=None):
    rng = random.Random(seed)
    pos, goal, cars = make_episode(rng)
    visited = {pos:1}; traj = []; illegal = 0
    for step in range(max_steps):
        cands = []
        for dx,dy in ACTIONS:
            nx, ny = pos[0]+dx, pos[1]+dy
            collision = not (0 <= nx < N and 0 <= ny < N) or (nx,ny) in BUILDINGS
            cand = pos if collision else (nx,ny)
            f = features(pos, cand, goal, cars, visited, collision)
            score = sum(w*x for w,x in zip(weights,f))
            cands.append((score, cand, f, collision))
        if rng.random() < epsilon:
            score, cand, f, collision = rng.choice(cands)
        else:
            best = max(c[0] for c in cands)
            ties = [c for c in cands if c[0] >= best - 1e-12]
            score, cand, f, collision = rng.choice(ties)
        if cand in BUILDINGS:
            illegal += 1
        reward = -0.05
        if collision: reward -= 1.0
        pos = cand
        visited[pos] = visited.get(pos,0)+1
        # trafico se mueve
        for c in cars:
            if c[2] == 1: c[0] = (c[0]+1) % N
            else: c[1] = (c[1]+1) % N
            if (c[0],c[1]) in BUILDINGS:
                if c[2] == 1: c[0] = (c[0]+1) % N
                else: c[1] = (c[1]+1) % N
        if any((c[0],c[1]) == pos for c in cars):
            reward -= 2.0
        done = pos == goal
        if done: reward += 10.0
        traj.append((f, reward))
        if done:
            break
    success = pos == goal
    if learner is not None:
        transitions = []; ret = 0.0
        for f, r in reversed(traj):
            ret = r + 0.95*ret
            transitions.append((f, ret))
        learner.update(transitions)
    return {"success": success, "steps": len(traj), "illegal": illegal}

def evaluate(weights, seeds):
    rs = [run_episode(weights, s, 0.0) for s in seeds]
    return {"success_pct": round(100*sum(r["success"] for r in rs)/len(rs),2),
            "mean_steps": round(sum(r["steps"] for r in rs)/len(rs),2),
            "illegal": sum(r["illegal"] for r in rs), "n": len(rs)}

def main():
    quick = "--quick" in sys.argv
    t0 = time.time()
    learner = Learner()
    history = [learner.w[:]]
    life = 80 if quick else 300
    for i in range(life):
        run_episode(learner.w, 1000+i, 0.25, learner=learner)
        if (i+1) % (20 if quick else 100) == 0:
            history.append(learner.w[:])
    sealed = list(range(9000, 9060))
    shuffled = learner.w[1:] + learner.w[:1]
    hand = [5.0,-5.0,-3.0,0.5,2.0,-0.5]
    res = {
        "weights": [round(x,4) for x in learner.w],
        "weight_names": NAMES,
        "history": [[round(x,4) for x in h] for h in history],
        "life_episodes": life,
        "sealed_learner": evaluate(learner.w, sealed),
        "sealed_zero": evaluate([0.0]*6, sealed),
        "sealed_shuffled": evaluate(shuffled, sealed),
        "sealed_hand": evaluate(hand, sealed),
        "bytes": 12,
        "cpu_seconds": round(time.time()-t0,3),
    }
    res["I"] = round((res["sealed_learner"]["success_pct"]
                      - res["sealed_shuffled"]["success_pct"])/12*1000,1)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not quick:
        with open("results.json","w",encoding="utf-8") as fh:
            json.dump(res, fh, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
