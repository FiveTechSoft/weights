"""Ejemplo WSP-Lang: ajedrez self-play, aprende solo de sus partidas.
Uso: python3 examples/chess_selfplay.py [--quick]
Los 8 pesos se reescriben tras cada generacion (ridge cerrado
sobre posiciones propias); la pagina dinamica del libro lo hace
tras cada partida en el navegador.
Tablero completo simplificado (sin enroque/al paso, promocion a dama).
Evaluacion lineal 8 rasgos, voraz 1 jugada, ridge cerrado sobre
resultados propios. Sellado contra aleatorio/revuelto/base material."""
import json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
P,N,B,R,Q,K = 1,2,3,4,5,6
VAL = {P:1,N:3,B:3,R:5,Q:9,K:0}
CENTER = {27,28,35,36}
KNIGHT = [(-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)]
KINGD = [(dr,df) for dr in(-1,0,1) for df in(-1,0,1) if dr or df]
ROOKD = [(1,0),(-1,0),(0,1),(0,-1)]
BISHOPD = [(1,1),(1,-1),(-1,1),(-1,-1)]
illegal = 0

def start_board():
    b=[0]*64
    back=[R,N,B,Q,K,B,N,R]
    for f,p in enumerate(back):
        b[f]=p; b[8+f]=P; b[48+f]=-P; b[56+f]=-p
    return b

def attacked(b,sq,by_white):
    r,f=divmod(sq,8); s=1 if by_white else -1
    # peones: un peon blanco ataca desde r-1, negro desde r+1
    pr = r-1 if by_white else r+1
    if 0<=pr<8:
        for df in(-1,1):
            pf=f+df
            if 0<=pf<8 and b[pr*8+pf]==s*P: return True
    for dr,df in KNIGHT:
        rr,ff=r+dr,f+df
        if 0<=rr<8 and 0<=ff<8 and b[rr*8+ff]==s*N: return True
    for dr,df in KINGD:
        rr,ff=r+dr,f+df
        if 0<=rr<8 and 0<=ff<8 and b[rr*8+ff]==s*K: return True
    for dirs,types in ((ROOKD,(R,Q)),(BISHOPD,(B,Q))):
        for dr,df in dirs:
            rr,ff=r+dr,f+df
            while 0<=rr<8 and 0<=ff<8:
                v=b[rr*8+ff]
                if v:
                    if v*s>0 and abs(v) in types: return True
                    break
                rr+=dr; ff+=df
    return False

def pseudo(b,white):
    s=1 if white else -1; moves=[]
    for sq,v in enumerate(b):
        if v*s<=0: continue
        r,f=divmod(sq,8); t=abs(v)
        if t==P:
            d=1 if white else -1; home=1 if white else 6; last=7 if white else 0
            one=(r+d)*8+f
            if 0<=r+d<8 and b[one]==0:
                moves.append((sq,one,r+d==last))
                two=(r+2*d)*8+f
                if r==home and b[two]==0: moves.append((sq,two,False))
            for df in(-1,1):
                ff=f+df
                if 0<=ff<8 and 0<=r+d<8:
                    to=(r+d)*8+ff
                    if b[to]*s<0 and abs(b[to])!=K:
                        moves.append((sq,to,r+d==last))
        elif t in (N,K):
            for dr,df in (KNIGHT if t==N else KINGD):
                rr,ff=r+dr,f+df
                if 0<=rr<8 and 0<=ff<8:
                    to=rr*8+ff
                    if b[to]*s<=0 and abs(b[to])!=K: moves.append((sq,to,False))
        else:
            dirs = ROOKD if t==R else BISHOPD if t==B else ROOKD+BISHOPD
            for dr,df in dirs:
                rr,ff=r+dr,f+df
                while 0<=rr<8 and 0<=ff<8:
                    to=rr*8+ff
                    if b[to]==0: moves.append((sq,to,False))
                    else:
                        if b[to]*s<0 and abs(b[to])!=K: moves.append((sq,to,False))
                        break
                    rr+=dr; ff+=df
    return moves

def apply(b,m):
    fr,to,promo=m; v=b[fr]; b[fr]=0
    b[to]=(Q if v>0 else -Q) if promo else v
    return v

def legal(b,white):
    out=[]; s=1 if white else -1
    for m in pseudo(b,white):
        saved=b[m[1]]; v=apply(b,m)
        ksq=b.index(s*K)
        if not attacked(b,ksq,not white): out.append(m)
        b[m[0]]=v; b[m[1]]=saved
    return out

def features(b):
    feat=[0.0]*8
    for sq,v in enumerate(b):
        if not v: continue
        s=1 if v>0 else -1; t=abs(v); r=sq//8
        if t!=K: feat[t-1]+=s
        if t==P: feat[5]+=s*((r if v>0 else 7-r)/20.0)
        if sq in CENTER: feat[6]+=s
    feat[7]=(1.0 if attacked(b,b.index(-K),True) else 0.0) \
           -(1.0 if attacked(b,b.index(K),False) else 0.0)
    return feat

def material(b):
    return sum((VAL[abs(v)] if v>0 else -VAL[abs(v)]) for v in b if v)

def feat_after(b,m,base,white):
    fr,to,promo=m; v=b[fr]; cap=b[to]; s=1 if white else -1
    feat=base[:]
    if cap and abs(cap)!=K: feat[abs(cap)-1]+=s  # rival pierde pieza
    if promo:
        feat[P-1]-=s; feat[Q-1]+=s
    if abs(v)==P:
        old=(fr//8 if white else 7-fr//8)/20.0
        new=(to//8 if white else 7-to//8)/20.0
        feat[5]+=s*(new-old)
    if fr in CENTER: feat[6]-=s
    if to in CENTER: feat[6]+=s
    if cap and to in CENTER: feat[6]+=s  # la capturada ya no ocupa
    saved=cap; apply(b,m)
    opp_king=b.index(-s*K)
    feat[7]=s*(1.0 if attacked(b,opp_king,white) else 0.0)
    b[fr]=v; b[to]=saved
    return feat

def choose(b,white,moves,policy,rng,eps):
    kind=policy[0]
    if kind=='random': return rng.choice(moves)
    if kind=='const': return moves[0]
    if eps and rng.random()<eps: return rng.choice(moves)
    w=policy[1]; base=features(b); s=1 if white else -1
    best=None; best_sc=-1e18
    order=list(moves); rng.shuffle(order)
    for m in order:
        saved=b[m[1]]; v=apply(b,m)
        opp_moves=legal(b,not white)
        if not opp_moves:
            sc=1e9 if attacked(b,b.index(-s*K),white) else 0.0
            b[m[0]]=v; b[m[1]]=saved
            if sc>best_sc: best_sc,best=sc,m
            continue
        b[m[0]]=v; b[m[1]]=saved
        feat=feat_after(b,m,base,white)
        sc=s*sum(wi*fi for wi,fi in zip(w,feat))
        if sc>best_sc: best_sc,best=sc,m
    return best

def play(pw,pb,rng,eps_w=0.0,eps_b=0.0,record=False,opening=4,cap=80):
    global illegal
    b=start_board(); white=True; positions=[]; uci=[]
    for ply in range(cap):
        moves=legal(b,white)
        if not moves:
            s=1 if white else -1
            if attacked(b,b.index(s*K),not white):
                return (-1 if white else 1),'mate',positions,uci
            return 0,'ahogado',positions,uci
        nonking=[abs(v) for v in b if v and abs(v)!=K]
        if not nonking or (len(nonking)==1 and nonking[0] in (N,B)):
            return 0,'material_insuficiente',positions,uci
        if record and ply%2==0: positions.append(features(b))
        if ply<opening:
            m=rng.choice(moves)
        else:
            m=choose(b,white,moves,pw if white else pb,rng,
                     eps_w if white else eps_b)
        if m not in moves: illegal+=1
        uci.append(f"{'abcdefgh'[m[0]%8]}{m[0]//8+1}{'abcdefgh'[m[1]%8]}{m[1]//8+1}")
        apply(b,m); white=not white
    mat=material(b)
    return (1 if mat>=2 else -1 if mat<=-2 else 0),'tope_material',positions,uci

def learn(X,y,lam=10.0):
    """Ridge cerrado 8x8, solo stdlib (eliminacion gaussiana)."""
    A=[[sum(x[i]*x[j] for x in X)+(lam if i==j else 0.0)
        for j in range(8)] for i in range(8)]
    c=[sum(x[i]*yy for x,yy in zip(X,y)) for i in range(8)]
    M=[row+[c[i]] for i,row in enumerate(A)]
    for col in range(8):
        piv=max(range(col,8),key=lambda r:abs(M[r][col]))
        M[col],M[piv]=M[piv],M[col]
        for r in range(8):
            if r==col: continue
            f=M[r][col]/M[col][col]
            for k in range(col,9): M[r][k]-=f*M[col][k]
    return [M[i][8]/M[i][i] for i in range(8)]

def match(pa,pb,n=40,seed0=9000):
    """Puntuacion % de A, colores alternados, aperturas selladas."""
    score=0.0; detail={'gana':0,'tablas':0,'pierde':0,'mate':0}
    first_uci=None
    for i in range(n):
        rng=random.Random(seed0+i)
        a_white=(i%2==0)
        res,why,_,uci=play(pa if a_white else pb,
                           pb if a_white else pa,rng)
        if i==0: first_uci=uci
        if why=='mate': detail['mate']+=1
        a_res=res if a_white else -res
        score+=1.0 if a_res>0 else 0.5 if a_res==0 else 0.0
        detail['gana' if a_res>0 else 'tablas' if a_res==0 else 'pierde']+=1
    return 100.0*score/n,detail,first_uci

def main():
    quick="--quick" in sys.argv
    per_gen=30 if quick else 200
    sealed_n=20 if quick else 40
    t0=time.time()
    w=[0.0]*8; X=[]; y=[]; gens=[]
    for g in range(3):
        outcomes={'blancas':0,'tablas':0,'negras':0,'mate':0}
        plies=0
        for i in range(per_gen):
            rng=random.Random(1000+g*1000+i)
            res,why,pos,uci=play(('weights',w),('weights',w),rng,
                                 eps_w=0.15,eps_b=0.15,record=True)
            outcomes['blancas' if res>0 else 'tablas' if res==0 else 'negras']+=1
            if why=='mate': outcomes['mate']+=1
            plies+=len(uci)
            X.extend(pos); y.extend([float(res)]*len(pos))
        w=learn(X,y)
        gens.append({'gen':g,'pesos':[round(v,4) for v in w],
                     'resultados':outcomes,'plies_media':plies/per_gen,
                     'posiciones_acumuladas':len(X)})
        print('gen',g,gens[-1],flush=True)
    learner=('weights',w)
    perm=[w[4],w[3],w[2],w[1],w[0],w[5],w[6],w[7]]  # Q<->P, R<->N
    shuffled=('weights',perm)
    material_pol=('weights',[1,3,3,5,9,0,0,0])
    zero=('weights',[0.0]*8)
    sealed={}
    sealed['aprendiz_vs_aleatorio']=match(learner,('random',),n=sealed_n)
    sealed['aprendiz_vs_revuelto']=match(learner,shuffled,n=sealed_n)
    sealed['aprendiz_vs_base_material']=match(learner,material_pol,n=sealed_n)
    sealed['gen0_vs_aleatorio']=match(zero,('random',),n=sealed_n)
    sealed['constante_vs_aleatorio']=match(('const',),('random',),n=sealed_n)
    rep=match(learner,shuffled,n=sealed_n)
    determinism=(rep[0]==sealed['aprendiz_vs_revuelto'][0]
                 and rep[2]==sealed['aprendiz_vs_revuelto'][2])
    out={k:{'puntuacion_pct':v[0],'detalle':v[1]} for k,v in sealed.items()}
    gate={
      '1_vs_aleatorio>=70':out['aprendiz_vs_aleatorio']['puntuacion_pct']>=70,
      '2_vs_revuelto>=60':out['aprendiz_vs_revuelto']['puntuacion_pct']>=60,
      '3_mejora_gen0>=15':(out['aprendiz_vs_aleatorio']['puntuacion_pct']
                           -out['gen0_vs_aleatorio']['puntuacion_pct'])>=15,
      '4_legalidad_y_determinismo':illegal==0 and determinism,
    }
    verdict=('POSITIVO' if all(gate.values()) else
             'PARCIAL' if gate['1_vs_aleatorio>=70'] and gate['3_mejora_gen0>=15']
             else 'NEGATIVO')
    results={
      'veredicto':verdict,'puerta':gate,'generaciones':gens,
      'pesos_finales':[round(v,4) for v in w],
      'valores_pieza_aprendidos':dict(zip('PNBRQ',[round(v,4) for v in w[:5]])),
      'sellado':out,'bytes':16,
      'I':(out['aprendiz_vs_revuelto']['puntuacion_pct']-50)/16*1000,
      'ilegales':illegal,'determinismo':determinism,
      'ejemplo_partida_vs_base':sealed['aprendiz_vs_base_material'][2],
      'cpu_seconds':round(time.time()-t0,2)}
    print(json.dumps(results,indent=2,ensure_ascii=False))

if __name__=='__main__':
    main()
