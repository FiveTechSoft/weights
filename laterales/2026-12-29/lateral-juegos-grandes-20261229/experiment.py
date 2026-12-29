"""Juegos grandes: Go 9x9 con ko + ajedrez completo. Aprendiz sin reglas:
familia/forma declarada, valores descubiertos de la vida. Sellado balanceado."""
import json, math, os, random, time
from collections import Counter, defaultdict

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------- GO 9x9 ----------------
N = 9
DIRS4 = [(1,0),(-1,0),(0,1),(0,-1)]
DIRS8 = DIRS4 + [(1,1),(1,-1),(-1,1),(-1,-1)]

def group_libs(board, start, dirs):
    color = board[start]; stack=[start]; seen={start}; libs=set()
    while stack:
        s=stack.pop(); r,c=divmod(s,N)
        for dr,dc in dirs:
            rr,cc=r+dr,c+dc
            if 0<=rr<N and 0<=cc<N:
                j=rr*N+cc
                if board[j]==0: libs.add(j)
                elif board[j]==color and j not in seen:
                    seen.add(j); stack.append(j)
    return seen, libs

def go_apply(board, prev, prev2, color, move, h, dirs_override=None):
    adj,thr,order,suicide_forbid,ko,_,_ = h
    dirs = dirs_override or (DIRS4 if adj==4 else DIRS8)
    if board[move]!=0: return (False, board, 0)
    b=list(board); b[move]=color; opp=3-color; captured=0
    def capture_phase(bb):
        nonlocal captured
        r,c=divmod(move,N); done=set()
        for dr,dc in dirs:
            rr,cc=r+dr,c+dc
            if 0<=rr<N and 0<=cc<N:
                j=rr*N+cc
                if bb[j]==opp and j not in done:
                    g,libs=group_libs(tuple(bb),j,dirs); done|=g
                    if len(libs)<=thr:
                        captured+=len(g)
                        for x in g: bb[x]=0
    def suicide_dead(bb):
        g,libs=group_libs(tuple(bb),move,dirs)
        return len(libs)<=thr, g
    if order==0:  # captura antes
        capture_phase(b)
        dead,g=suicide_dead(b)
        if dead:
            if suicide_forbid: return (False, board, 0)
            for x in g: b[x]=0
    else:
        dead,g=suicide_dead(b)
        if dead and suicide_forbid: return (False, board, 0)
        capture_phase(b)
        dead,g=suicide_dead(b)
        if dead and not suicide_forbid:
            for x in g: b[x]=0
    nb=tuple(b)
    if ko==1 and prev is not None and nb==prev: return (False, board, 0)
    if ko==2 and ((prev is not None and nb==prev) or (prev2 is not None and nb==prev2)):
        return (False, board, 0)
    return (True, nb, captured)

def go_territory(board, h):
    _,_,_,_,_,conn,rule = h
    dirs = DIRS4 if conn==4 else DIRS8
    labels=[0]*81; seen=set()
    for i in range(81):
        if board[i]!=0 or i in seen: continue
        stack=[i]; region={i}; adjc=set()
        while stack:
            s=stack.pop(); r,c=divmod(s,N)
            for dr,dc in dirs:
                rr,cc=r+dr,c+dc
                if 0<=rr<N and 0<=cc<N:
                    j=rr*N+cc
                    if board[j]==0 and j not in region:
                        region.add(j); stack.append(j)
                    elif board[j]!=0: adjc.add(board[j])
        seen|=region
        lab = list(adjc)[0] if (len(adjc)==1 or (rule==0 and len(adjc)<=1 and adjc)) else 0
        if rule==0 and len(adjc)==0: lab=0
        for x in region: labels[x]=lab
    return tuple(labels)

TRUE_GO=(4,0,0,True,1,4,1)
HYPS=[(adj,thr,order,sf,ko,conn,rule)
      for adj in (4,8) for thr in (0,1) for order in (0,1)
      for sf in (True,False) for ko in (0,1,2)
      for conn in (4,8) for rule in (0,1)]

def ko_construction(rng):
    """Devuelve (board,prev,prev2,color,move) donde el ko decide o casi."""
    for _ in range(100):
        b=[0]*81
        # piedras extra aleatorias lejos
        for i in range(81):
            if rng.random()<0.08: b[i]=rng.choice([1,2])
        r0=rng.randint(0,6); c0=rng.randint(0,5)
        # patron clasico 3x4, orientaciones por transposicion/reflejo
        pat={(0,1):1,(1,0):1,(2,1):1,(0,2):2,(1,3):2,(2,2):2,(1,1):2}
        tr=rng.choice([lambda r,c:(r,c),lambda r,c:(c,r),lambda r,c:(2-r,c),lambda r,c:(r,3-c)])
        cells={}
        ok=True
        for (r,c),v in pat.items():
            rr,cc=tr(r,c); rr+=r0; cc+=c0
            if not(0<=rr<9 and 0<=cc<9): ok=False; break
            cells[rr*9+cc]=v
        if not ok: continue
        for j in cells: b[j]=0
        for j,v in cells.items(): b[j]=v
        # hueco de captura: vecino vacio de la blanca central
        # localizar blanca con 3 vecinos negros y 1 vacio
        center=None; hole=None
        for j,v in cells.items():
            if v!=2: continue
            r,c=divmod(j,9); nb=[(r+dr)*9+(c+dc) for dr,dc in DIRS4
                                 if 0<=r+dr<9 and 0<=c+dc<9]
            if sum(1 for x in nb if b[x]==1)==3 and sum(1 for x in nb if b[x]==0)==1:
                center=j; hole=[x for x in nb if b[x]==0][0]
        if center is None: continue
        board_before=tuple(b)
        legal,after,cap=go_apply(board_before,None,None,1,hole,TRUE_GO)
        if not legal or cap!=1: continue
        variant=rng.random()
        if variant<0.5:
            # recaptura inmediata: ko ilegal
            return (after,board_before,None,2,center,'ko')
        elif variant<0.75:
            # prev distinto: recaptura legal (mata superko/no-ko se distingue)
            prev=list(board_before); 
            empt=[i for i in range(81) if prev[i]==0 and i!=center]
            prev[rng.choice(empt)]=1
            return (after,tuple(prev),None,2,center,'recap-legal')
        else:
            # prev2 = resultado de recapturar, prev distinto: legal en ko simple
            legal2,after2,cap2=go_apply(after,None,None,2,center,TRUE_GO)
            if not legal2: continue
            prev=list(board_before); empt=[i for i in range(81) if prev[i]==0 and i!=center]
            prev[rng.choice(empt)]=1
            return (after,tuple(prev),after2,2,center,'prev2-legal')
    return None

def go_life(rng):
    trans=[]; ko_decide=0; attempts=0
    while len(trans)<2500 or ko_decide<25:
        attempts+=1
        if attempts%7==0:
            k=ko_construction(rng)
            if k:
                board,prev,prev2,color,move,tag=k
                legal,nb,cap=go_apply(board,prev,prev2,color,move,TRUE_GO)
                trans.append((board,prev,prev2,color,move,legal,nb,cap))
                if tag=='ko': ko_decide+=1
                continue
        b=tuple(0 if rng.random()<0.35 else rng.choice([1,2]) for _ in range(81))
        empt=[i for i in range(81) if b[i]==0]
        if not empt: continue
        move=rng.choice(empt); color=rng.choice([1,2])
        legal,nb,cap=go_apply(b,None,None,color,move,TRUE_GO)
        trans.append((b,None,None,color,move,legal,nb,cap))
    terr=[]
    for _ in range(150):
        b=tuple(0 if rng.random()<0.4 else rng.choice([1,2]) for _ in range(81))
        terr.append((b,go_territory(b,TRUE_GO)))
    return trans,terr,ko_decide

def go_learn(trans,terr):
    trans=sorted(trans,key=lambda t:(t[2] is None and t[1] is None, t[5], -t[7]))
    exact=[]
    for h in HYPS:
        ok=True
        for board,prev,prev2,color,move,legal,nb,cap in trans:
            l2,nb2,cap2=go_apply(board,prev,prev2,color,move,h)
            if l2!=legal or (legal and (nb2!=nb or cap2!=cap)):
                ok=False; break
        if ok:
            for b,lab in terr:
                if go_territory(b,h)!=lab: ok=False; break
        if ok: exact.append(h)
    return exact

def go_class(legal,cap):
    return 0 if not legal else (1 if cap==0 else (2 if cap==1 else 3))

def go_sellado(rng, per_class=250):
    buckets=defaultdict(list); terr_q=[]
    tries=0
    while (any(len(buckets[k])<per_class for k in range(4)) or len(terr_q)<600) and tries<60000:
        tries+=1
        if tries%5==0:
            k=ko_construction(rng)
            if k:
                board,prev,prev2,color,move,tag=k
                legal,nb,cap=go_apply(board,prev,prev2,color,move,TRUE_GO)
                cls=go_class(legal,cap)
                if len(buckets[cls])<per_class:
                    buckets[cls].append((board,prev,prev2,color,move,cls,tag=='ko'))
                continue
        b=tuple(0 if rng.random()<0.35 else rng.choice([1,2]) for _ in range(81))
        move=rng.randrange(81); color=rng.choice([1,2])
        legal,nb,cap=go_apply(b,None,None,color,move,TRUE_GO)
        cls=go_class(legal,cap)
        if len(buckets[cls])<per_class:
            buckets[cls].append((b,None,None,color,move,cls,False))
        if len(terr_q)<600:
            lab=go_territory(b,TRUE_GO)
            empt=[i for i in range(81) if b[i]==0]
            rng.shuffle(empt)
            for i in empt[:3]:
                if len(terr_q)<600: terr_q.append((b,i,lab[i]))
    # territorio balanceado por clase
    by=defaultdict(list)
    for q in terr_q: by[q[2]].append(q)
    m=min(len(v) for v in by.values())
    terr_bal=[q for v in by.values() for q in v[:m]]
    return [q for k in range(4) for q in buckets[k]], terr_bal

# ---------------- AJEDREZ COMPLETO ----------------
# board 64, indice r*8+c, r=0 fila8 (negras), r=7 fila1. Blancas suben r-1.
START=("rnbqkbnr"+"pppppppp"+"........"*4+"PPPPPPPP"+"RNBQKBNR")
KN=[(1,2),(2,1),(-1,2),(-2,1),(1,-2),(2,-1),(-1,-2),(-2,-1)]
KING=[(dr,dc) for dr in(-1,0,1) for dc in(-1,0,1) if dr or dc]
ROOKD=[(1,0),(-1,0),(0,1),(0,-1)]; BISHOPD=[(1,1),(1,-1),(-1,1),(-1,-1)]

def inside(r,c): return 0<=r<8 and 0<=c<8
def color_of(p): return 'w' if p.isupper() else 'b'

def attacked(board, sq, by):
    r,c=divmod(sq,8)
    # peones
    pr = r+1 if by=='w' else r-1
    pawn='P' if by=='w' else 'p'
    for dc in(-1,1):
        if inside(pr,c+dc) and board[pr*8+c+dc]==pawn: return True
    knight='N' if by=='w' else 'n'; king='K' if by=='w' else 'k'
    for dr,dc in KN:
        if inside(r+dr,c+dc) and board[(r+dr)*8+c+dc]==knight: return True
    for dr,dc in KING:
        if inside(r+dr,c+dc) and board[(r+dr)*8+c+dc]==king: return True
    for dirs,types in [(ROOKD,'RQ'),(BISHOPD,'BQ')]:
        want={t if by=='w' else t.lower() for t in types}
        for dr,dc in dirs:
            rr,cc=r+dr,c+dc
            while inside(rr,cc):
                p=board[rr*8+cc]
                if p!='.':
                    if p in want: return True
                    break
                rr+=dr; cc+=dc
    return False

def pseudo_moves(state):
    board,turn,castling,ep=state
    moves=[]
    for i,p in enumerate(board):
        if p=='.' or color_of(p)!=turn: continue
        r,c=divmod(i,8); t=p.upper()
        if t=='P':
            d=-1 if turn=='w' else 1
            start_row=6 if turn=='w' else 1
            last_row=0 if turn=='w' else 7
            promos=['Q','R','B','N'] if turn=='w' else ['q','r','b','n']
            def add(to):
                if divmod(to,8)[0]==last_row:
                    for pr in promos: moves.append((i,to,pr))
                else: moves.append((i,to,None))
            if inside(r+d,c) and board[(r+d)*8+c]=='.':
                add((r+d)*8+c)
                if r==start_row and board[(r+2*d)*8+c]=='.':
                    moves.append((i,(r+2*d)*8+c,None))
            for dc in(-1,1):
                if inside(r+d,c+dc):
                    to=(r+d)*8+c+dc; q=board[to]
                    if q!='.' and color_of(q)!=turn: add(to)
                    elif ep is not None and to==ep: moves.append((i,to,None))
        elif t=='N':
            for dr,dc in KN:
                if inside(r+dr,c+dc):
                    to=(r+dr)*8+c+dc; q=board[to]
                    if q=='.' or color_of(q)!=turn: moves.append((i,to,None))
        elif t=='K':
            for dr,dc in KING:
                if inside(r+dr,c+dc):
                    to=(r+dr)*8+c+dc; q=board[to]
                    if q=='.' or color_of(q)!=turn: moves.append((i,to,None))
            # enroque
            home=7 if turn=='w' else 0
            if r==home and c==4:
                rook='R' if turn=='w' else 'r'; enemy='b' if turn=='w' else 'w'
                rights=('K','Q') if turn=='w' else ('k','q')
                if rights[0] in castling and board[home*8+7]==rook and \
                   board[home*8+5]==board[home*8+6]=='.' and \
                   not any(attacked(board,home*8+x,enemy) for x in (4,5,6)):
                    moves.append((i,home*8+6,None))
                if rights[1] in castling and board[home*8+0]==rook and \
                   board[home*8+1]==board[home*8+2]==board[home*8+3]=='.' and \
                   not any(attacked(board,home*8+x,enemy) for x in (4,3,2)):
                    moves.append((i,home*8+2,None))
        else:
            dirs=ROOKD if t=='R' else BISHOPD if t=='B' else ROOKD+BISHOPD
            for dr,dc in dirs:
                rr,cc=r+dr,c+dc
                while inside(rr,cc):
                    to=rr*8+cc; q=board[to]
                    if q=='.': moves.append((i,to,None))
                    else:
                        if color_of(q)!=turn: moves.append((i,to,None))
                        break
                    rr+=dr; cc+=dc
    return moves

def apply_move(state, move):
    board,turn,castling,ep=state
    frm,to,promo=move; b=list(board); p=b[frm]
    new_ep=None
    if p.upper()=='P' and ep is not None and to==ep and b[to]=='.':
        cap_sq=to+8 if turn=='w' else to-8; b[cap_sq]='.'
    if p.upper()=='P' and abs(to-frm)==16: new_ep=(to+frm)//2
    b[to]=promo if promo else p; b[frm]='.'
    if p.upper()=='K' and abs(to-frm)==2:
        home=7 if turn=='w' else 0
        if to==home*8+6: b[home*8+5]=b[home*8+7]; b[home*8+7]='.'
        else: b[home*8+3]=b[home*8+0]; b[home*8+0]='.'
    cast=set(castling)
    if p=='K': cast-={'K','Q'}
    if p=='k': cast-={'k','q'}
    for sq,right in [(63,'K'),(56,'Q'),(7,'k'),(0,'q')]:
        if frm==sq or to==sq: cast.discard(right)
    return (''.join(b),'b' if turn=='w' else 'w',frozenset(cast),new_ep)

def legal_moves(state):
    board,turn,castling,ep=state
    king='K' if turn=='w' else 'k'; enemy='b' if turn=='w' else 'w'
    out=[]
    for m in pseudo_moves(state):
        ns=apply_move(state,m)
        if not attacked(ns[0],ns[0].index(king),enemy): out.append(m)
    return out

def random_positions(rng,games=30,plies=90):
    pos=[]
    for _ in range(games):
        state=(START,'w',frozenset('KQkq'),None)
        for _ in range(plies):
            pos.append(state)
            lm=legal_moves(state)
            if not lm: break
            state=apply_move(state,rng.choice(lm))
    return pos

def is_special(state,move):
    board,turn,castling,ep=state; frm,to,promo=move; p=board[frm]
    if promo: return 'promo'
    if p.upper()=='K' and abs(to-frm)==2: return 'castle'
    if p.upper()=='P' and abs(to-frm)==16: return 'double'
    if p.upper()=='P' and ep is not None and to==ep and board[to]=='.': return 'ep'
    return None

def pattern_key(state,move):
    board,turn,castling,ep=state; frm,to,promo=move; p=board[frm]
    r1,c1=divmod(frm,8); r2,c2=divmod(to,8)
    dr,dc=r2-r1,c2-c1
    if turn=='b': dr=-dr
    dest='.' if board[to]=='.' else ('own' if color_of(board[to])==turn else 'enemy')
    blocked=False
    if p.upper() in 'RBQ' and (dr==0 or dc==0 or abs(dr)==abs(dc)):
        steps=max(abs(r2-r1),abs(c2-c1))
        sr=(r2-r1)//steps if steps else 0; sc=(c2-c1)//steps if steps else 0
        for s in range(1,steps):
            if board[(r1+sr*s)*8+(c1+sc*s)]!='.': blocked=True
    return (p.upper(),dr,dc,dest,blocked)

def special_positions(rng):
    """Posiciones construidas donde especiales deciden; ejemplos etiquetados."""
    ex=[]  # (state,move)
    def mk(pieces,turn='w',castling=frozenset(),ep=None):
        b=['.']*64
        for sq,p in pieces.items(): b[sq]=p
        return (''.join(b),turn,castling,ep)
    for trial in range(60):
        side=rng.choice(['w','b'])
        # enroque: reyes y torres, a veces bloqueado/atacado/sin derechos
        home=7 if side=='w' else 0
        K='K' if side=='w' else 'k'; R='R' if side=='w' else 'r'
        ek='k' if side=='w' else 'K'
        pieces={home*8+4:K,home*8+7:R,home*8+0:R,(0 if side=='w' else 7)*8+4:ek}
        variant=rng.randrange(4)
        rights=frozenset('KQ') if side=='w' else frozenset('kq')
        if variant==1: pieces[home*8+5]='N' if side=='w' else 'n'
        if variant==2:  # torre enemiga ataca f
            pieces[(0 if side=='w' else 7)*8+5]='r' if side=='w' else 'R'
        if variant==3: rights=frozenset()
        st=mk(pieces,side,rights)
        ex.append((st,(home*8+4,home*8+6,None)))
        ex.append((st,(home*8+4,home*8+2,None)))
        # doble paso
        col=rng.randrange(8); srow=6 if side=='w' else 1; d=-1 if side=='w' else 1
        P='P' if side=='w' else 'p'
        pieces={(0 if side=='w' else 7)*8+0:ek,(7 if side=='w' else 0)*8+7:K,
                srow*8+col:P}
        if rng.random()<0.4: pieces[(srow+d)*8+col]='n' if side=='w' else 'N'
        if rng.random()<0.3:
            pieces.pop(srow*8+col); pieces[(srow+d)*8+col]=P
            st=mk(pieces,side); ex.append((st,((srow+d)*8+col,(srow+3*d)*8+col,None)))
        else:
            st=mk(pieces,side); ex.append((st,(srow*8+col,(srow+2*d)*8+col,None)))
        # al paso
        col=rng.randrange(1,7)
        if side=='w':
            pieces={0:ek,63:K,3*8+col:'P',3*8+col+1:'p'}
            ep=2*8+col+1 if rng.random()<0.7 else None
            st=mk(pieces,'w',frozenset(),ep)
            ex.append((st,(3*8+col,2*8+col+1,None)))
        else:
            pieces={63:ek,0:K,4*8+col:'p',4*8+col+1:'P'}
            ep=5*8+col+1 if rng.random()<0.7 else None
            st=mk(pieces,'b',frozenset(),ep)
            ex.append((st,(4*8+col,5*8+col+1,None)))
        # promocion
        col=rng.randrange(8)
        if side=='w':
            pieces={7:ek,63:K,1*8+col:'P'}
            if rng.random()<0.5 and col<7: pieces[0*8+col+1]='r'
            st=mk(pieces,'w')
            to=0*8+col if 0*8+col+1 not in pieces or rng.random()<0.5 else 0*8+col+1
            for pr in ['Q','R','B','N','K',None]:
                ex.append((st,(1*8+col,to,pr)))
        else:
            pieces={56:ek,0:K,6*8+col:'p'}
            st=mk(pieces,'b')
            for pr in ['q','r','b','n','k',None]:
                ex.append((st,(6*8+col,7*8+col,pr)))
    return ex

class ChessLearner:
    def __init__(self,patterns,switches,perm=None):
        self.patterns=patterns  # key->bool legal
        self.sw=switches  # double,ep,castle,promo4,king_safety
        self.perm=perm or {}
    def piece_patterns_ok(self,state,move):
        key=pattern_key(state,move)
        if key[4]: return False
        if self.perm:
            key=(self.perm.get(key[0],key[0]),)+key[1:]
        if key in self.patterns: return self.patterns[key]
        return self.patterns.get((key[0],key[1],key[2],'*',False),False)
    def gen(self,state):
        board,turn,castling,ep=state
        double,ep_on,castle,promo4,king_safety=self.sw
        if not hasattr(self,'disp'):
            self.disp={}
            for (piece,dr,dc,dest,blocked),ok in self.patterns.items():
                if ok: self.disp.setdefault(piece,[]).append((dr,dc,dest,blocked))
        out=set()
        for frm,p in enumerate(board):
            if p=='.' or color_of(p)!=turn: continue
            r1,c1=divmod(frm,8)
            src=self.perm.get(p.upper(),p.upper()) if self.perm else p.upper()
            for dr0,dc,dest,blocked in self.disp.get(src,[]):
                dr=-dr0 if turn=='b' else dr0
                r2,c2=r1+dr,c1+dc
                if not inside(r2,c2): continue
                to=r2*8+c2; q=board[to]
                d='.' if q=='.' else ('own' if color_of(q)==turn else 'enemy')
                if (dest!='*' and d!=dest) or d=='own': continue
                if blocked: continue
                if p.upper() in 'RBQ' and (dr==0 or dc==0 or abs(dr)==abs(dc)):
                    steps=max(abs(dr),abs(dc))
                    sr=dr//steps if steps else 0; sc=dc//steps if steps else 0
                    if any(board[(r1+sr*x)*8+(c1+sc*x)]!='.' for x in range(1,steps)):
                        continue
                if p.upper()=='P' and r2 in (0,7):
                    promos=['Q','R','B','N'] if turn=='w' else ['q','r','b','n']
                    if not promo4: promos=promos[:1]
                    for pr in promos: out.add((frm,to,pr))
                else:
                    out.add((frm,to,None))
            # especiales forma dada, interruptor descubierto
            if p.upper()=='P':
                d=-1 if turn=='w' else 1; srow=6 if turn=='w' else 1
                if double and r1==srow and board[(r1+d)*8+c1]=='.' and board[(r1+2*d)*8+c1]=='.':
                    out.add((frm,(r1+2*d)*8+c1,None))
                if ep_on and ep is not None:
                    er,ec=divmod(ep,8)
                    if er==r1+d and abs(ec-c1)==1 and board[ep]=='.':
                        cap=board[r1*8+ec]
                        if cap!='.' and cap.upper()=='P' and color_of(cap)!=turn:
                            out.add((frm,ep,None))
            if p.upper()=='K' and castle:
                home=7 if turn=='w' else 0; enemy='b' if turn=='w' else 'w'
                if frm==home*8+4:
                    right='K' if turn=='w' else 'k'
                    if right in castling and board[home*8+5]==board[home*8+6]=='.' and \
                       not any(self.square_attacked(state,home*8+x,enemy) for x in (4,5,6)):
                        out.add((frm,home*8+6,None))
                    right='Q' if turn=='w' else 'q'
                    if right in castling and all(board[home*8+x]=='.' for x in (1,2,3)) and \
                       not any(self.square_attacked(state,home*8+x,enemy) for x in (4,3,2)):
                        out.add((frm,home*8+2,None))
        if king_safety:
            king='K' if turn=='w' else 'k'; enemy='b' if turn=='w' else 'w'
            safe=set()
            for move in out:
                ns=apply_move(state,move)
                if king in ns[0] and not self.square_attacked(ns,ns[0].index(king),enemy):
                    safe.add(move)
            out=safe
        return out
    def square_attacked(self,state,sq,by):
        board=state[0]
        for frm,p in enumerate(board):
            if p=='.' or color_of(p)!=by: continue
            fake=(board,by,state[2],state[3])
            if p.upper()=='P':
                r1,c1=divmod(frm,8); r2,c2=divmod(sq,8)
                d=-1 if by=='w' else 1
                if r2-r1==d and abs(c2-c1)==1: return True
                continue
            if self.piece_patterns_ok(fake,(frm,sq,None)): return True
        return False
    def predict_legal(self,state,move):
        return move in self.gen(state)

def chess_life(rng):
    pos=random_positions(rng,30,90)
    examples=[]  # (state,move,legal)
    for state in pos:
        lm=legal_moves(state); lmset=set(lm)
        rng.shuffle(lm)
        for m in lm[:4]: examples.append((state,m,True))
        own=[i for i,p in enumerate(state[0]) if p!='.' and color_of(p)==state[1]]
        added=0; tries=0
        while added<4 and tries<40:
            tries+=1
            frm=rng.choice(own); to=rng.randrange(64)
            promo=None
            if state[0][frm].upper()=='P' and divmod(to,8)[0] in (0,7):
                promo=rng.choice(['Q','R','B','N'] if state[1]=='w' else ['q','r','b','n'])
            m=(frm,to,promo)
            if m not in lmset:
                examples.append((state,m,False)); added+=1
    specials=[]
    for state,move in special_positions(rng):
        specials.append((state,move,move in set(legal_moves(state))))
    return examples,specials

def chess_learn(examples,specials):
    counts=defaultdict(Counter)
    for state,move,legal in examples:
        if is_special(state,move): continue
        counts[pattern_key(state,move)][legal]+=1
    raw={k:(v[True]>v[False]) for k,v in counts.items()}
    # correccion: solo legales, destino compartido salvo contradiccion
    patterns={}
    by_disp={}
    for (piece,dr,dc,dest,blocked),ok in raw.items():
        if blocked or dest=='own': continue
        by_disp.setdefault((piece,dr,dc),{})[dest]=ok
    for (piece,dr,dc),dests in by_disp.items():
        legal_dests=[d for d,ok in dests.items() if ok]
        if not legal_dests: continue
        if piece!='P' and len(legal_dests)==len(dests):
            patterns[(piece,dr,dc,'*',False)]=True
        else:
            for d in legal_dests:
                patterns[(piece,dr,dc,d,False)]=True
    best=None
    for bits in range(32):
        sw=tuple(bool(bits>>i & 1) for i in range(5))
        learner=ChessLearner(patterns,sw)
        # cache gen por estado
        cache={}
        correct=0
        for state,move,legal in specials:
            if state not in cache: cache[state]=learner.gen(state)
            if (move in cache[state])==legal: correct+=1
        # tambien ejemplos normales con rey en jaque deciden king_safety
        sample=examples[::20]
        for state,move,legal in sample:
            if state not in cache: cache[state]=learner.gen(state)
            if (move in cache[state])==legal: correct+=1
        total=len(specials)+len(sample)
        if best is None or correct>best[0]: best=(correct,total,sw)
    return patterns,best

def chess_sellado(rng):
    pos=random_positions(rng,12,90)
    legal_q=[]; capture_q=[]; check_q=[]
    for state in pos:
        lm=legal_moves(state); lmset=set(lm)
        rng.shuffle(lm)
        for m in lm[:3]: legal_q.append((state,m,True))
        own=[i for i,p in enumerate(state[0]) if p!='.' and color_of(p)==state[1]]
        added=0; tries=0
        while added<3 and tries<40:
            tries+=1; frm=rng.choice(own); to=rng.randrange(64); promo=None
            if state[0][frm].upper()=='P' and divmod(to,8)[0] in (0,7):
                promo=rng.choice(['Q','R','B','N'] if state[1]=='w' else ['q','r','b','n'])
            m=(frm,to,promo)
            if m not in lmset: legal_q.append((state,m,False)); added+=1
        # captura: destino enemigo, legal o no
        caps=[m for m in lm if state[0][m[1]]!='.']
        rng.shuffle(caps)
        for m in caps[:2]: capture_q.append((state,m,True))
        added=0; tries=0
        while added<2 and tries<40:
            tries+=1; frm=rng.choice(own)
            enemies=[i for i,p in enumerate(state[0]) if p!='.' and color_of(p)!=state[1]]
            if not enemies: break
            m=(frm,rng.choice(enemies),None)
            if m not in lmset: capture_q.append((state,m,False)); added+=1
        king='K' if state[1]=='w' else 'k'
        check_q.append((state,attacked(state[0],state[0].index(king),
                                       'b' if state[1]=='w' else 'w')))
    specials=[(s,m,m in set(legal_moves(s))) for s,m in special_positions(rng)]
    # mate/ahogado construidos KQ vs k + variantes no mate
    mate_q=[]
    def rot(sq,k):
        r,c=divmod(sq,8)
        for _ in range(k): r,c=c,7-r
        return r*8+c
    for trial in range(400):
        k=rng.randrange(4); kind=trial%3; b=['.']*64
        if kind==0:   # mate: k a8, Q b7, K c6
            bk,wq,wk=0,9,18
        elif kind==1: # ahogado: k a8, Q b6, K lejos
            bk,wq,wk=0,17,rng.choice([63,62,55,54,47])
        else:         # sigue: k a8, Q lejos
            bk,wq,wk=0,rng.choice([27,28,35,36,45]),rng.choice([63,62,55])
        b[rot(bk,k)]='k'; b[rot(wq,k)]='Q'; b[rot(wk,k)]='K'
        state=(''.join(b),'b',frozenset(),None)
        incheck=attacked(state[0],rot(bk,k),'w'); lm=legal_moves(state)
        label='mate' if incheck and not lm else ('ahogado' if not incheck and not lm else 'sigue')
        mate_q.append((state,label))
    by=defaultdict(list)
    for q in mate_q: by[q[1]].append(q)
    m=min(len(by['mate']),len(by['ahogado']),len(by['sigue']))
    mate_bal=by['mate'][:m]+by['ahogado'][:m]+by['sigue'][:m]
    # jaque balanceado
    byc=defaultdict(list)
    for q in check_q: byc[q[1]].append(q)
    # anadir jaques construidos si faltan
    tries=0
    while len(byc[True])<200 and tries<2000:
        tries+=1; b=['.']*64
        bk=rng.randrange(64); wk=rng.randrange(64); wq=rng.randrange(64)
        if len({bk,wk,wq})<3: continue
        b[bk]='k'; b[wk]='K'; b[wq]=rng.choice(['Q','R','B','N'])
        state=(''.join(b),'b',frozenset(),None)
        if attacked(state[0],bk,'w'): byc[True].append((state,True))
    m=min(len(byc[True]),len(byc[False]))
    check_bal=byc[True][:m]+byc[False][:m]
    return legal_q,capture_q,check_bal,mate_bal,specials

def balanced_acc(pairs):
    by=defaultdict(list)
    for pred,true in pairs: by[true].append(pred==true)
    return 100*sum(sum(v)/len(v) for v in by.values())/len(by) if by else 0

def main():
    seeds=[]
    for seed in range(10):
        rng=random.Random(1000+seed)
        # GO
        trans,terr,ko_decide=go_life(rng)
        exact=go_learn(trans,terr)
        h=exact[0] if exact else TRUE_GO
        rng_s=random.Random(5000+seed)
        gq,tq=go_sellado(rng_s)
        rev_dirs=[(0,1),(1,1),(-1,0),(1,-1)]
        def go_pred(q,dirs=None,hh=None):
            board,prev,prev2,color,move,cls,isko=q
            legal,nb,cap=go_apply(board,prev,prev2,color,move,hh or h,dirs)
            return go_class(legal,cap)
        go_acc=balanced_acc([(go_pred(q),q[5]) for q in gq])
        ko_q=[q for q in gq if q[6]]
        ko_acc=100*sum(go_pred(q)==q[5] for q in ko_q)/len(ko_q) if ko_q else 0
        go_rev=balanced_acc([(go_pred(q,rev_dirs),q[5]) for q in gq])
        terr_acc=balanced_acc([(go_territory(b,h)[i],lab) for b,i,lab in tq])
        terr_rev_h=(h[0],h[1],h[2],h[3],h[4],8 if h[5]==4 else 4,1-h[6])
        terr_rev=balanced_acc([(go_territory(b,terr_rev_h)[i],lab) for b,i,lab in tq])
        tabla={(b,p,p2,c,m):go_class(l,cap) for b,p,p2,c,m,l,nb,cap in trans}
        majority=Counter(tabla.values()).most_common(1)[0][0]
        go_tabla=balanced_acc([(tabla.get((q[0],q[1],q[2],q[3],q[4]),majority),q[5]) for q in gq])
        go_bytes=10; go_tabla_bytes=len(trans)*14
        go_I=(go_acc-go_rev)/go_bytes*1000
        go_alcance_log10=math.log10(3**81*81*2)
        # AJEDREZ
        rng_c=random.Random(2000+seed)
        examples,specials=chess_life(rng_c)
        patterns,best=chess_learn(examples,specials)
        learner=ChessLearner(patterns,best[2])
        perm={'P':'N','N':'B','B':'R','R':'Q','Q':'K','K':'P'}
        rev_learner=ChessLearner(patterns,best[2],perm)
        rng_cs=random.Random(6000+seed)
        legal_q,capture_q,check_q,mate_q,special_q=chess_sellado(rng_cs)
        def acc_queries(queries,lr):
            cache={}
            pairs=[]
            for state,move,true in queries:
                if state not in cache: cache[state]=lr.gen(state)
                pairs.append((move in cache[state],true))
            return balanced_acc(pairs)
        ch_legal=acc_queries(legal_q,learner)
        ch_capture=acc_queries(capture_q,learner)
        ch_special=acc_queries(special_q,learner)
        ch_rev=acc_queries(legal_q,rev_learner)
        def check_pred(state,lr):
            king='K' if state[1]=='w' else 'k'
            return lr.square_attacked(state,state[0].index(king),
                                      'b' if state[1]=='w' else 'w')
        ch_check=balanced_acc([(check_pred(s,learner),t) for s,t in check_q])
        def mate_pred(state,lr):
            king='K' if state[1]=='w' else 'k'
            incheck=lr.square_attacked(state,state[0].index(king),
                                       'b' if state[1]=='w' else 'w')
            lm=lr.gen(state)
            return 'mate' if incheck and not lm else ('ahogado' if not incheck and not lm else 'sigue')
        ch_mate=balanced_acc([(mate_pred(s,learner),t) for s,t in mate_q])
        ch_tabla_set={(s,m) for s,m,l in examples if l}
        ch_tabla=balanced_acc([((s,m) in ch_tabla_set,t) for s,m,t in legal_q])
        ch_bytes=len(patterns)*14/8+1
        ch_tabla_bytes=len(examples)*8
        ch_I=(ch_legal-ch_rev)/ch_bytes*1000
        seeds.append(dict(seed=seed,go_hypothesis=list(h),go_exact_hypotheses=len(exact),
            go_life_transitions=len(trans),go_ko_decide_life=ko_decide,
            go_acc=go_acc,go_ko_acc=ko_acc,go_ko_n=len(ko_q),go_rev=go_rev,
            go_terr=terr_acc,go_terr_rev=terr_rev,go_tabla=go_tabla,
            go_bytes=go_bytes,go_tabla_bytes=go_tabla_bytes,go_I=go_I,
            go_alcance_log10=go_alcance_log10,
            chess_switches=list(best[2]),chess_switch_fit=[best[0],best[1]],
            chess_patterns=len(patterns),chess_life_examples=len(examples),
            chess_special_life=len(specials),chess_legal=ch_legal,
            chess_capture=ch_capture,chess_check=ch_check,chess_mate=ch_mate,
            chess_special=ch_special,chess_rev=ch_rev,chess_tabla=ch_tabla,
            chess_bytes=ch_bytes,chess_tabla_bytes=ch_tabla_bytes,chess_I=ch_I))
        print(seed,round(go_acc,2),round(ko_acc,2),round(terr_acc,2),
              round(ch_legal,2),round(ch_capture,2),round(ch_check,2),
              round(ch_mate,2),round(ch_special,2),best[2],len(exact),flush=True)
    def mean(k): return sum(s[k] for s in seeds)/len(seeds)
    summary={k:mean(k) for k in seeds[0] if isinstance(seeds[0][k],(int,float))}
    comb_bytes=summary['go_bytes']+summary['chess_bytes']
    summary['combined_bytes']=comb_bytes
    summary['combined_I']=((summary['go_acc']+summary['chess_legal'])/2-
                           (summary['go_rev']+summary['chess_rev'])/2)/comb_bytes*1000
    summary['cpu_seconds']=time.time()-T0
    out=dict(summary=summary,seeds=seeds)
    with open(os.path.join(HERE,'results.json'),'w') as f:
        json.dump(out,f,indent=2)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()
