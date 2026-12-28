import math, itertools, random, json
from collections import Counter
# Geometria medida/declarada: estrella {12/5} R=240 y 205 mm, radios rotulados
# en el diagrama de medidas (p.67), cuadrado 230, circulos cuadrante r=50,
# caja letra 55, losa 750x750. Lecturas sefirot/senderos = autores.
radii=[240,205,169,144,120,102.5]
def pairs_near(rs,target,tol):
    return [(a,b,round(a/b,4)) for a,b in itertools.combinations(sorted(rs,reverse=True),2)
            if abs((a/b)/target-1)<tol]
out={}
for name,t in [('sqrt2',math.sqrt(2)),('phi',1.618034),('2',2.0)]:
    out[name]=pairs_near(radii,t,0.01)
# Control barajado: 6 radios uniformes mismo rango, mismos conteos de pares
random.seed(20261228)
for name,t in [('sqrt2',math.sqrt(2)),('phi',1.618034)]:
    obs=len(out[name]); hits=[]
    for _ in range(20000):
        rs=[random.uniform(100,240) for _ in range(6)]
        hits.append(len(pairs_near(rs,t,0.01)))
    out[name+'_control']={'obs':obs,'media':round(sum(hits)/len(hits),3),
                          'p_ge_obs':round(sum(h>=obs for h in hits)/len(hits),4)}
# Cadenas R, R/sqrt2, R/2
out['cadenas']={str(R):[R,round(R/math.sqrt(2),2),R/2] for R in (240,205)}
out['errores_mm']={'240->169':round(240/math.sqrt(2)-169,2),'205->144':round(205/math.sqrt(2)-144,2)}
# Intersecciones {12/5}
def pts(R): return [(R*math.cos(math.pi/2+2*math.pi*i/12),R*math.sin(math.pi/2+2*math.pi*i/12)) for i in range(12)]
def inter(p1,p2,p3,p4):
    d=(p2[0]-p1[0])*(p4[1]-p3[1])-(p2[1]-p1[1])*(p4[0]-p3[0])
    if abs(d)<1e-9: return None
    t=((p3[0]-p1[0])*(p4[1]-p3[1])-(p3[1]-p1[1])*(p4[0]-p3[0]))/d
    u=((p3[0]-p1[0])*(p2[1]-p1[1])-(p3[1]-p1[1])*(p2[0]-p1[0]))/d
    return (p1[0]+t*(p2[0]-p1[0]),p1[1]+t*(p2[1]-p1[1])) if 0<t<1 and 0<u<1 else None
for R in (240,205):
    P=pts(R); E=[(i,(i+5)%12) for i in range(12)]; qs=[]
    for (a,b),(c,d) in itertools.combinations(E,2):
        if len({a,b,c,d})<4: continue
        q=inter(P[a],P[b],P[c],P[d])
        if q: qs.append(round(math.hypot(*q),2))
    out[f'intersecciones_R{R}']={'n':len(qs),'radios':dict(Counter(qs))}
out['asignaciones']={'10_sefirot_en_12_vertices':math.perm(12,10),
                     '22_letras_en_22_senderos':math.factorial(22)}
out['simetria']={'estrella_sola_D12':24,'con_cuadrado_y_4_circulos_D4':8,
                 'con_3_letras_distintas_N_E_W_y_sur_vacio':1}
print(json.dumps(out,ensure_ascii=False,indent=1))
open('resultados.json','w').write(json.dumps(out,ensure_ascii=False,indent=1))
