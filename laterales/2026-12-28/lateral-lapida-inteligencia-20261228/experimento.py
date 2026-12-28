import json, math, random, zlib
from itertools import combinations

# --- Brazo forma: programa generador (esto es lo que "viaja") ---
PROGRAMA = """import math
# lapida: losa 750, centro 0,0, norte +y
R=[240,205]                      # dos estrellas; radios /sqrt2 salen solos
paso=5                           # {12/5}: un solo trazo
cuadrado=230; r_cuad=50          # cuadrado central, 4 circulos cuadrante
letras={90:'Alef',180:'Mem',0:'Shin'}  # sur (270) vacio: orienta
def vertices(R):
    return [(R*math.cos(math.radians(90+30*k)),
             R*math.sin(math.radians(90+30*k))) for k in range(12)]
def cuerdas(R):
    v=vertices(R)
    return [(v[k],v[(k+paso)%12]) for k in range(12)]
# prolongaciones: cada cuerda hasta el borde de la losa (+-375)
"""
bytes_forma = len(PROGRAMA.encode())

def vertices(R):
    return [(R*math.cos(math.radians(90+30*k)),
             R*math.sin(math.radians(90+30*k))) for k in range(12)]

def seg_inter(p1,p2,p3,p4):
    d=(p2[0]-p1[0])*(p4[1]-p3[1])-(p2[1]-p1[1])*(p4[0]-p3[0])
    if abs(d)<1e-9: return None
    t=((p3[0]-p1[0])*(p4[1]-p3[1])-(p3[1]-p1[1])*(p4[0]-p3[0]))/d
    u=((p3[0]-p1[0])*(p2[1]-p1[1])-(p3[1]-p1[1])*(p2[0]-p1[0]))/d
    if 0<t<1 and 0<u<1:
        return (p1[0]+t*(p2[0]-p1[0]), p1[1]+t*(p2[1]-p1[1]))
    return None

# --- Lo deducible sin ver (retenido: no escrito en el programa) ---
puntos=[]; radios_deducidos=[]
for R in (240,205):
    v=vertices(R); puntos+=v
    cuerdas=[(v[k],v[(k+5)%12]) for k in range(12)]
    inter=[]
    for a,b in combinations(cuerdas,2):
        p=seg_inter(a[0],a[1],b[0],b[1])
        if p: inter.append(p)
    # deduplicar a 0,1 mm
    uniq={}
    for p in inter: uniq[(round(p[0],1),round(p[1],1))]=p
    puntos+=list(uniq.values())
    radios_deducidos.append((R, len(uniq),
        sorted({round(math.hypot(*p),2) for p in uniq.values()})))
# radios cadena /sqrt2 predichos vs rotulados en el libro
cadena=[(240,240/math.sqrt(2),169),(240/math.sqrt(2),120,120),
        (205,205/math.sqrt(2),144),(205/math.sqrt(2),102.5,102.5)]
errores=[abs(pred-rot) for _,pred,rot in cadena]
# orientacion: 4 puestos, 3 letras distintas + vacio -> 1 de 24 ordenaciones
bits_orientacion=math.log2(24)

n_puntos=len(puntos)
# --- Brazo tabla: cada punto guardado, nada deducido (int16 mm por coord) ---
bytes_tabla=n_puntos*4 + 6*2 + 24*4  # puntos + 6 radios + 24 extremos prolongacion aprox
# tabla textual ingenua (como la guardaria una persona: "x,y" por linea)
tabla_txt="\n".join(f"{x:.1f},{y:.1f}" for x,y in puntos)
bytes_tabla_txt=len(tabla_txt.encode())

# --- Control revuelto: mismos conteos, posiciones al azar ---
rng=random.Random(20261228)
azar=[(rng.uniform(-375,375),rng.uniform(-375,375)) for _ in range(n_puntos)]
azar_txt="\n".join(f"{x:.1f},{y:.1f}" for x,y in azar)
# compresion zlib de ambas tablas: la estructurada tiene redundancia, la azar no
z_tabla=len(zlib.compress(tabla_txt.encode(),9))
z_azar=len(zlib.compress(azar_txt.encode(),9))
z_prog=len(zlib.compress(PROGRAMA.encode(),9))

res=dict(
  bytes_forma=bytes_forma, bytes_forma_zlib=z_prog,
  n_puntos_deducidos=n_puntos, radios_interseccion=radios_deducidos,
  errores_cadena_mm=[round(e,2) for e in errores],
  bits_orientacion=round(bits_orientacion,2),
  bytes_tabla_binaria=bytes_tabla, bytes_tabla_texto=bytes_tabla_txt,
  compresion_vs_tabla_binaria=round(bytes_tabla/bytes_forma,2),
  compresion_vs_tabla_texto=round(bytes_tabla_txt/bytes_forma,2),
  zlib_tabla=z_tabla, zlib_azar=z_azar,
  compresion_azar=round(len(azar_txt)/z_azar,2),
  palabras_equivalentes=round(bytes_forma/6),
  bits_por_punto_deducido=round(bytes_forma*8/n_puntos,1),
)
print(json.dumps(res,indent=1,ensure_ascii=False))
json.dump(res,open('/home/hatch/workspace/weights-improvement/lateral-lapida-inteligencia-20261228/resultados.json','w'),indent=1)
