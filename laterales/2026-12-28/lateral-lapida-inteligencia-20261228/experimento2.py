import json, math, random, zlib
# Bitmap 1mm, losa 750x750. Solo lo declarado: circulos cadena, 2 estrellas
# {12/5} con prolongaciones al borde, cuadrado central. Sin letras ni
# circulos de cuadrante (centros no declarados): cota inferior de tinta.
N=750; C=375
img=bytearray(N*N)
def px(x,y):
    ix,iy=round(x)+C,round(y)+C
    if 0<=ix<N and 0<=iy<N: img[iy*N+ix]=1
def linea(p,q):
    d=max(abs(q[0]-p[0]),abs(q[1]-p[1]),1)
    for i in range(int(d)+1):
        t=i/d; px(p[0]+t*(q[0]-p[0]),p[1]+t*(q[1]-p[1]))
def circulo(R):
    for i in range(int(2*math.pi*R)+1):
        a=2*math.pi*i/(2*math.pi*R); px(R*math.cos(a),R*math.sin(a))
for R in (240,240/math.sqrt(2),120,205,205/math.sqrt(2),102.5): circulo(R)
for R in (240,205):
    v=[(R*math.cos(math.radians(90+30*k)),R*math.sin(math.radians(90+30*k))) for k in range(12)]
    for k in range(12):
        p,q=v[k],v[(k+5)%12]
        # prolongar hasta borde losa
        dx,dy=q[0]-p[0],q[1]-p[1]
        ts=[t for t in ((375-p[0])/dx if dx else 9e9,(-375-p[0])/dx if dx else 9e9,
                        (375-p[1])/dy if dy else 9e9,(-375-p[1])/dy if dy else 9e9) if t>1]
        t=min(ts); linea(p,(p[0]+t*dx,p[1]+t*dy))
s=115
for a,b in [((-s,-s),(s,-s)),((s,-s),(s,s)),((s,s),(-s,s)),((-s,s),(-s,-s))]: linea(a,b)
tinta=sum(img)
# control revuelto: mismos segmentos/circulos, centros/radios al azar
rng=random.Random(7); img2=bytearray(N*N); img,img_orig=img2,img
for _ in range(6): circulo(rng.uniform(80,260))
for _ in range(24):
    linea((rng.uniform(-375,375),rng.uniform(-375,375)),
          (rng.uniform(-375,375),rng.uniform(-375,375)))
tinta_azar=sum(img); img=img_orig
def pack(b):
    out=bytearray()
    for i in range(0,len(b),8):
        byte=0
        for j in range(8):
            if i+j<len(b): byte|=b[i+j]<<(7-j)
        out.append(byte)
    return bytes(out)
raw=pack(img); raw2=pack(img2)
res=dict(tinta_px=tinta, tinta_azar_px=tinta_azar,
  bitmap_crudo_B=len(raw), zlib_lapida=len(zlib.compress(raw,9)),
  zlib_azar=len(zlib.compress(raw2,9)),
  tabla_puntos_tinta_B=tinta*4,
  forma_programa_B=611, forma_parametros_B=16,
  compresion_programa_vs_tabla=round(tinta*4/611,1),
  compresion_parametros_vs_tabla=round(tinta*4/16),
  compresion_programa_vs_bitmap=round(len(raw)/611,1))
print(json.dumps(res,indent=1))
json.dump(res,open('resultados2.json','w'),indent=1)
