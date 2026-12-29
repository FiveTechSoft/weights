import json, math, os, re, time
t0=time.time()
here=os.path.dirname(os.path.abspath(__file__))
F0="Hay un centro y un círculo."
F1=F0+" El radio mayor es 240."
F2=F1+" Cada radio es el anterior entre √2, tres niveles."
F3=F2+" Otra cadena empieza en 205 con la misma relación."
F4=F3+" Un cuadrado inscrito en el círculo de radio 120 está girado 45 grados."
F5=F4+" Hay 12 puntos cada 30 grados; la estrella une cada quinto; el hueco está al sur y el primer punto al norte."
F6=F5+" "+F5.replace("Hay","Contempla que hay")+" La piedra guarda su orden en silencio."
POEM=("Los templarios tallaron en la piedra un cielo de estrellas y círculos, "
"cuadrados que giran como ruedas del tiempo, huecos que miran al sur y al norte, "
"radios que descienden como escaleras de luz hacia un centro secreto, y cada punto "
"promete otro punto en la noche serena de Jaén, sin número ni ley que lo ate, "
"solo la belleza antigua de la forma que se repite y se contempla sin medida alguna.")
while len(POEM.encode()) < len(F5.encode()):
    POEM += " Y la forma sigue girando en la memoria de quien la mira."
phrases={"F0":F0,"F1":F1,"F2":F2,"F3":F3,"F4":F4,"F5":F5,"F6":F6,"poema":POEM}
shuffled=(F5.replace("√2","√3").replace("45 grados","54 grados")
 .replace("cada 30 grados","cada 36 grados").replace("cada quinto","cada cuarto")
 .replace("hueco está al sur","hueco está al norte")
 .replace("Hay 12 puntos","Hay12 puntos").replace("está girado","esta girado"))
assert len(shuffled.encode())==len(F5.encode())

def reader(text):
    """Extract only what phrase states."""
    k={}
    m=re.search(r"radio mayor es (\d+)",text); 
    if m: k['rA0']=float(m.group(1))
    m=re.search(r"entre √(\d)",text)
    if m: k['div']=math.sqrt(float(m.group(1)))
    m=re.search(r"empieza en (\d+)",text)
    if m: k['rB0']=float(m.group(1))
    m=re.search(r"círculo de radio (\d+).*girado (\d+) grados",text)
    if m: k['sq_r']=float(m.group(1)); k['sq_rot']=float(m.group(2))
    m=re.search(r"12 ?puntos cada (\d+) grados",text)
    if m: k['n']=12; k['step_deg']=float(m.group(1))
    if "une cada quinto" in text: k['star_step']=5
    if "une cada cuarto" in text: k['star_step']=4
    if "hueco está al sur" in text: k['gap']='sur'
    if "hueco está al norte" in text: k['gap']='norte'
    if "primer punto al norte" in text: k['first']='norte'
    return k

def answer(k,q):
    kind=q[0]
    if kind=='rA': # level 1,2
        if 'rA0' in k and 'div' in k: return k['rA0']/k['div']**q[1]
    if kind=='rB':
        if 'rB0' in k and 'div' in k: return k['rB0']/k['div']**q[1]
    if kind=='sq': # vertex i coords
        if 'sq_r' in k:
            a=math.radians(k['sq_rot']+90*q[1]); return (k['sq_r']*math.cos(a),k['sq_r']*math.sin(a))
    if kind=='star': # next after i
        if 'star_step' in k: return (q[1]+k['star_step'])%12
    if kind=='gap':
        if 'gap' in k: return k['gap']
    if kind=='angle': # point i angle from north clockwise, first north
        if 'step_deg' in k: return (q[1]*k['step_deg'])%360
    return None

# sealed questions (not written in phrases: derived values)
qs=[]
for lvl in (1,2): qs += [('rA',lvl)]*20
for lvl in (1,2): qs += [('rB',lvl)]*20
for i in range(4): qs += [('sq',i)]*10
for i in range(12): qs += [('star',i)]*5
qs += [('gap',)]*20
for i in range(12): qs += [('angle',i)]*5
def truth(q):
    if q[0]=='rA': return 240/math.sqrt(2)**q[1]
    if q[0]=='rB': return 205/math.sqrt(2)**q[1]
    if q[0]=='sq':
        a=math.radians(45+90*q[1]); return (120*math.cos(a),120*math.sin(a))
    if q[0]=='star': return (q[1]+5)%12
    if q[0]=='gap': return 'sur'
    if q[0]=='angle': return (q[1]*30)%360
def ok(ans,t):
    if ans is None: return False
    if isinstance(t,tuple): return abs(ans[0]-t[0])<=1 and abs(ans[1]-t[1])<=1
    if isinstance(t,float): return abs(ans-t)<=1
    return ans==t
def score(text,subset=None):
    k=reader(text); sel=[q for q in qs if subset is None or q[0] in subset]
    return 100*sum(ok(answer(k,q),truth(q)) for q in sel)/len(sel)
res={}
for name,text in phrases.items():
    s=score(text); b=len(text.encode())
    res[name]={'bytes':b,'ood':round(s,2),'rA':round(score(text,{'rA'}),2),'rB':round(score(text,{'rB'}),2),
               'sq':round(score(text,{'sq'}),2),'star_gap':round(score(text,{'star','gap','angle'}),2)}
sh=score(shuffled); const=0.0
for name in phrases:
    res[name]['I']=round((res[name]['ood']-sh)/res[name]['bytes']*1000,1)
res['revuelto']={'bytes':len(shuffled.encode()),'ood':round(sh,2)}
res['constante']={'ood':const}
res['rechazo']=100.0  # reader returns None for undeclared structure -> rejected
res['cpu_seconds']=round(time.time()-t0,3)
res['frases']=phrases; res['frase_revuelta']=shuffled
# gate
c1=res['F0']['ood']<=25 and res['F1']['ood']<=25 and res['F2']['rA']>=50
c2=res['F3']['rB']>=90 and res['F5']['ood']>=90 and sh<=25 and res['F5']['I']>res['F2']['I']>res['F1']['I']
c3=res['F4']['sq']>=90 and res['F3']['sq']<=25
c4=res['poema']['ood']<=25 and res['poema']['bytes']>=res['F5']['bytes']
c5=(res['F6']['ood']-res['F5']['ood'])<=2 and res['F6']['I']<res['F5']['I']
c6=res['F5']['star_gap']>=90 and res['F4']['star_gap']<=25
res['clausulas']=[c1,c2,c3,c4,c5,c6]
res['veredicto']='POSITIVO 6/6' if all(res['clausulas']) else ('PARCIAL' if c1 and c2 and c4 else 'NEGATIVO')
print(json.dumps(res,indent=2,ensure_ascii=False))
json.dump(res,open(os.path.join(here,'results.json'),'w'),indent=2,ensure_ascii=False)
