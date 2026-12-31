#!/usr/bin/env python3
"""Rebuild 4 Mision Andalucia PDFs: 10 slides, rich vector graphics/charts.
Figures copied from previous verified PDFs + results.json (pilot). No sending.
Illustrations are schematic drawings, not photographs or sector claims."""
import json, os, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, Rectangle, FancyArrowPatch, Wedge
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.font_manager as fm

for p in ["/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
          "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
          "/usr/share/fonts/truetype/noto/NotoSansDisplay-Bold.ttf"]:
    if os.path.exists(p): fm.fontManager.addfont(p)
plt.rcParams["font.family"] = "Noto Sans"
HERE = os.path.dirname(os.path.abspath(__file__))
RES = json.load(open(os.path.join(HERE, "pilot_results.json")))
OUT = os.path.expanduser("~/workspace/your_files")
NAVY="#07182E"; INK="#10233B"; MUT="#5B6B7E"; BG="#F4F7FB"; PINK="#D6336C"; CYAN="#18B7D6"; GOLD="#F2B705"; WHITE="#FFFFFF"
SLOGAN="Tecnología para mejorar la vida de todos"

DATA={
"movilidad":dict(sector="Smart Mobility",place="Alhaurín de la Torre",accent="#2563EB",accent2="#18B7D6",
 title="La ciudad aprende\na moverse",sub="WSPLang genera un modelo vivo para cada corredor. Aprende de cada episodio de tráfico y reescribe sus pesos en CPU, sin reentrenar con hardware costoso.",
 metric="100%",metriclab="episodios sellados a la meta\nen ciudad 24×24 · modelo 20 bytes",
 problem=("Cada calle cambia.\nEl modelo de ayer envejece hoy.","Obras, eventos, lluvia y nuevos hábitos rompen las reglas fijas. Reentrenar una IA grande para cada barrio es lento y caro.",
  [("Reglas rígidas","Un plan semafórico fijo no conoce el pulso real de cada corredor."),("Reentrenar cuesta","Cada cambio puede exigir datos, GPU, tiempo y validación."),("Una IA genérica no basta","No un chatbot local: un modelo nacido para esa calle.")],
  "Como un conductor que conoce su barrio: aprende qué relaciones se repiten y deduce la siguiente."),
 born="Modelo pequeño para un corredor, una línea o un cruce.",live="Observa conteos, tiempos de bus e incidencias; anota qué funcionó.",rewrite="Actualiza pesos, se verifica en semanas selladas y puede volver atrás.",
 case=("Un corredor que se anticipa","Piloto en sombra, sin controlar tráfico al principio. Recomienda; una persona decide.",
  ["Conteos y velocidades por tramo","Tiempos reales de autobús","Obras, eventos e incidencias"],
  ["Riesgo de congestión por tramo y hora","Ruta o ajuste semafórico recomendado","Qué pesos cambiaron y por qué"]),
 evidence=[("Ciudad 3D 24×24",100,"100%","80 nunca vividos · cero 0% · revuelto 1,25%"),("Alarma + corrección",99.54,"99,54%","56,2 etiquetas frente a 121,8"),("Cambio de ley + nombres",94.26,"94,26%","corrige solo el peldaño caduco"),("Restricciones tipo sudoku",100,"20/20","942/942 pasos explicados")],
 gate=("Mejorar sin tocar el tráfico","Primero en sombra. Solo si supera la puerta se propone una prueba controlada con la autoridad competente.",
  ["Predicción de tiempo de viaje vs sistema actual","Falsas alarmas y episodios extremos","Etiquetas tras obras o cambios de patrón","Coste CPU, bytes y vuelta atrás exacta"]),
 value=("Un modelo por corredor.\nBytes, no centros de datos.",[("Adaptación local","Cada corredor aprende su ritmo sin copiar otra ciudad."),("CPU y borde","Pesos pequeños y auditables en el equipo existente."),("Cambio sin reentreno","Obras o eventos reescriben pocos pesos.")]),
 months=["Corredor y datos acordados; línea base y puerta sellada","Modelo vivo en sombra: predice y explica","Adaptación a obras/eventos con corrección mínima","Comparación sellada frente al sistema actual","Demo Day: mejora, coste, límites y decisión"],
 pilot=("el corredor que aprende","Mueve hora punta, lluvia, evento y obras; pulsa «Vivir 20 episodios» y mira cómo reescribe sus pesos y anticipa la congestión.")),
"logistica":dict(sector="Logística Portuaria",place="Algeciras",accent="#0E7490",accent2="#18B7D6",
 title="El puerto aprende\ncada turno",sub="WSPLang genera un modelo vivo para cada puerta, patio o ruta. Aprende de la operación y reescribe sus pesos sin reentrenar con hardware costoso.",
 metric="20/20",metriclab="problemas de restricciones en sellado\n942/942 pasos de deducción explicados",
 problem=("Cada turno es distinto.\nLa regla fija llega tarde.","Llegadas, averías, cambios de patio y picos de demanda convierten el plan en una foto vieja. Reentrenar para cada cambio no escala.",
  [("Cuellos invisibles","La cola nace en relaciones entre puerta, patio y muelle."),("Cambios constantes","Un layout o cliente nuevo invalida el modelo de ayer."),("Una IA genérica no basta","Generamos el modelo de esa operación, no un asistente local.")],
  "Como un jefe de turno experimentado: reconoce el patrón que anuncia el atasco."),
 born="Modelo pequeño para una operación concreta y sus restricciones.",live="Observa llegadas, movimientos, esperas y equipos disponibles.",rewrite="Actualiza pesos, predice el cuello y deja auditoría y vuelta atrás.",
 case=("Anticipar el cuello de botella","Piloto en sombra sobre una puerta o patio. Recomienda; planificación decide.",
  ["Llegadas y citas por franja","Movimientos y tiempos de espera","Equipos, averías y ocupación del patio"],
  ["Riesgo de cola por hora y zona","Franja, ruta o secuencia recomendada","Explicación verificable de la recomendación"]),
 evidence=[("Ciudad/ruta 24×24",100,"100%","80 episodios sellados · 20 bytes"),("Alarma + corrección",99.54,"99,54%","56,2 etiquetas frente a 121,8"),("Cambio de ley + nombres",94.26,"94,26%","corrección local si el mundo cambia"),("Restricciones tipo sudoku",100,"20/20","solución única, porqué paso a paso")],
 gate=("Predecir mejor que el plan actual","Primero en sombra, con turnos sellados. Ninguna recomendación opera sin superar la comparación acordada.",
  ["Error al predecir espera y ocupación","Avisos útiles frente a falsas alarmas","Adaptación tras cambio de layout o patrón","Coste CPU, bytes, auditoría y vuelta atrás"]),
 value=("Un modelo por operación.\nSe adapta sin reentrenar.",[("Conocimiento del turno","Aprende relaciones de puerta, patio y muelle."),("CPU y borde","Pesos pequeños para sistemas existentes."),("Cambio controlado","Corrige el peldaño caduco y se verifica.")]),
 months=["Operación, datos y línea base; puerta sellada","Modelo vivo en sombra: predice colas y esperas","Recomendaciones explicadas a planificación","Prueba sellada tras cambio de patrón o layout","Demo Day: mejora, coste, límites y despliegue"],
 pilot=("el puerto que anticipa","Mueve barcos, camiones, grúas y viento; pulsa «Vivir 20 episodios» y mira cómo reescribe sus pesos y anticipa el cuello de botella.")),
"agro":dict(sector="Agrotech",place="El Ejido",accent="#15803D",accent2="#65A30D",
 title="Cada invernadero\naprende su clima",sub="WSPLang genera un modelo vivo para cada parcela o cultivo. Aprende de cada riego y reescribe sus pesos en CPU, sin entrenamiento costoso.",
 metric="92,1%",metriclab="acierto sellado del siguiente paso\nen serie viva de 12.800 pasos",
 problem=("Cada invernadero es un mundo.\nLa receta general no basta.","Variedad, suelo, orientación y estación cambian la respuesta al riego. Un modelo genérico puede llegar tarde o regar de más.",
  [("Microclima propio","Dos parcelas vecinas no responden igual al mismo riego."),("La estación cambia","Lo aprendido en invierno puede caducar en primavera."),("Una IA genérica no basta","Generamos el modelo de esa parcela, no un asistente local.")],
  "Como el agricultor que conoce su tierra: observa, recuerda qué funcionó y ajusta la mano."),
 born="Modelo pequeño para parcela, variedad y sistema de riego.",live="Observa clima, sustrato, riego y respuesta de la planta.",rewrite="Actualiza pesos, recomienda y se abstiene fuera de su mundo.",
 case=("Regar cuando la planta lo pide","Recomendación supervisada. El técnico agrícola decide; el modelo aprende de cada episodio.",
  ["Temperatura, humedad y radiación","Humedad del sustrato y drenaje","Riegos, fertirriego y respuesta observada"],
  ["Riesgo de estrés hídrico por franja","Dosis y momento recomendados","Explicación y abstención si falta evidencia"]),
 evidence=[("Geometría que se organiza",100,"100%","deducción sellada · organización 0 a 0,993"),("Hechos + ley",98.2,"98,2%","abstención 100% ante hecho no vivido"),("Cambio de ley + nombres",94.26,"94,26%","corrección local al cambiar el patrón"),("Serie viva temporal",92.1,"92,1%","siguiente paso · 12.800 pasos sellados")],
 gate=("Menos agua solo si la planta no sufre","Comparación controlada por filas o sectores, semanas selladas y criterio agronómico previo.",
  ["Agua aplicada y drenaje vs manejo actual","Alertas de estrés: aciertos y falsas alarmas","Respuesta del cultivo y calidad observada","Adaptación a estación o variedad"]),
 value=("Un modelo por parcela.\nAprende sin gran hardware.",[("Precisión local","La receta nace del microclima real."),("CPU y borde","Pesos pequeños junto al cabezal o equipo existente."),("Corrección estacional","Si cambia la ley, reescribe solo lo caduco.")]),
 months=["Parcela, sensores y línea base; puerta agronómica","Modelo vivo en sombra: predice estrés y necesidad","Recomendación supervisada de dosis y momento","Comparación controlada y cambio de patrón","Demo Day: agua, planta, coste y límites"],
 pilot=("el invernadero que aprende su clima","Mueve temperatura, humedad, sol y suelo seco; pulsa «Vivir 20 episodios» y mira cómo reescribe sus pesos y recomienda el riego.")),
"gaming":dict(sector="Gaming",place="Jaén",accent="#9333EA",accent2="#18B7D6",
 title="NPC y mundos que\naprenden jugando",sub="Sin entrenamiento costoso. Un agente en un mundo 3D reescribe sus pesos tras cada episodio vivido y mejora en pruebas nunca vistas.",
 metric="100%",metriclab="episodios sellados a la meta\nciudad 24×24 · pesos 20 bytes",
 problem=("Entrenar cuesta.\nEl guion se vuelve previsible.","Entrenar IA de juego exige datos, GPU y tiempo; cada cambio de diseño puede obligar a reentrenar. Los NPC guionizados no se adaptan al jugador ni al mundo.",
  [("GPU y tiempo","El coste de experimentar limita la ambición creativa."),("Conducta fija","El NPC guionizado se aprende y deja de sorprender."),("Cambiar = reentrenar","Un cambio de diseño puede invalidar el modelo.")],
  "El mundo deja de ser una foto: el agente vive, anota y cambia con el jugador."),
 born="Agente pequeño para un NPC, nivel o mundo concreto.",live="Juega partidas y episodios; anota qué funcionó y dónde duda.",rewrite="Reescribe pocos pesos y se verifica en escenarios sellados.",
 case=("Mundo 3D vivo","Ciudad voxel jugable en navegador: avatar, calles, edificios, tráfico y metas. El agente aprende y sus barras de pesos se mueven en pantalla.",
  ["Partidas y episodios vividos","Estilo del jugador: riesgo y precisión","Escenarios y metas nunca vistas"],
  ["Conducta adaptada al jugador","Detalle de escena 72,1× en 4 peldaños","80 episodios sellados: 100% a la meta"]),
 evidence=[("Mundo 3D 24×24",100,"100%","80 episodios nunca vividos"),("Rubik 2×2",100,"40/40","mezclas selladas de 8 giros"),("Música viva",92.1,"92,1%","siguiente nota · 12.800 pasos"),("Go self-play",73.3,"73,3%","vs aleatorio y vs revuelto"),("Ajedrez self-play",61.25,"61,25%","vs base material · 100% vs aleatorio")],
 gate=("Mejora sellada, no solo diversión","Cada mejora se verifica en escenarios sellados, con controles revueltos y vuelta atrás exacta antes de adoptarla.",
  ["Mejora frente a NPC guionizado y base dada","Adaptación al estilo sin perder equilibrio","Coste CPU y bytes del agente","Rollback exacto si una mejora empeora"]),
 value=("Valor para estudios.\nBytes, no gigabytes.",[("Prototipar en CPU","NPC adaptativos con artefactos de bytes."),("Sin reentrenar el grande","Dificultad y conducta por jugador."),("Auditable","Puerta previa, sellado, control y rollback.")]),
 months=["NPC 3D jugable + métricas selladas","Adaptación al estilo del jugador","Editor WSPLang para diseñadores","Prueba con estudio/usuarios","Demo Day: mejora, coste y límites"],
 pilot=("el NPC que se adapta al jugador","Mueve agresividad, precisión, velocidad y riesgo; pulsa «Vivir 20 episodios» y mira cómo reescribe sus pesos y ajusta la presión del NPC.")),
}

def fig():
    f=plt.figure(figsize=(13.333,7.5),dpi=110); f.patch.set_facecolor(BG)
    ax=f.add_axes([0,0,1,1]); ax.set_xlim(0,960); ax.set_ylim(0,540); ax.axis("off"); return f,ax
def rr(ax,x,y,w,h,fc,ec="none",r=16,lw=1.2,alpha=1,z=1):
    p=FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",fc=fc,ec=ec,lw=lw,alpha=alpha,zorder=z); ax.add_patch(p); return p
def txt(ax,x,y,s,size=15,color=INK,weight="normal",ha="left",va="top",z=5,ls=1.25):
    return ax.text(x,y,s,fontsize=size,color=color,weight=weight,ha=ha,va=va,zorder=z,linespacing=ls)
def wrap(s,n): return "\n".join(textwrap.wrap(s,n))
def footer(ax,d,n,dark=False):
    c="#B9C7D8" if dark else "#8A99AD"
    ax.plot([48,912],[34,34],color=c,lw=.7,alpha=.55,zorder=4)
    txt(ax,48,26,"FiveTechSoft · WSPLang · Misión Andalucía",8.5,c,va="center")
    txt(ax,912,26,f"{d['sector']} · {n} / 10",8.5,c,ha="right",va="center")
def header(ax,d,kicker,title,n,sub=None):
    txt(ax,48,506,kicker,10.5,PINK,"bold",va="center")
    txt(ax,48,486,title,29,NAVY,"bold",ls=1.08)
    y=486-34*(title.count("\n")+1)
    if sub: txt(ax,48,y,wrap(sub,104),13.5,MUT)
    footer(ax,d,n)
def arrow(ax,x1,y1,x2,y2,color=PINK,lw=2.4):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=16,color=color,lw=lw,zorder=6,shrinkA=2,shrinkB=2))

# ---------- schematic illustrations ----------
def panel(ax,x,y,w,h,top,bottom):
    # vertical gradient image clipped by rounded-ish rectangle overlay frame
    grad=np.linspace(0,1,160).reshape(-1,1)
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list("g",[bottom,top])
    ax.imshow(grad,extent=[x,x+w,y,y+h],origin="lower",cmap=cmap,aspect="auto",zorder=1)
    rr(ax,x,y,w,h,"none",ec="#FFFFFF",r=20,lw=1.4,alpha=.75,z=8)
def sun(ax,x,y,r=24,c="#FFD166"):
    ax.add_patch(Circle((x,y),r,color=c,zorder=3,alpha=.95)); ax.add_patch(Circle((x,y),r*1.55,color=c,zorder=2,alpha=.18))
def building(ax,x,y,w,h,c,win="#FFE9A8"):
    ax.add_patch(Rectangle((x,y),w,h,color=c,zorder=3))
    for i in range(max(1,int(w//17))):
        for j in range(max(1,int(h//24))):
            if (i*3+j*7)%4: ax.add_patch(Rectangle((x+6+i*17,y+8+j*24),8,11,color=win,zorder=4,alpha=.92))
def car(ax,x,y,s,c):
    rr(ax,x,y,54*s,15*s,c,r=6*s,z=6); rr(ax,x+11*s,y+12*s,30*s,14*s,c,r=6*s,z=6)
    for dx in (12,42): ax.add_patch(Circle((x+dx*s,y+2*s),6*s,color="#10233B",zorder=7)); ax.add_patch(Circle((x+dx*s,y+2*s),2.5*s,color="#DDE8F5",zorder=8))
def illus_city(ax,x,y,w,h):
    panel(ax,x,y,w,h,"#7DD3FC","#123B6D"); sun(ax,x+w*.82,y+h*.80,22)
    for bx,bw,bh,c in [(0,.16,.58,"#164E7E"),(.14,.13,.76,"#0E3A63"),(.26,.17,.48,"#1D6FA5"),(.62,.15,.70,"#0E3A63"),(.76,.16,.55,"#164E7E"),(.90,.10,.82,"#123B6D")]:
        building(ax,x+bx*w,y+h*.24,bw*w,bh*h*.62,c)
    ax.add_patch(Polygon([(x,y),(x+w,y),(x+w*.78,y+h*.30),(x+w*.20,y+h*.30)],color="#22344A",zorder=5))
    for t in np.linspace(.08,.92,7):
        yy=y+h*.30*t; ww=5+18*t; ax.add_patch(Polygon([(x+w/2-ww/2,yy),(x+w/2+ww/2,yy),(x+w/2+ww*.62,yy+h*.045),(x+w/2-ww*.62,yy+h*.045)],color="#F8E16C",zorder=6))
    xs=x+w*np.array([.18,.38,.55,.72]); ys=y+h*np.array([.10,.25,.39,.55])
    ax.plot(xs,ys,color=PINK,lw=4,ls=(0,(2,2)),zorder=7,solid_capstyle="round")
    for px,py in zip(xs,ys): ax.add_patch(Circle((px,py),7,color=WHITE,zorder=8)); ax.add_patch(Circle((px,py),4,color=PINK,zorder=9))
    car(ax,x+w*.16,y+h*.08,.85,"#F43F5E"); car(ax,x+w*.63,y+h*.13,.65,"#F2B705"); car(ax,x+w*.52,y+h*.30,.42,CYAN)
    # traffic light
    rr(ax,x+w*.86,y+h*.28,24,62,"#10233B",r=7,z=8)
    for i,c in enumerate(["#EF4444","#F2B705","#22C55E"]): ax.add_patch(Circle((x+w*.86+12,y+h*.28+48-i*17),6,color=c,zorder=9))
def container(ax,x,y,w,h,c):
    ax.add_patch(Rectangle((x,y),w,h,color=c,zorder=5,ec="#FFFFFF",lw=.8))
    for i in range(1,6): ax.plot([x+i*w/6]*2,[y+3,y+h-3],color="#FFFFFF",lw=1,alpha=.45,zorder=6)
def illus_port(ax,x,y,w,h):
    panel(ax,x,y,w,h,"#7DD3FC","#075985"); sun(ax,x+w*.86,y+h*.82,20)
    ax.add_patch(Rectangle((x,y),w,h*.30,color="#0369A1",zorder=2))
    for i in range(7): ax.plot(x+w*np.linspace(.03,.97,40),y+h*(.05+i*.035)+3*np.sin(np.linspace(0,9,40)+i),color="#BAE6FD",lw=1.4,alpha=.65,zorder=3)
    ax.add_patch(Polygon([(x+w*.08,y+h*.27),(x+w*.72,y+h*.27),(x+w*.63,y+h*.38),(x+w*.16,y+h*.38)],color="#7C2D12",zorder=4))
    cols=["#F43F5E","#F59E0B","#2563EB","#16A34A","#9333EA","#0891B2"]
    for row in range(3):
        for col in range(4): container(ax,x+w*(.17+col*.125),y+h*(.38+row*.105),w*.115,h*.095,cols[(row*4+col)%6])
    for cx in (.25,.62):
        ax.plot([x+w*cx,x+w*cx],[y+h*.38,y+h*.88],color="#F2B705",lw=7,zorder=7,solid_capstyle="round")
        ax.plot([x+w*(cx-.16),x+w*(cx+.22)],[y+h*.88]*2,color="#F2B705",lw=7,zorder=7,solid_capstyle="round")
        ax.plot([x+w*(cx+.13)]*2,[y+h*.88,y+h*.68],color="#10233B",lw=2,zorder=7)
        container(ax,x+w*(cx+.065),y+h*.57,w*.13,h*.10,cols[int(cx*10)%6])
    ax.add_patch(Rectangle((x,y+h*.30),w,h*.055,color="#334155",zorder=4))
    car(ax,x+w*.76,y+h*.34,.62,"#F8FAFC")
def plant(ax,x,y,s):
    ax.plot([x,x],[y,y+34*s],color="#15803D",lw=4*s,zorder=6,solid_capstyle="round")
    for dx,dy,ang in [(-16,22,35),(16,27,-35),(-13,36,25),(13,42,-25)]:
        e=plt.matplotlib.patches.Ellipse((x+dx*s,y+dy*s),30*s,13*s,angle=ang,color="#22C55E",zorder=6); ax.add_patch(e)
    ax.add_patch(Circle((x,y+48*s),7*s,color="#EF4444",zorder=7))
def illus_agro(ax,x,y,w,h):
    panel(ax,x,y,w,h,"#BAE6FD","#166534"); sun(ax,x+w*.84,y+h*.82,22)
    # greenhouse arcs
    for i in range(5):
        xx=x+w*(.08+i*.21); th=np.linspace(0,np.pi,60)
        ax.plot(xx+w*.105*np.cos(th),y+h*.28+h*.52*np.sin(th),color="#E0F2FE",lw=3,alpha=.9,zorder=4)
    ax.plot([x+w*.02,x+w*.98],[y+h*.28]*2,color="#E0F2FE",lw=3,zorder=4)
    ax.add_patch(Rectangle((x,y),w,h*.28,color="#14532D",zorder=3))
    for row in range(3):
        yy=y+h*(.05+row*.075); ax.add_patch(Polygon([(x+w*.04,yy),(x+w*.96,yy),(x+w*.88,yy+h*.045),(x+w*.12,yy+h*.045)],color="#3F6212",zorder=4))
        for i in range(6): plant(ax,x+w*(.14+i*.145),yy+h*.025,.55+row*.13)
    for i in range(26):
        xx=x+w*(.06+.88*((i*37)%100)/100); yy=y+h*(.48+.38*((i*53)%100)/100)
        ax.plot([xx,xx-4],[yy,yy-11],color="#38BDF8",lw=2.2,zorder=7,solid_capstyle="round")
    rr(ax,x+w*.78,y+h*.34,58,34,"#10233B",r=8,z=8); txt(ax,x+w*.78+29,y+h*.34+17,"sensor",9,WHITE,"bold",ha="center",va="center",z=9)
def cube(ax,x,y,s,c1,c2,c3):
    ax.add_patch(Polygon([(x,y+s*.5),(x+s*.5,y+s*.75),(x+s,y+s*.5),(x+s*.5,y+s*.25)],color=c1,zorder=5))
    ax.add_patch(Polygon([(x,y+s*.5),(x+s*.5,y+s*.25),(x+s*.5,y-s*.35),(x,y-s*.1)],color=c2,zorder=5))
    ax.add_patch(Polygon([(x+s,y+s*.5),(x+s*.5,y+s*.25),(x+s*.5,y-s*.35),(x+s,y-s*.1)],color=c3,zorder=5))
def illus_game(ax,x,y,w,h):
    panel(ax,x,y,w,h,"#312E81","#0B1026")
    for i in range(45):
        ax.add_patch(Circle((x+w*((i*41)%100)/100,y+h*(.55+.42*((i*29)%100)/100)),1.6,color=WHITE,zorder=2,alpha=.8))
    sun(ax,x+w*.84,y+h*.80,17,"#F0ABFC")
    cols=[("#67E8F9","#2563EB","#1E3A8A"),("#F9A8D4","#DB2777","#831843"),("#FDE68A","#F59E0B","#92400E"),("#A7F3D0","#059669","#064E3B")]
    pos=[(.05,.18,58),(.20,.30,76),(.38,.16,52),(.55,.34,88),(.74,.20,62),(.13,.48,44),(.68,.55,48),(.84,.42,54)]
    for i,(px,py,s) in enumerate(pos): cube(ax,x+w*px,y+h*py,s,*cols[i%4])
    xs=x+w*np.array([.12,.30,.47,.63,.80]); ys=y+h*np.array([.12,.24,.18,.36,.30])
    ax.plot(xs,ys,color="#FDE047",lw=4,ls=(0,(2,2)),zorder=8,solid_capstyle="round")
    for px,py in zip(xs,ys): ax.add_patch(Circle((px,py),6,color=WHITE,zorder=9))
    # avatar
    axx,ay=x+w*.47,y+h*.18; ax.add_patch(Circle((axx,ay+34),13,color="#FFD6E8",zorder=10)); rr(ax,axx-13,ay-4,26,30,PINK,r=9,z=10)
    txt(ax,x+w*.08,y+h*.88,"HP 100",13,"#F472B6","bold",z=9)
ILLUS={"movilidad":illus_city,"logistica":illus_port,"agro":illus_agro,"gaming":illus_game}
def weights_chart(ax,x,y,w,h,vals,color,title="Pesos del piloto · 14 bytes"):
    rr(ax,x,y,w,h,WHITE,ec="#DCE6F2",r=16,z=2); txt(ax,x+18,y+h-16,title,11,NAVY,"bold")
    cx=x+w*.50; top=y+h-48; bh=(h-72)/len(vals)
    ax.plot([cx,cx],[y+16,top],color="#CBD5E1",lw=1.4,zorder=3)
    for i,v in enumerate(vals):
        yy=top-(i+1)*bh+3; length=abs(v)/.36*(w*.33)
        rr(ax,min(cx,cx+np.sign(v)*length),yy,length,bh-7,color if v>=0 else PINK,r=5,z=4)
        txt(ax,x+18,yy+bh/2-3,f"w{i+1}",9,MUT,va="center")
        if w>=180: txt(ax,cx+np.sign(v)*(length+7),yy+bh/2-3,f"{v:+.2f}".replace(".",","),8.5,NAVY,"bold",ha="left" if v>=0 else "right",va="center")

# ---------- slides ----------
def s1(key,d):
    f,ax=fig(); ax.add_patch(Rectangle((0,0),960,540,color=NAVY,zorder=0))
    for i,c in enumerate([d["accent"],PINK,CYAN]): ax.add_patch(Circle((880-i*55,500-i*18),95-i*18,color=c,alpha=.16,zorder=1))
    ILLUS[key](ax,545,92,367,356)
    txt(ax,48,500,f"MISIÓN ANDALUCÍA · {d['place'].upper()} · {d['sector'].upper()}",10.5,"#F9A8D4","bold",va="center")
    rr(ax,48,448,430,30,"#FFFFFF",r=15,alpha=.12,z=3); txt(ax,64,463,"Generación dinámica de modelos · sin entrenamiento costoso",10.5,WHITE,"bold",va="center")
    txt(ax,48,428,d["title"],38,WHITE,"bold",ls=1.05)
    txt(ax,48,330,wrap(d["sub"],43),14.5,"#D7E3F2",ls=1.35)
    rr(ax,48,118,205,92,d["accent"],r=18,z=3); txt(ax,68,192,d["metric"],34,WHITE,"bold")
    txt(ax,278,192,d["metriclab"],12,"#D7E3F2",ls=1.3)
    txt(ax,48,88,SLOGAN,15,"#F9A8D4","bold")
    txt(ax,48,62,"Mejoran cuanto más se usan.",13,WHITE,"bold")
    txt(ax,545,72,"Presentación para la convocatoria · antes del 14 de enero",11,"#D7E3F2","bold")
    footer(ax,d,1,dark=True); return f
def s2(key,d):
    f,ax=fig(); title,sub,cards,quote=d["problem"]; header(ax,d,"EL PROBLEMA",title,2,sub)
    ILLUS[key](ax,648,222,264,168)
    for i,(t,b) in enumerate(cards):
        yy=322-i*82; rr(ax,48,yy,570,72,WHITE,ec="#DCE6F2",r=16,z=2)
        ax.add_patch(Circle((82,yy+36),19,color=[PINK,GOLD,d["accent"]][i],zorder=4)); txt(ax,82,yy+36,str(i+1),14,WHITE,"bold",ha="center",va="center",z=5)
        txt(ax,116,yy+56,t,15,NAVY,"bold"); txt(ax,116,yy+34,wrap(b,62),11.5,MUT)
    rr(ax,648,138,264,72,NAVY,r=16,z=2); txt(ax,668,192,"La regla fija\nllega tarde.",17,WHITE,"bold",ls=1.15)
    rr(ax,48,58,864,66,NAVY,r=16,z=2); txt(ax,72,108,wrap(quote,96),15,WHITE,"bold")
    return f
def s3(key,d):
    f,ax=fig(); header(ax,d,"LA DIFERENCIA WSP-LANG","No instalamos una IA.\nGeneramos el modelo.",3,
      "Frente a un modelo estático o una IA local genérica: WSPLang genera un modelo vivo para este sector y caso concreto; vive episodios y reescribe pocos pesos, sin entrenamiento costoso.")
    steps=[("1 · Nace",d["born"],d["accent"]),("2 · Vive",d["live"],CYAN),("3 · Reescribe",d["rewrite"],PINK)]
    for i,(t,b,c) in enumerate(steps):
        x=48+i*205; rr(ax,x,205,188,150,WHITE,ec="#DCE6F2",r=18,z=2)
        ax.add_patch(Circle((x+34,318),22,color=c,zorder=4)); txt(ax,x+34,318,str(i+1),16,WHITE,"bold",ha="center",va="center",z=5)
        txt(ax,x+20,282,t,16,NAVY,"bold"); txt(ax,x+20,254,wrap(b,24),11.5,MUT)
        if i<2: arrow(ax,x+190,280,x+203,280)
    weights_chart(ax,678,205,234,150,RES[key]["pesos"],d["accent"],"Pesos reales del piloto")
    rr(ax,48,92,864,76,NAVY,r=18,z=2)
    txt(ax,72,146,"Los pesos son el programa:",18,WHITE,"bold"); txt(ax,72,120,"Dinámico, no estático: se leen, comparan, reescriben y verifican.",15,"#F9A8D4","bold")
    # mini weight glyphs
    for i in range(14):
        hh=12+34*abs(np.sin(i*1.7)); rr(ax,610+i*20,112,11,hh,[CYAN,PINK,GOLD][i%3],r=4,z=4)
    return f
def s4(key,d):
    f,ax=fig(); title,sub,ins,outs=d["case"]; header(ax,d,"CASO CONCRETO",title,4,sub)
    ILLUS[key](ax,48,64,300,250)
    txt(ax,48,330,"Ilustración esquemática del caso",9,MUT)
    for j,(lab,items,x,c) in enumerate([("Lo que vive",ins,378,WHITE),("Lo que devuelve",outs,672,NAVY)]):
        rr(ax,x,150,240,196,c,ec="#DCE6F2" if j==0 else "none",r=18,z=2)
        txt(ax,x+20,322,lab,16,NAVY if j==0 else WHITE,"bold")
        for i,it in enumerate(items):
            yy=286-i*52; ax.add_patch(Circle((x+24,yy-5),5,color=PINK,zorder=5))
            txt(ax,x+40,yy,wrap(it,27),11.5,INK if j==0 else "#E2E8F0")
    arrow(ax,352,248,374,248); arrow(ax,622,248,668,248)
    rr(ax,378,64,534,62,"#FFF1F6",ec="#FBCFE8",r=16,z=2)
    txt(ax,398,108,"Sensores / episodios  ›  modelo vivo  ›  recomendación  ›  persona decide",13.5,NAVY,"bold")
    txt(ax,398,84,"En sombra primero: nada se automatiza sin superar la puerta sellada.",11.5,MUT)
    return f
def s5(key,d):
    f,ax=fig(); header(ax,d,"CÓMO APRENDE","Aprende viviendo.\nNo reentrenando.",5,
      "Cada episodio deja una corrección pequeña y comprobable. La inteligencia buscada es organización que deduce, no tamaño.")
    steps=[("Vive","episodios reales"),("Anota","qué funcionó\ny dónde duda"),("Reescribe","pocos pesos\nfórmula cerrada"),("Deduce","casos nunca\nvividos"),("Corrige","solo lo caduco\nvuelta atrás")]
    cols=[d["accent"],CYAN,PINK,GOLD,"#22C55E"]
    for i,((t,b),c) in enumerate(zip(steps,cols)):
        x=92+i*172; y=238+42*np.sin(i*np.pi/4)
        if i<4: arrow(ax,x+58,y,92+(i+1)*172-58,238+42*np.sin((i+1)*np.pi/4),color="#94A3B8")
        ax.add_patch(Circle((x,y),52,color=c,zorder=4)); ax.add_patch(Circle((x,y),63,color=c,alpha=.16,zorder=3))
        txt(ax,x,y+10,str(i+1),20,WHITE,"bold",ha="center",va="center",z=6); txt(ax,x,y-20,t,14,WHITE,"bold",ha="center",va="center",z=6)
        txt(ax,x,y-82,b,11.5,MUT,ha="center")
    rr(ax,48,64,864,58,NAVY,r=16,z=2)
    txt(ax,480,93,"Puerta antes de medir  ·  prueba sellada  ·  control revuelto  ·  veredicto honesto",15,WHITE,"bold",ha="center",va="center")
    return f
def s6(key,d):
    f,ax=fig(); r=RES[key]
    header(ax,d,"TABLA COMPARATIVA · MISMO COSTE","El modelo vivo gana\na igual coste.",6,
      "120 episodios sellados nunca vividos · todos los modelos ocupan 14 bytes · datos simulados declarados")
    def fmt(v,n=3): return f"{v:.{n}f}".replace(".",",")
    rows=[
      ("WSPLang dinámico (aprende viviendo)",r["aprendiz"],"—",True),
      ("Media histórica (modelo estático)",r["base"],f"error {fmt(r['base']['mae']/r['aprendiz']['mae'],1)}× menor",False),
      ("Mismos pesos, revueltos (control)",r["revuelto_m"],f"error {fmt(r['revuelto_m']['mae']/r['aprendiz']['mae'],1)}× menor",False),
      ("Pesos cero (sin aprender)",r["constante"],f"error {fmt(r['constante']['mae']/r['aprendiz']['mae'],1)}× menor",False),
    ]
    x,y,w=48,132,864; col=[x,x+430,x+590,x+720]; rh=46; hy=y+4*rh
    rr(ax,x,hy,w,rh,NAVY,r=14,z=2); ax.add_patch(Rectangle((x,hy),w,18,color=NAVY,zorder=2))
    for cx,lab in zip(col,["Alternativa","R² sellado","Error medio","Mejora del vivo"]):
        txt(ax,cx+18,hy+rh/2,lab,12,WHITE,"bold",va="center",z=5)
    for i,(lab,m,imp,hi) in enumerate(rows):
        yy=hy-(i+1)*rh
        rr(ax,x,yy,w,rh,"#FFF1F6" if hi else WHITE,ec="#FBCFE8" if hi else "#DCE6F2",r=10,z=2)
        if hi: rr(ax,x,yy,8,rh,PINK,r=4,z=4)
        txt(ax,col[0]+18,yy+rh/2,lab,13,NAVY,"bold" if hi else "normal",va="center")
        txt(ax,col[1]+18,yy+rh/2,fmt(m["r2"]),15,PINK if hi else MUT,"bold",va="center")
        txt(ax,col[2]+18,yy+rh/2,fmt(m["mae"]),14,NAVY if hi else MUT,"bold" if hi else "normal",va="center")
        txt(ax,col[3]+18,yy+rh/2,imp,12.5,d["accent"] if not hi else MUT,"bold",va="center")
    red=(1-r["aprendiz"]["mae"]/r["base"]["mae"])*100
    rr(ax,48,62,864,52,d["accent"],r=14,z=2)
    txt(ax,480,88,f"Frente a la media estática: {fmt(red,1)}% menos error, sin más bytes y sin reentrenar.",15,WHITE,"bold",ha="center",va="center")
    txt(ax,48,48,"Evidencia del sector: "+" · ".join(f"{a} {c}" for a,_,c,_ in d["evidence"][:3])+" (miniaturas selladas, no promesa sectorial).",9.5,MUT)
    return f
def s7(key,d):
    f,ax=fig(); title,rule,items=d["gate"]; header(ax,d,"PILOTO MEDIBLE","La puerta del piloto:\n"+title.lower(),7)
    # gate visual
    rr(ax,48,112,360,250,NAVY,r=20,z=2)
    for i,c in enumerate(["#EF4444",GOLD,"#22C55E"]): ax.add_patch(Circle((105+i*62,300),24,color=c,zorder=4))
    txt(ax,228,252,"SOLO SI SUPERA\nLA PUERTA",22,WHITE,"bold",ha="center",ls=1.15)
    txt(ax,228,190,wrap(rule,38),12,"#D7E3F2",ha="center")
    arrow(ax,414,237,452,237)
    for i,it in enumerate(items):
        yy=318-i*62; rr(ax,460,yy-48,452,54,WHITE,ec="#DCE6F2",r=14,z=2)
        ax.add_patch(Circle((490,yy-21),14,color=d["accent"],zorder=4)); txt(ax,490,yy-21,"OK",13,WHITE,"bold",ha="center",va="center",z=5)
        txt(ax,518,yy-8,wrap(it,52),12.5,INK,"bold")
    rr(ax,48,52,864,44,"#FFF1F6",ec="#FBCFE8",r=14,z=2)
    txt(ax,480,74,"Si no supera la puerta, no se despliega. Se corrige o se archiva.",14.5,NAVY,"bold",ha="center",va="center")
    return f
def s8(key,d):
    f,ax=fig(); title,cards=d["value"]; header(ax,d,"VALOR",title,8)
    icons=["1","2","3"]
    for i,(t,b) in enumerate(cards):
        x=48+i*296; rr(ax,x,190,272,170,WHITE,ec="#DCE6F2",r=20,z=2)
        ax.add_patch(Circle((x+48,308),30,color=[d["accent"],CYAN,PINK][i],zorder=4)); txt(ax,x+48,308,icons[i],22,WHITE,"bold",ha="center",va="center",z=5)
        txt(ax,x+24,262,t,16,NAVY,"bold"); txt(ax,x+24,232,wrap(b,31),12,MUT)
    rr(ax,48,64,864,104,NAVY,r=18,z=2)
    txt(ax,72,146,"Modelo estático",13,"#B9C7D8","bold"); txt(ax,500,146,"WSPLang vivo",13,"#F9A8D4","bold")
    ax.plot([480,480],[80,154],color="#334155",lw=1.5,zorder=3)
    for i,(a,b) in enumerate([("Foto fija del ayer","Reescribe pesos con cada episodio"),("Cambiar = reentrenar","Cambiar = corrección pequeña y sellada"),("Genérico para todos","Nace para este caso concreto")]):
        yy=122-i*22; txt(ax,72,yy,"· "+a,12,"#D7E3F2",va="center"); txt(ax,500,yy,"· "+b,12,WHITE,"bold",va="center")
    return f
def s9(key,d):
    f,ax=fig(); header(ax,d,"CINCO MESES","Del modelo en miniatura\nal piloto real.",9)
    ax.plot([92,868],[238,238],color="#CBD5E1",lw=5,zorder=2,solid_capstyle="round")
    for i,m in enumerate(d["months"]):
        x=112+i*184; up=i%2==0; y=318 if up else 118
        ax.add_patch(Circle((x,238),27,color=[d["accent"],CYAN,PINK,GOLD,"#22C55E"][i],zorder=5))
        txt(ax,x,238,str(i+1),16,WHITE,"bold",ha="center",va="center",z=6)
        ax.plot([x,x],[238,y+( -42 if up else 62)],color="#94A3B8",lw=2,ls=(0,(3,3)),zorder=3)
        rr(ax,x-84,y,168,76,WHITE,ec="#DCE6F2",r=15,z=4)
        txt(ax,x-68,y+58,f"MES {i+1}",10.5,PINK,"bold"); txt(ax,x-68,y+38,wrap(m,24),10.5,INK)
    txt(ax,480,62,"Demo Day con mejora, coste y límites medidos — no con promesas.",13,NAVY,"bold",ha="center")
    return f
def s10(key,d):
    f,ax=fig(); r=RES[key]; lema,como=d["pilot"]
    ax.add_patch(Rectangle((0,0),960,540,color=NAVY,zorder=0))
    txt(ax,48,506,"PILOTO EN LA WEB · HECHOS, NO PROMESAS",10.5,"#F9A8D4","bold",va="center")
    txt(ax,48,482,f"Pruébalo tú: {lema}",27,WHITE,"bold")
    # browser mock
    rr(ax,48,150,500,292,WHITE,r=18,z=2); rr(ax,48,402,500,40,"#E8EEF6",r=18,z=3); ax.add_patch(Rectangle((48,402),500,20,color="#E8EEF6",zorder=3))
    for i,c in enumerate(["#EF4444",GOLD,"#22C55E"]): ax.add_patch(Circle((72+i*24,422),7,color=c,zorder=5))
    ax.text(150,422,f"fivetechsoft.github.io/weights/libro/piloto-{key}.html",fontsize=10,color=MUT,va="center",zorder=5,url=f"https://fivetechsoft.github.io/weights/libro/piloto-{key}.html")
    ILLUS[key](ax,68,252,300,132)
    weights_chart(ax,380,252,148,132,r["pesos"],d["accent"],"Pesos · 14 B")
    txt(ax,68,240,wrap(como,54),11.5,INK)
    rr(ax,68,164,205,34,d["accent"],r=12,z=4); txt(ax,170,181,"Vivir 20 episodios",12,WHITE,"bold",ha="center",va="center",z=5)
    txt(ax,292,181,"pulsa y mira los pesos",11,MUT,va="center")
    # R2 chart
    rr(ax,572,150,340,292,WHITE,r=18,z=2); txt(ax,592,424,"R² en 120 episodios sellados",14,NAVY,"bold")
    vals=[("Aprendiz",r["aprendiz"]["r2"],d["accent"]),("Revuelto",r["revuelto_m"]["r2"],PINK)]
    lo=min(-1.45,min(v for _,v,_ in vals)); hi=1.08; bx,bw=650,205
    def X(v): return bx+(v-lo)/(hi-lo)*bw
    ax.plot([X(0),X(0)],[205,398],color="#94A3B8",lw=1.5,zorder=3)
    for i,(lab,v,c) in enumerate(vals):
        yy=350-i*82; txt(ax,592,yy+28,lab,12,NAVY,"bold")
        rr(ax,min(X(0),X(v)),yy,abs(X(v)-X(0)),26,c,r=8,z=4)
        if v<0 and X(v)<730: txt(ax,X(0)-8,yy+13,f"{v:.3f}".replace(".",","),14,WHITE,"bold",ha="right",va="center",z=6)
        else: txt(ax,X(v)+(8 if v>=0 else -8),yy+13,f"{v:.3f}".replace(".",","),14,c,"bold",ha="left" if v>=0 else "right",va="center")
    txt(ax,592,218,f"error medio {r['aprendiz']['mae']:.3f}".replace(".",",")+" · mismos 14 bytes revueltos",10.5,MUT)
    txt(ax,592,192,"Datos simulados declarados:\ndemuestra el mecanismo.",10.5,MUT)
    txt(ax,48,126,wrap("Enlace vivo, ya operativo en la web pública: abre el piloto de tu sector y pruébalo. Mejoran cuanto más se usan. Datos simulados declarados; el piloto real se medirá con la misma puerta sellada antes de automatizar nada.",118),10.5,"#D7E3F2",z=7)
    txt(ax,48,72,"Antonio Linares Cañas · FiveTechSoft · WSPLang",12,WHITE,"bold")
    txt(ax,912,72,SLOGAN,14,"#F9A8D4","bold",ha="right")
    footer(ax,d,10,dark=True); return f

SLIDES=[s1,s2,s3,s4,s5,s6,s7,s8,s9,s10]
if __name__=="__main__":
    for key,d in DATA.items():
        path=os.path.join(OUT,f"mision-andalucia-wsplang-{key}.pdf")
        with PdfPages(path, metadata={"Title": f"Misión Andalucía · {d['sector']} · WSPLang", "Author": "Antonio Linares Cañas · FiveTechSoft", "Subject": "Modelos dinámicos WSPLang que mejoran cuanto más se usan, sin entrenamiento costoso", "Keywords": "WSPLang, Misión Andalucía, modelos dinámicos, FiveTechSoft"}) as pdf:
            for fn in SLIDES:
                f=fn(key,d); pdf.savefig(f); plt.close(f)
        print(key,os.path.getsize(path))
