# Lateral elaboración en la semilla (2026-12-26), puerta declarada antes de medir

Orden de Antonio 2026-12-26: «Ok, adelante con las tres». Pieza: juntar
los ingredientes — llevar la elaboración simbólica dentro del organismo
de la semilla, con la puerta de la cadena como no-regresión. Fuera de
la cadena, sin tocar la cadena ni la ronda 187, sin commit ni push,
nada encolado, repo intacto: se lee el código del repo y de round186
sin modificarlo, todo el trabajo en este scratch. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con validate_plan
kind='lateral' antes de medir; propuesta de mejora en MCP-PROPUESTA.md
si el uso revela algo. Checkpoint: ckpt.json por bloques de semillas y
results.json al cerrar. Parada declarada: ningún parámetro de la capa
(umbral de veto 0,75, hambre máxima 0,90, transición 0,02, tope de
cuentas 40) se ajusta tras ver resultados; incidentes se declaran.

## Pregunta

¿La elaboración simbólica (códigos descubiertos viviendo + anotar la
duda con inferencia fuerte + contexto observable) paga DENTRO del
mundo de la semilla/cadena —hereda en bytes, sobrevive a la deriva
larga, baja dolores sin cobrar supervivencia— o solo paga en mundos de
alias diseñados para ella? Medido hoy fuera: símbolo elaborado 99,8%
113 B; contexto rescata polisemia 96,4%/85,6%; anotar la duda rescata
ambigüedad invisible a igual vida; escalera nivel 2 99,8% 185 B.
Cuello de la cadena (153-186): deriva larga 350-650 heredero 80,0%,
68,23 comidas, 9,92 dolores; fresh 88,3%, 75,63, 10,25 (ronda 186);
nivel 5 91,08. Bajar dolores sin cobrar supervivencia es el cuello.

## Base reproducida

Organismo candidato de la ronda 186
(HeirRepeatHurtBonusBitIdentityStoreOrganism), protocolo de su demo:
entrenamiento mixto 2/bayas/3/bayas/4/5, epsilon 0,1, 1000 latidos por
mundo; heredero de bytes y fresh epsilon 0,02, 1000 latidos, mundos
con semilla 86000+seed (niveles 50000+nivel*1000+seed), 60 semillas.
Las cifras base por semilla se toman del checkpoint de la ronda 186
(round186/ckpt186.json, brazo candidato/fresh) y se verifica la
reproducción cifra a cifra rerunando base heredero en bayas y deriva
larga en las 60 semillas (brazo pieza apagada): si no reproduce, se
declara la desviación antes de interpretar al candidato y la
comparación pasa a ser contra la base rerunada en esos mundos.
Entrenamiento del candidato idéntico al base por construcción: la capa
no entra entrenando (como las piezas de evaluación de la cadena); la
elaboración nace de las cuentas heredadas que ya viajan en bytes y
aprende viviendo en cada mundo de evaluación; el fresh elabora desde
cero en su vida. Esto se declara como límite: no se mide elaboración
durante el entrenamiento.

## Candidato: capa de elaboración sobre el organismo base

Envoltura en scratch, sin tocar clases del repo. Contexto observable:
celda (lado sentido x clase sentida), 4 celdas, solo sin peligro
sentido. Dos códigos latentes (regímenes) z=0,1; cada celda guarda
cuentas suaves [comidas, dolores] por código. Heredero: código 0 nace
de las cuentas de lado heredadas (own_side_counts, que ya viajan en
bytes), código 1 uniforme [2,2] por celda, posterior inicial
[0,9; 0,1]. Fresh: ambos códigos uniformes [1,1], posterior [0,9;0,1]
rompe la simetría. Anotar la duda: posterior sobre el código vigente,
actualizado por verosimilitud en cada desenlace decisivo (comer o
doler al moverse hacia lo sentido sin peligro), transición 0,02 por
desenlace decisivo hacia el otro código, cuentas actualizadas con
responsabilidad suave (no veredicto duro), tope 40 por celda y código
reescalando (olvido). Predicción p(dolor|celda) = suma_z posterior_z *
(dolores+1)/(comidas+dolores+2). Acción: si la acción base es hacia lo
sentido, sin peligro, p(dolor) >= 0,75 y hambre <= 0,90, la capa veta
y el organismo se mueve al lado contrario (rodear); dosis de vetos
contada. Estructura de arquitectura dada, declarada: hay dos códigos
latentes y la forma factorizada celda x código; no se da la ley, ni
qué clase envenena por qué lado, ni que la ley derive, ni cuándo. No
es trampa en el sentido de Antonio porque los códigos y su contenido
se elaboran de la vida (y de la herencia); sí es sesgo de arquitectura
y se declara como límite. Bytes que viajan: artefacto base + 17 bytes
de capa (16 cuentas capadas a 255 + posterior cuantizado), contados
del artefacto real, máximo 4096.

## Brazos de comparación

- base: organismo 186 heredero y fresh, cifras del checkpoint 186
  verificadas como arriba.
- candidato: base + capa, heredero (8 mundos: bayas, clase x lado,
  ley cambiante, dos veces, deriva vieja, deriva larga, nivel 4,
  nivel 5) y fresh (bayas, deriva vieja, deriva larga).
- pieza apagada: envoltura con la capa apagada, heredero en bayas y
  deriva larga; debe reproducir base cifra a cifra por semilla
  (alive, comidas, dolores exactos en 60/60).
- constante: control constante, p(dolor)=0,9 siempre (veto siempre que
  la base va hacia lo sentido, con el mismo tope de hambre), heredero
  en deriva larga y nivel 5; no debe cruzar la cláusula cuello.
- revuelto: control revuelto/shuffled, celdas permutadas
  (lado,clase)->(clase,lado) en predicción y actualización, heredero en
  deriva larga y nivel 5; no debe cruzar la cláusula cuello.
- ablación sin inferencia fuerte: un solo código, cuentas suaves con
  el mismo tope, mismo veto; heredero en deriva vieja y larga. Separa
  anotar la duda de meras cuentas recientes.
- ablación sin contexto: celdas solo por clase (2), dos códigos, mismo
  veto; heredero en deriva vieja y larga. Separa el contexto.
- Held-out OOD en este mundo: los mundos de evaluación con semilla
  86000+seed nunca vividos en entrenamiento, como en la cadena.

## Puerta (declarada antes de medir, no se mueve)

Subconjunto exacto de la puerta entera que se mide: bayas, herencia
(valor200), clase x lado, ley cambiante, dos veces, deriva vieja,
deriva larga, niveles 4 y 5, bytes. No se miden: puerta de la 77,
invertido, side_flip, fresh en clase x lado/cambiante/dos veces/
niveles; por eso no se llama puerta entera completa. Umbral numérico
principal, cláusula cuello (deriva larga, heredero y fresh):
1. Dolores candidato <= dolores base - 1,0 en heredero y en fresh
   (9,92 -> <=8,92; 10,25 -> <=9,25), métrica secundaria con umbral:
   comidas candidato >= comidas base - 2,0 en ambos brazos.
2. Supervivencia deriva larga candidato >= base en heredero (80,0%) y
   fresh (88,3%): bajar dolores sin cobrar supervivencia.
No-regresión en el resto del subconjunto medido:
3. Cada mundo heredero (bayas, clase x lado, cambiante, dos veces,
   deriva vieja): supervivencia >= base - 3,3 puntos, comidas >=
   base - 3,0, dolores <= base + 1,0. Deriva vieja fresh igual.
4. Nivel 5 comidas >= 90 y >= base - 0,5 (91,08); nivel 4 >= 100.
5. Herencia: valor200 heredero candidato >= valor200 fresh candidato
   y >= valor200 heredero base - 1,0 (22,93); bayas heredero
   supervivencia >= 98,3%.
6. Bytes artefacto candidato <= 4096 en las 60 semillas.
7. Controles: pieza apagada = base cifra a cifra 60/60 en bayas y
   deriva larga; constante y revuelto no cumplen a la vez dolores
   <= base - 1,0 y supervivencia >= base en deriva larga heredero.
POSITIVO si todo. PARCIAL si la cláusula cuello se cumple a medias
(dolores bajan >= 0,5 en ambos brazos sin cobrar supervivencia, o
cláusula 1 entera en un solo brazo) y no hay regresión mayor que el
doble de los márgenes en ninguna cláusula 3-6. NEGATIVO en otro caso.
Veredicto honesto según la puerta literal. Riesgos: la capa puede
vetar de más y cobrar comidas/supervivencia rodeando; en niveles 4/5
el segundo hueco sentido no es clase y el veto puede interferir; dos
códigos pueden no bastar o colapsar a uno; el heredero nace con
cuentas del mundo viejo y el código 1 uniforme puede tardar en
elaborarse; la dosis de vetos puede ser cero si p(dolor) nunca llega
a 0,75 (eso también es resultado y se declara con la dosis).

## Límites declarados de antemano

No demuestra lenguaje ni escala; mide si la elaboración paga en el
mundo de la cadena con su protocolo. La capa no entra entrenando.
Siguiente pieza se propone sin encolar nada en la cadena; si paga, se
dice exactamente qué entraría cuando la cadena elija. Presupuesto CPU
declarado: objetivo < 30 min de reloj con Pool(4), checkpoint por
bloques de 5 semillas.

## Enmienda declarada antes de medir la puerta (humo de cordura)

Humo de cordura con semilla 999, fuera de la puerta y sin mirar cifras
de la puerta: la dosis de vetos del heredero en deriva era enorme
(264) y las comidas se desplomaban frente a pieza apagada en esa
semilla, porque con p(dolor) alta en ambas celdas el veto oscila en el
sitio. Enmienda de mecanismo, no de puerta: vetar solo si el otro lado
de la misma clase se predice más seguro por margen >= 0,30
(p(dolor|celda) - p(dolor|celda opuesta) >= 0,30), además de
p(dolor) >= 0,75 y hambre <= 0,90. Rodear solo paga si el otro lado es
seguro; si ambos lados duelen, decide la base. Excepciones declaradas:
constante veta siempre (control) y sin_contexto veta solo por p(dolor)
(no tiene lado opuesto; su modo de fallo es parte de la ablación).
Puerta, brazos, mundos y umbrales sin cambio. Plan revalidado con el
MCP tras la enmienda antes de medir.

Segunda enmienda de mecanismo, también antes de medir la puerta y por
el mismo humo semilla 999: con veto solo sobre la acción base hacia lo
sentido, la dosis del candidato fue 0 en todos los mundos de esa
semilla — el bonus de la base ya evita ir hacia la celda que la capa
predice venenosa, el veto es redundante. La capa pasa a forzar el rodeo:
si sin peligro, p(dolor|celda) >= 0,75, margen >= 0,30 frente al lado
opuesto y hambre <= 0,90, la acción es alejarse rodeando sea cual sea
la acción base (también si la base espera u oscila). Constante fuerza
siempre alejarse; sin_contexto fuerza solo por p(dolor). Dosis contada
igual. Puerta, brazos, mundos y umbrales sin cambio; revalidado MCP.

Tercera enmienda de mecanismo, antes de medir la puerta, mismo humo
semilla 999: dosis del candidato 0 también forzando el rodeo. Causa
medida en el humo: las cuentas heredadas extremas (p. ej. 145 dolores
en una celda) hacen p(dolor) alta en ambos lados y el margen nunca se
cumple, y el segundo código uniforme diluye la predicción bajo el
umbral. Enmienda: las cuentas heredadas se reescalan al nacer a total
10 por celda (la herencia orienta, no manda con 145 votos), umbral de
rodeo p(dolor) >= 0,65 y margen >= 0,25. Puerta, brazos, mundos y
umbrales de la puerta sin cambio; revalidado MCP. Si aun así la dosis
es ~0 en la puerta, ese es el resultado y se declara.
