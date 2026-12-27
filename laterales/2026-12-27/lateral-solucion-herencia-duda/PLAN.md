# Lateral solución herencia con duda anotada (2026-12-27), puerta declarada antes de medir

Orden de Antonio 2026-12-27 14:36 CET: «Lanza agentes que exploren
posibles soluciones» a meter elaboración en el organismo sin cobrar
supervivencia, pieza 1 de 3 en paralelo. Fuera de la cadena, ronda
187 intacta, sin commit ni push, nada encolado, repo intacto en solo
lectura, sin tocar tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto y sin versionar. Todo el trabajo en este
scratch. MCP real del repo (engine/wsplang_mcp_server.py) usado por
stdio con validate_plan kind='lateral' antes de medir; propuesta de
mejora en MCP-PROPUESTA.md si el uso revela algo. Checkpoint:
ckpt.json por bloques de semillas y results.json al cerrar. Parada
declarada: ningún parámetro (q=0,25 de duda al nacer, transición
0,02, tope de cuentas 40, umbrales de las ablaciones
veto/escritura/graduada 0,65/0,85/0,3 y enfriamiento 20) se ajusta
tras ver resultados de la puerta; incidentes se declaran. Veredicto
POSITIVO/PARCIAL/NEGATIVO contra la puerta literal, sin moverla.

## Pregunta e hipótesis

Tres acciones sobre la misma información nueva real (posterior de
secuencia predice el dolor 82,0 % frente a 48,2 % de la celda sin
orden) fallaron hoy: vetar cobra supervivencia (76,7 % frente a
80,0 %), escribir cuentas cobra dolores (9,92 -> 15,13), graduar el
bonus cobra ambas en heredero (75,0 %/11,23). Hipótesis de esta vía:
actuar en la herencia/nacimiento, no en la decisión adulta. El
heredero nace con la duda anotada en sus propias cuentas heredadas:
cada celda lado×clase se mezcla con la celda de clase contraria del
mismo lado según una posterior de régimen declarada q=0,25 (una de
cada cuatro, la ley pudo cambiar entre padre e hijo), es decir
cuenta' = 0,75*cuenta + 0,25*cuenta_clase_contraria, redondeo al
entero. Sin capa en vida, sin tocar la acción adulta, sin bytes
nuevos: la duda viaja escrita en los mismos 8 bytes de cuentas que
ya hereda. La cuota decisiva (comidas-dolores)/(comidas+dolores) nace
encogida hacia cero en proporción a la duda, y las cuentas propias
que viva después la reescriben con la maquinaria de siempre
(incremento y reinicio de época por contradicción). Fresh nace de
cero, sin herencia que dudar: la pieza no entra en fresh y debe
reproducir la base fresh cifra a cifra, declarado de antemano.

Información nueva frente a la base: ninguna en vida; lo nuevo es
dónde actúa el saber del régimen, en el nacimiento y no sobre la
decisión. Se separa información de acción con las ablaciones veto,
escritura y graduada (misma posterior de secuencia de hoy, acciones
adultas ya medidas) y con constante y revuelto (misma duda al nacer,
sin estructura de régimen o con estructura permutada).

## Base reproducida

Organismo candidato ronda 186
(HeirRepeatHurtBonusBitIdentityStoreOrganism), protocolo de su demo:
entrenamiento mixto 2/bayas/3/bayas/4/5, epsilon 0,1, 1000 latidos por
mundo; heredero de bytes y fresh epsilon 0,02, 1000 latidos, mundos
con semilla 86000+seed (nivel 5: 50000+5000+seed), 60 semillas.
Cifras base por semilla del checkpoint de la ronda 186
(round186/ckpt186.json); brazo pieza apagada rerunado en bayas y
deriva larga heredero debe reproducir la base cifra a cifra
(alive/comidas/dolores exactos 60/60), y fresh candidato en deriva
larga debe reproducir la base fresh cifra a cifra 60/60. Cuello:
deriva larga heredero 80,0 % supervivencia, 68,23 comidas, 9,92
dolores; fresh 88,3 %, 75,63, 10,25. Held-out OOD: mundos de
evaluación con semilla 86000+seed nunca vividos en entrenamiento,
como en la cadena. Dosis contada: cuota decisiva media absoluta por
celda al nacer antes y después de anotar la duda, y cuentas medias.

## Candidato y brazos de comparación

Envoltura en scratch sin tocar clases del repo. Contexto observable:
las cuentas heredadas lado×clase en el nacimiento. Estructura dada
declarada: que la duda de régimen se anota mezclando con la clase
contraria del mismo lado y q=0,25; no se da la ley, ni qué clase
envenena por qué lado, ni que derive, ni cuándo. Bytes que viajan:
artefacto base sin bytes nuevos (la duda reescribe los 8 bytes de
cuentas ya heredados), máximo 4096, contados del artefacto real
tras la mezcla.

Brazos:
- base: organismo 186 heredero y fresh, cifras del checkpoint 186.
- candidato: heredero nacido con duda q=0,25 en bayas, deriva
  vieja, deriva larga y nivel 5; fresh en deriva larga (sin
  herencia, debe ser la base cifra a cifra).
- pieza apagada: heredero sin anotar duda, bayas y deriva larga;
  control de reproducción cifra a cifra 60/60.
- constante: control constante, duda sin estructura: cada celda
  heredada se sustituye por [total/2, total/2] (cuota cero, mismo
  total), heredero en deriva larga; no debe cruzar la cláusula
  cuello.
- revuelto: control revuelto/shuffled, mezcla q=0,25 con la celda
  del lado contrario y misma clase (estructura permutada),
  heredero en deriva larga; no debe cruzar la cláusula cuello.
- ablación veto: posterior de secuencia de hoy, acción adulta de
  ayer (forzar rodeo si p(dolor)>=0,65, margen>=0,25 frente al lado
  opuesto, hambre<=0,90), heredero en deriva larga.
- ablación escritura: misma posterior, intercambiar clase dentro de
  lado y partir por la mitad al llegar post_contraria>=0,85,
  enfriamiento 20, heredero en deriva larga.
- ablación graduada: misma posterior, factor 1-0,3*post_contraria
  sobre kind_bit_bonus, heredero en deriva larga.

## Puerta (declarada antes de medir, no se mueve)

Umbral numérico principal, cláusula cuello (deriva larga):
1. Dolores candidato heredero <= dolores base - 1,0 (9,92 -> <=8,92).
   Métrica secundaria con umbral: comidas candidato heredero >=
   comidas base - 2,0 (68,23 -> >=66,23) y supervivencia candidato
   heredero >= base (80,0 %): bajar dolores sin cobrar supervivencia
   ni comidas.
2. Fresh deriva larga: supervivencia >= base (88,3 %), comidas >=
   base - 2,0 (75,63 -> >=73,63), dolores <= base + 1,0 (10,25 ->
   <=11,25), y reproducción cifra a cifra de la base fresh 60/60
   (la pieza no entra sin herencia; si fresh se mueve, es un
   incidente de envoltura, no un efecto).
No-regresión en el subconjunto medido:
3. Bayas y deriva vieja heredero: supervivencia >= base - 3,3 puntos,
   comidas >= base - 3,0, dolores <= base + 1,0. Bayas heredero
   supervivencia >= 98,3 %.
4. Nivel 5 comidas >= 90 y >= base - 0,5 (91,08).
5. Bytes artefacto candidato <= 4096 en las 60 semillas y sin bytes
   nuevos sobre la base.
6. Controles: pieza apagada = base cifra a cifra 60/60 en bayas y
   deriva larga; constante y revuelto no cumplen a la vez dolores
   <= base - 1,0 y supervivencia >= base en deriva larga heredero.
POSITIVO si todo. PARCIAL si la cláusula cuello heredero se cumple a
medias (dolores bajan >= 0,5 sin cobrar supervivencia, o cláusula 1
entera salvo comidas) y no hay regresión mayor que el doble de los
márgenes en ninguna cláusula 2-5. NEGATIVO en otro caso.
Riesgos: encoger la cuota al nacer puede ser solo atenuar el bonus
por otra puerta (constante y revuelto lo vigilan) y cobrar en bayas
o nivel 5 donde la ley heredada era buena; q=0,25 puede ser dosis
demasiado grande o pequeña y no se ajusta tras medir; el reinicio de
época por contradicción puede borrar la duda anotada en la primera
contradicción y dejar la pieza sin efecto (dosis y cuota al nacer
contadas; dosis sin efecto también es resultado).
Presupuesto CPU declarado: objetivo < 30 min de reloj con Pool(4),
checkpoint por bloques de 5 semillas.

## Límites declarados de antemano

Subconjunto de la puerta entera (bayas, deriva vieja, deriva larga,
nivel 5, bytes; no clase×lado, cambiante, dos veces, nivel 4,
herencia valor200), por eso no se llama puerta entera completa. Una
sola forma de duda al nacer (mezcla con clase contraria, q=0,25) sin
ajustar tras ver la puerta. Fresh no recibe pieza por construcción.
No demuestra lenguaje ni escala. Siguiente pieza se propone sin
encolar nada en la cadena; la cadena elige.
