# Lateral Falcon: escritura alineada en pesos rapidos (2026-12-29)

Antonio el 2026-12-29 19:49 CET: «Lanza Falcon como
lateral con puerta, todo con MCP». Falcon (ByteDance Seed,
paper revisado hoy; repo sin codigo ni fichero LICENSE):
reimplementacion propia de la idea, sin copiar codigo ni
texto. Mecanismo: historia comprimida en matriz de pesos
rapidos de tamano fijo, sin KV que crece; novedad escribir
el valor nuevo bajo la clave anterior, phi(k_{t-1}) -> v_t,
separando plasticidad, olvido y repaso. Aqui se prueba en
miniatura si la alineacion temporal gana a la escritura en
el mismo paso phi(k_t) -> v_t, a igual semilla e igual
bytes, en OOD sellado, retencion, dolores y deriva larga,
sin cobrar supervivencia.

Definicion operativa: retenido_ood = acierto sellado
prediciendo el simbolo siguiente en simbolos nunca vividos
como clave; I = (retenido_ood% - control_revuelto%) /
bytes que viajan x 1000. Dolores = errores por 100 pasos
en deriva larga. Supervivencia = porcentaje de bloques de
500 pasos en deriva larga con acierto >= 75%. Retorno y
correccion: si una clausula no cruza, volver al ultimo
positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta
puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado: nada encolado a la
cadena; la cadena elige. Repo weights intacto, sin tocar
roadmap, tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas
server_info y round_status de solo lectura: mcp.
Checkpoint: results.json. Presupuesto CPU segundos:
10 semillas, determinismo repetido. Parada declarada: no
se ajustan semillas, reglas, parametros ni umbrales tras
ver resultados; veredicto honesto. Riesgos declarados
abajo.

## Mundo nano (declarado antes)

48 simbolos, 4 contextos, permutacion de posiciones por
semilla. Ley temporal: el simbolo siguiente ocupa la
posicion perm[s] + paso_z (mod 48), paso = [2,3,4,5] por
contexto. Clave phi(s,z): vector de 48 dimensiones, bloque
del contexto z con armonicos 1..6 del angulo de posicion
(cos/sin, normalizado), resto cero. Valor v(s): armonicos
1..6 del simbolo, 12 dimensiones. Matriz de pesos rapidos
W de 12x48, cuantizada int8 escala 1/32 al viajar:
576 bytes que viajan, identicos en todos los brazos de
matriz. Decodificacion: simbolo cuyo codigo v es mas
cercano en coseno a W phi(s,z).

Vida fase A: 6000 pasos, simbolos de entrenamiento 36 de
48 (12 retenidos nunca clave), contexto uniforme. En cada
paso el organismo predice el siguiente desde (s,z) antes
de escribir; despues escribe con regla delta
W <- (1-lambda)W + eta (v - W phi) phi^T, eta=0.3,
lambda=0.0005 (plasticidad y olvido declarados; el repaso
es la propia repeticion de la vida).

## Brazos (igual semilla, igual bytes)

- falcon_alineado: escribe phi(k_{t-1}) -> v_t, es decir
  clave del simbolo actual y valor del simbolo siguiente
  cuando este llega. Leer con phi(s,z) devuelve el
  sucesor: la asociacion temporal que el lenguaje pide.
- mismo_paso: escribe phi(k_t) -> v_t, clave y valor del
  mismo simbolo (autoasociacion). Misma matriz, mismos
  bytes, misma vida, misma semilla.
- control_revuelto: falcon con coordenadas de phi
  permutadas fijas, mismos bytes.
- constante: predice siempre el sucesor mas frecuente de
  la vida.
- tabla: memoriza parejas (s,z)->siguiente vividas;
  en lo nunca vivido responde constante. Bytes de tabla
  contados aparte, no viaja como matriz.

Sellado fase A: retenido_ood sobre los 12 simbolos
retenidos x 4 contextos, con W cuantizada; retencion
sobre simbolos de entrenamiento x 4 contextos.
Fase B deriva de ley: 6000 pasos mas, paso del contexto 3
cambia de 5 a 9, resto igual; sellado retencion en
contextos 0-2 y adaptacion en contexto 3, simbolos
entrenamiento y retenidos.
Fase C deriva larga: 20000 pasos, cada 5000 el paso de
todos los contextos aumenta en 1 (mod 48); dolores y
supervivencia en linea durante la fase, y sonda sellada
final con W cuantizada. metrica_secundaria: rechazo fuera
de mundo (simbolo o contexto invalido rechazado por la
interfaz); umbral de metrica secundaria declarado en la
clausula 5 de la puerta. umbral_numerico en cada clausula
de la puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. falcon retenido_ood fase A >= 90% y >= mismo_paso
   retenido_ood + 30 puntos.
2. falcon retencion fase B contextos 0-2 >= 90% y
   adaptacion contexto 3 (entrenamiento y retenidos)
   >= 85%.
3. falcon dolores deriva larga <= 10 por 100 pasos y
   supervivencia >= 90%, y supervivencia falcon >=
   supervivencia mismo_paso (gana sin cobrar
   supervivencia).
4. control_revuelto y constante <= 65% en retenido_ood;
   I > 0.
5. rechazo fuera de mundo >= 95%.
PARCIAL si falcon cruza la clausula 1 pero no alguna de
2-4. NEGATIVO en otro caso. Determinismo repetido cifras
identicas salvo cpu_seconds. Veredicto honesto
(veredicto). Riesgos: mundo miniatura donde la ley es
adyacencia temporal, el terreno natural de la alineacion;
mismo_paso es autoasociacion y ganaria en recuerdo
cue->valor del mismo paso, tarea secundaria no medida
aqui como puerta; armonicos y familia declarados, forma
dada y valores por semilla; no es Falcon completo ni
lenguaje abierto; el estado fijo puede interferir en
recuerdo exacto, no medido en esta puerta.
