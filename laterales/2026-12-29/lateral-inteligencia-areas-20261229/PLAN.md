# Lateral inteligencia en areas: aumentar hasta valores muy elevados (2026-12-29)

Antonio el 2026-12-29 08:16 CET: aumenta la inteligencia hasta
valores muy elevados y demostremos que esa inteligencia es real
reflejandolo en frases, sentencias, geometria; en que otras areas
podemos verificar su nivel de inteligencia. Definicion operativa
declarada: **inteligencia I = (retenido_ood% - control_revuelto%)
/ bytes que viajan x 1000**, medida en retenido_ood sellado nunca
vivido. Misma organizacion transplantada a ocho areas con ley
miniatura propia y parametros distintos: frases/sentencias,
geometria, musica/ritmo, codigo, calendario, mapa,
cocina/receta y parentesco. En cada area la escalera sube:
tabla memorizada -> simbolo descubierto -> simbolo+contexto ->
composicion -> herencia tras deriva de nombres -> adaptabilidad
tras cambio de ley -> saturacion. Retorno y correccion: si un
area o escalon no cruza, volver al ultimo positivo, cambiar una
cosa con puerta nueva declarada antes en PLAN-CORRECCION.md y
repetir sin mover esta puerta; veredicto honesto si no cruza.

Fuera de la cadena, sin tocar la cadena, ronda 187 intacta,
sin commit ni push, nada encolado, repo weights intacto, sin
tocar roadmap, tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info y
round_status de solo lectura; friccion que el uso revele se
anota en INFORME.md sin modificar el repo. Checkpoint:
results.json. Presupuesto CPU segundos a minutos: 10 semillas
por area y repeticion de determinismo. Presupuesto de bytes a
igual coste dentro de cada escalon: bytes que viajan contados
con la codificacion declarada, control revuelto con los mismos
bytes. Parada declarada: no se ajustan semillas, vida, ruido,
bytes ni umbrales tras ver resultados; si no cruza, veredicto
honesto negativo o parcial segun la puerta.

## Mundos y brazos declarados

Cada area: simbolos con alias (nombres barajados, el aprendiz no
sabe el valor), contextos z, ley no dada en valores:
clase = (v[x] + k[z]*v[y]) mod m, ruido 2% en la vida. La
familia de forma y los multiplicadores de contexto k[z] se dan
como gramatica del area; los valores v se descubren por descenso
por coordenadas con 3 reinicios sobre las ecuaciones vividas,
sin backprop y sin saber la respuesta. Vida nivel 1: 2400
experiencias, parejas retenido_ood 25% apartadas antes de vivir.
Areas y parametros (m, alias, contextos, k):
frases (12,4,4,[1,2,3,4]) sujeto+tiempo*verbo -> terminacion;
geometria (12,3,3,[1,5,7]) vertice+giro*paso en 12-gono;
musica (12,3,4,[1,7,5,11]) nota+modo*intervalo -> clase tonal;
codigo (10,4,3,[1,3,7]) a+operador*b mod 10 -> salida;
calendario (12,3,4,[1,2,5,7]) mes+paso*salto -> mes;
mapa (9,4,3,[1,2,4]) avenida+direccion*calle -> distrito;
cocina (8,4,3,[1,3,5]) base+dosis*especia -> equilibrio;
parentesco (7,5,3,[1,2,4]) persona+vinculo*pariente -> relacion.
Azar por area: 100/m %. Control constante: clase de reserva.
Control revuelto por escalon: mismo artefacto con codigos o
tabla permutados, mismos bytes. Rechazo fuera de mundo: simbolo
o contexto fuera de vocabulario se rechaza.
metrica_secundaria: dolores por 100 y supervivencia energia
20/+1/-3 sobre retenido del escalon final; umbral
metrica_secundaria reportado: supervivencia >= 90% y
dolores <= 15/100 se anotan sin puerta.

Escalones por area, brazo candidato y control:
0. Tabla memorizada (x,y,z) por mayoria, S*S*Z bytes.
1. Simbolo sin contexto: codigos con forma cod[x]+cod[y],
   bytes = ceil(S*bits/8)+4, bits=ceil(log2(m)).
2. Simbolo+contexto: forma cod[x]+k[z]*cod[y], bytes escalon1+Z.
3. Composicion: escalon 2 + tabla de composicion (c1,c2) ->
   clase2 = (c1+2*c2) mod m aprendida con 600 experiencias,
   bytes escalon2 + ceil(m*m*bits/8). Control sin composicion:
   predecir c1, mismos bytes. Cuadruplas retenido_ood nunca
   vividas, 576 por semilla.
4. Herencia: deriva de nombres, 2/3 de simbolos renombrados por
   permutacion; heredero identifica el codigo de cada nombre
   nuevo con sonda sellada contra un ancla no renombrada
   (ancla,s,z) en todos los contextos repetida 3 veces,
   valores y tabla de composicion congelados, solo cambia el
   mapa nombre->codigo, mismos bytes. Control ciego: mapa viejo
   sin sonda, tarea nivel 2 tras la deriva.
5. Adaptabilidad: la ley de composicion cambia 2->3 tras la
   herencia; candidato elige coeficiente entre 1..m-1 con 24
   etiquetas de validacion y reescribe solo el peldano de
   composicion, con rollback si la validacion empeora, mismos
   bytes. Control sin adaptar: tabla vieja, mismos bytes.
6. Saturacion: artefacto final elaborado con el doble de bytes
   (duplicado); ganancia retenido_ood e I contra el escalon 5.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula, medias de
10 semillas por area salvo rechazo:
1. En al menos 7 de 8 areas: contexto >= 90% retenido_ood,
   control revuelto <= azar+15 puntos, constante <= azar+15,
   I_contexto >= 1000 y tabla <= azar+20.
2. En al menos 7 de 8 areas: composicion >= 90%, sin
   composicion <= 40%, rechazo 100%.
3. En al menos 7 de 8 areas: herencia >= 90%, ciego <= 40%;
   adaptabilidad >= 90%, sin adaptar <= 40%, coeficiente
   exacto en >= 80% de semillas.
4. Saturacion en las 8 areas: ganancia elaborada <= 2 puntos
   y I_elaborada < I_adaptabilidad (techo: la ley misma).
5. Media de areas I_contexto >= 2000 (valor muy elevado frente
   a tabla I aprox 0) y media composicion/herencia/
   adaptabilidad >= 90%.
PARCIAL si clausulas 1 y 2 cumplen en al menos 5 areas.
NEGATIVO en otro caso. Determinismo repetido cifras identicas
salvo cpu_seconds. Veredicto honesto (veredicto). Riesgos:
inteligencia definida por nosotros para mundos miniatura con
ley, no inteligencia general; las ocho areas comparten familia
de forma ciclica con parametros distintos, es portabilidad de
la organizacion, no ocho leyes independientes descubiertas;
cada escalon anade vida o etiquetas declaradas, no es gratis;
forma y multiplicadores dados, valores descubiertos; alias
exactos y clases discretas; cocina/parentesco/frases/mapa son
leyes miniatura, no la practica real de esas areas; extrapolar
a LLM real es hipotesis. Siguiente pieza sin encolar: descubrir
la forma sin familia dada en un area, o meter la escalera en la
semilla larga si la cadena elige.
