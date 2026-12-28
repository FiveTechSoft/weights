# Lateral coste de mirar: chequeo con vida escasa (2026-12-28)

Antonio el 2026-12-28 14:09 CET: siguiente, estrategia
retorno y corrección, todo con nuestro MCP. Último positivo
preservado main 1910455: alarma por silueta + corrección
mínima POSITIVO 4/4, mezcla OOD 99,54%, 56,2 etiquetas
frente a 121,8 siempre_etiquetar, falsa alarma 0,75%,
1240 B. Su límite declarado: las 384 miradas sueltas por
chequeo no contaban; si mirar cuesta vida, no estaba medido.
Esta pieza cobra las miradas: barrido fijo de miradas por
chequeo N en {0, 6, 12, 24, 48, 96, 192, 384}, misma
política por lo demás, para hallar el mínimo que conserva
la corrección. Coste total declarado = miradas + etiquetas
emparejadas, como si cada mirada costara una experiencia.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit ni push, nada_encolado, repo weights
intacto, sin tocar roadmap, tests/test_wsplang_model_fails.py
ni workflows, data/nanowsp_key.npz intacto. MCP real del
repo usado por stdio con validate_plan kind='lateral' antes
de medir, más server_info y round_status de solo lectura;
si el uso revela fricción, se anota propuesta de mejora MCP
sin tocar el repo en esta lateral. Checkpoint: results.json.
Presupuesto CPU segundos: 2000 ensayos por escenario y N,
7 escenarios, 8 valores de N, biblioteca de 58 candidatas
con constantes (la del positivo), repetición del N mínimo
para determinismo.

## Mundo, política y comparadores

Mismo peldaño nivel 4 del positivo: A,B clases 0..11
uniformes independientes, salida mod 12, ruido 5% reemplazo
uniforme, heredada A + 2B. Escenarios: sin cambio,
coeficiente A+3B, intercambio 2A+B, umbral A+2B+6[B>=6]
(invisibles por silueta), producto A+2B+AB, xor
A+2B+(A xor B) fuera de biblioteca, constante 0 (visibles).
Mezcla declarada 70% sin cambio + 5% cada deriva, y cifras
por escenario sin mezclar. retenido_ood: acuerdo exacto con
la ley verdadera sobre las 144 celdas, nunca usado para
calibrar umbrales; azar 1/12 = 8,3%. Presupuesto de bytes a
igual coste: 544 + 58x12 = 1240 B <= 1536 B. Supervivencia
y dolores metrica_secundaria: dolores = 100*(1-OOD mezcla),
supervivencia = fracción mezcla con OOD >= 85%, umbral
metrica_secundaria: dolores <= 15/100 y supervivencia >= 90%.

Política idéntica al positivo salvo N: silueta de N salidas
sueltas, alarma chi-cuadrado frente a uniforme > 24,725
(N=0: nunca alarma, solo sonda). Si alarma: biblioteca 96
etiquetas (48 elegir + 48 validar, aceptar validación
>= 85%; si no, tabla hasta total 600). Si no alarma: sonda
programada de 6 etiquetas con las mismas reglas
quedarse/coeficiente/escalar del positivo. Comparadores:
N=384 reproduce el positivo; siempre_etiquetar del positivo
(121,8 etiquetas, 0 miradas) como referencia de coste;
solo_alarma no se repite porque ya quedó medido que la
sonda es necesaria. Controles: sin cambio (falsa alarma),
uniforme nula a cada N (alarma <= 5% esperado por cuantil),
control_revuelto conceptual: barajar salidas sueltas no
cambia la silueta; rechazo fuera de mundo 100% en 5 prompts.
Métricas por N, escenario y mezcla: miradas, etiquetas
media, coste total miradas+etiquetas, alarma por escenario,
falsa alarma sin cambio, escalada, OOD final, dolores,
supervivencia, rechazo, bytes.

Regla de selección declarada antes: N mínimo = menor N del
barrido que cumple TODAS las cláusulas 1-3 de la puerta.
Predicción falsable: la sonda de 6 rescata la corrección
aunque la alarma falle, así que el OOD se conserva incluso
con N pequeño; lo que se pierde al bajar N es detección
temprana (producto/xor alarman menos y escalan por sonda,
gastando ~102 en vez de 96) y lo que se gana es coste total.
Si N=0 ya cumpliera todo, la silueta sería decorativa a
este coste y habría que decirlo.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula:
1. Existe N mínimo <= 48 (al menos 8 veces menos miradas
   que 384) con: OOD sin cambio >= 99%, cada deriva
   >= 90%, mezcla OOD >= 98%.
2. En ese N: etiquetas mezcla <= 60, falsa alarma sin
   cambio <= 5%, uniforme nula alarma <= 5%, escalada
   innecesaria sin cambio <= 10%.
3. Coste total mezcla en ese N (miradas + etiquetas)
   <= 120 experiencias por chequeo, frente a 384 + 56,2 =
   440,2 del positivo y 121,8 de siempre_etiquetar sin
   mirar: mirar poco debe salir más barato que no mirar y
   etiquetar siempre.
4. Bytes <= 1536; rechazo fuera de mundo 100%;
   determinismo exacto al repetir el N mínimo salvo
   cpu_seconds; umbral metrica_secundaria: dolores
   <= 15/100 y supervivencia >= 90% en el N mínimo.
PARCIAL si el N mínimo existe pero es 96 o 192, o coste
total <= 200 con corrección conservada y rechazo 100%.
NEGATIVO en otro caso. Veredicto honesto (veredicto).
Parada declarada (parada): no se ajustan umbrales, N del
barrido, sonda, mezcla ni ensayos tras ver resultados; si
PARCIAL/NEGATIVO, retorno y corrección: volver al positivo
384 y corregir UNA cosa (p. ej. miradas secuenciales por
lotes con parada temprana) con puerta nueva declarada
antes, hasta positivo o 3 correcciones.
Riesgos: coste miradas=etiquetas es una convención declarada
(en la semilla mirar y etiquetar pueden costar distinto);
A,B uniformes aproxima nivel 3; biblioteca contiene las
familias por construcción; mezcla 70/5 declarada; cinco
peldaños no son lenguaje; supervivencia derivada del OOD.
Siguiente pieza sin encolar según dónde rompa.
