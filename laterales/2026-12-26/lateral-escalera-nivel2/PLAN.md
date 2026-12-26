# Lateral escalera nivel 2 (2026-12-26), puerta declarada antes de medir

Orden de Antonio 2026-12-26: «Pues sigue, no te detengas, lanza agentes,
pero yo creo que estamos cerca y creo que ya casi tenemos todos los
ingredientes para conseguirlo». Pieza: la ESCALERA, códigos de códigos,
segundo nivel de elaboración. Fuera de la cadena, sin tocar la cadena ni
la ronda 187, sin commit ni push, nada encolado, repo intacto. MCP real
del repo (engine/wsplang_mcp_server.py) usado por stdio con validate_plan
kind='lateral' antes de medir; propuesta de mejora en MCP-PROPUESTA.md si
el uso revela algo. Checkpoint: results.json.

Hereda: nivel 1 POSITIVO 9/9 (48 símbolos, valor oculto Z12, 4 alias
exactos, clase suma mod 12 sin dar la ley, 1200 experiencias ruido 5%,
held-out 576 parejas nunca vividas, 20 semillas; tabla 7,7% 1740 B,
relación 70,1%, símbolo aprendido 99,8% mín 98,1% 113 B, estructura dada
99,9% 112 B) y alias parciales PARCIAL (contexto observable rescata,
ambigüedad invisible colapsa).

## Pregunta

¿Se puede subir el segundo peldaño? Mundo donde la ley compone sobre lo
elaborado en el nivel 1: el organismo elabora nivel 1 viviendo (sin ley,
sin alias, sin número de códigos) y luego elabora nivel 2 sobre lo
elaborado, tirando la tabla del nivel anterior. ¿Comprime cada peldaño y
generaliza a combinaciones de nivel 2 nunca vividas?

## Mundo (solo en scratch)

48 símbolos superficiales, valor oculto v en Z12 (4 alias por valor,
aleatorio por semilla, desconocido para el aprendiz). Leyes no dadas:
nivel 1, pareja (x,y) -> a = (v(x)+v(y)) mod 12; nivel 2, pareja de
parejas ((x,y),(u,w)) -> clase (a + 2*b) mod 12 con a la clase de nivel 1
de la primera pareja y b la de la segunda. Vida única en dos fases,
idéntica corriente para todos los brazos por semilla: fase 1, 1200
experiencias de parejas muestreadas solo del 75% de parejas de
entrenamiento (1728 de 2304), ruido de resultado 5%; fase 2, 1200
experiencias de parejas de parejas con componentes muestreados solo de
las parejas de entrenamiento, ruido 5%. Held-out retenido OOD de nivel 2:
2000 cuádruplas nunca vividas en fase 2, componentes muestreados de las
2304 parejas (incluidas las 576 nunca vividas en fase 1), evaluación
limpia sin ruido. Held-out de nivel 1 como no-regresión: las 576 parejas
nunca vividas, evaluación limpia. 20 semillas. Azar 1/12 = 8,3%.
Presupuesto de bytes que viaja: máximo 4096 bytes, contados desde el
artefacto real empaquetado (bits por campo declarados por brazo +
cabecera 16 bytes). Coste en experiencias: 2400 para todos los brazos;
CPU solo como referencia. Comidas/dolores por 100 encuentros held-out:
acierto = comida, fallo = dolor.

## Brazos de comparación

- A tabla concreta de nivel 2 (base): memoriza cuádrupla -> clase por
  mayoría de fase 2; cuádrupla nunca vivida -> clase mayoritaria global
  de fase 2. Artefacto: entradas únicas vividas, (4 símbolos x 6 bits +
  clase 4 bits) por entrada + cabecera.
- B un nivel plano (ablación: quitar nivel 2): elabora códigos de nivel 1
  igual que C (agrupar intercambiables en fase 1, filas >=70% en >=3
  compañeros, cierre transitivo, número de códigos no dado) pero intenta
  abarcar todo con una tabla plana código x código x código x código ->
  clase aprendida de fase 2; clave nunca vivida -> mayoría global.
  Artefacto: código por símbolo (4 bits x48) + entradas únicas de la
  tabla plana (4 códigos x 4 bits + clase 4 bits) + cabecera.
- C escalera dos niveles elaborados viviendo: nivel 1 como B (códigos
  descubiertos + tabla código x código -> clase de nivel 1 aprendida de
  fase 1, tabla concreta descartada); nivel 2: cada pareja se reduce a su
  clase elaborada de nivel 1 (predicha por la tabla de códigos) y se
  aprende tabla clase x clase -> clase final de fase 2. Artefacto: código
  por símbolo (4 bits x48) + tabla de códigos (n_codigos^2 x 4 bits) +
  tabla de nivel 2 (12x12 x 4 bits, clases observadas) + cabecera.
  Estructura mínima dada, declarada: sesgo «lo intercambiable en contexto
  es lo mismo», forma factorizada código-pareja y forma factorizada
  clase-de-pareja x clase-de-pareja en nivel 2. No se da la ley, ni Z12,
  ni el número de valores/códigos, ni los alias, ni los coeficientes.
  No es trampa en el sentido de Antonio porque códigos y tablas se
  descubren de la experiencia; sí es sesgo de arquitectura, declarado.
- D estructura dada dos niveles (techo, control tipo fase 8): códigos =
  valores verdaderos v(s) dados, tablas de nivel 1 y nivel 2 aprendidas
  de la misma vida. Separa elaborar de recibir la estructura.
- E sin nivel 1 (ablación: quitar nivel 1): tabla concreta de fase 1
  pareja -> clase (memorizada) como reductor, sin agrupar símbolos, +
  tabla clase x clase de fase 2; pareja componente nunca vivida en fase 1
  -> clase mayoritaria de fase 1. Artefacto: entradas únicas fase 1
  (2x6+4 bits) + tabla nivel 2 + cabecera.
- constante: control constante, siempre la clase mayoritaria de fase 2.
- revuelto: control revuelto/shuffled, brazo C con las clases de ambas
  fases barajadas entre experiencias (estructura destruida, mismos
  conteos); debe caer cerca del azar.
- pieza apagada: C con la elaboración apagada reproduce A cifra a cifra
  (misma tabla, mismo artefacto, misma accuracy por semilla).

## Puerta (declarada antes de medir, no se mueve)

POSITIVO si todo, en media de 20 semillas:
1. C accuracy held-out OOD nivel 2 >= 90% (umbral numérico principal).
2. C supera a B en >= 30 puntos porcentuales y a A en >= 30 puntos.
3. Bytes que viajan de C <= 4096 y <= 1/4 de los bytes de A; métrica
   secundaria con umbral: bytes de C <= 1/4 de los bytes de B (cada
   peldaño comprime frente a memorizar y frente a un solo nivel).
4. Dolores de C <= 10 por 100 encuentros held-out nivel 2 (secundaria).
5. No-regresión nivel 1: C accuracy held-out nivel 1 >= 90%.
6. Controles: constante <= 25%, revuelto <= 25%, pieza apagada = A
   cifra a cifra en las 20 semillas, estructura dada D >= 90%.
PARCIAL si C >= 70% en nivel 2 y supera a B en >= 20 puntos pero falla
alguna cláusula de POSITIVO. NEGATIVO en otro caso. Veredicto honesto
según la puerta literal; parada declarada: no se ajusta umbral de
agrupación (70%, >=3), ni coeficientes de la ley, ni tamaños, ni ruido
tras ver resultados; incidentes se declaran. Riesgos: alias exactos hacen
el nivel 1 demasiado descubrible (límite ya conocido); la forma
factorizada de nivel 2 encaja exactamente con la ley (sesgo dado, el
experimento mide elaboración y compresión dada esa forma, no descubrir
la forma); B plano puede parecer hombre de paja si se le niega aprender
aritmética, pero esa es la definición de un solo nivel-tabla que se
contrasta, y D marca el techo con la misma forma.

## Límites declarados de antemano

No demuestra lenguaje ni la escalera letra->sílaba->palabra->frase->
intención: dos peldaños en un mundo de alias exactos con forma
factorizada dada. Demuestra, si cruza, que elaborar sobre lo elaborado
comprime y generaliza a combinaciones nunca vividas donde memorizar y un
solo nivel mueren. Siguiente pieza se propone sin encolar nada en la
cadena.
