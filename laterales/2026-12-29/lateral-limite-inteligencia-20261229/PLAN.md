# Lateral límite de inteligencia: ¿cuánto más, hay límite? (2026-12-29)

Antonio el 2026-12-29 07:42 CET: busca y verifica cuánto más
inteligente podemos hacer a un LLM, si hay límite, si la
organización simbólica es la medida de la inteligencia y si las
formas geométricas más elaboradas encierran mayor inteligencia.
Definición operativa heredada de la lateral anterior, declarada:
**inteligencia I = (retenido_ood% − azar%) / bytes que viajan
× 1000**. Preguntas a medir, no a opinar: curva organización
contra OOD/byte, forma elaborada contra simple con la misma
información, saturación (vida y bytes), contraejemplo de forma
elaborada sin ley detrás, y símbolo descubierto contra dado
(valores y forma).

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit ni push, nada_encolado, repo weights
intacto, sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con validate_plan
kind='lateral' antes de medir, más server_info y round_status de
solo lectura; fricción que el uso revele se anota en INFORME.md
sin modificar el repo. Checkpoint: results.json. Presupuesto CPU
segundos a minutos: 10 semillas y repetición de determinismo.
Retorno y corrección: si negativo, volver al último positivo,
cambiar una cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md, repetir sin mover esta puerta.

## Mundo y brazos declarados

Mundo nivel 1 de la lateral anterior: 48 símbolos (12 valores ×
4 alias, nombres barajados), 4 contextos z=0..3, ley no dada al
artefacto: clase = (v[x] + (1+z)·v[y]) mod 12, ruido 2% en la
vida. Vida base 2400 experiencias, parejas retenido_ood 25%
apartadas antes de vivir, azar 8,33%. Códigos descubiertos por
descenso por coordenadas con 3 reinicios sobre las ecuaciones
vividas, sin backprop y sin saber la respuesta; se elige el
reinicio con menor error en vida. Bytes que viajan contados con
la codificación declarada en cada brazo, a igual coste de vida.
Presupuesto de bytes a igual coste en todos los brazos: bytes
que viajan contados con la codificación declarada.

1. Curva de organización (precisión del código): códigos
   descubiertos guardados con b bits por símbolo, b = 2, 3, 4, 8
   (2 bits: valor//4, 3 grupos; 3 bits: valor//2, 6 grupos;
   4 bits: exacto; 8 bits: exacto con redundancia). Predicción
   por mayoría aprendida en vida sobre (código grueso x, código
   grueso y, z). Bytes: 48·b/8 + 8 de forma. Más bits = forma
   más elaborada con la misma información tras 4 bits.
2. Simple contra elaborada, misma información: simple = símbolo
   4 bits, 32 B. Elaborada = códigos 8 bits (48 B) + tabla de
   composición nivel 2 (72 B) + duplicado de fase (40 B) = 168 B,
   predice nivel 1 igual que el simple. Control barajado
   (control_revuelto): simple con códigos permutados, 32 B.
   Constante: clase de reserva, 1 B.
3. Contraejemplo sin ley: mismo mundo pero clase = tabla
   aleatoria por (x,y,z), sin factorización posible. Mismos
   brazos símbolo elaborado (descenso idéntico) y tabla
   memorizada (4608 B). Si la forma elaborada encerrara
   inteligencia por sí sola, deduciría aquí también.
4. Descubierto contra dado: dado = códigos verdaderos, 32 B
   (techo). Descubierto valores = brazo simple (forma dada).
   Forma descubierta: buscar entre 9 formas candidatas
   (a·v[x] + (c+d·z)·v[y]) mod 12 con a en {1,2,5}, c en
   {0,1}, d en {0,1,2} recortado a 9 combinaciones declaradas en
   el código, ajustar códigos por forma y elegir por error en
   vida; bytes 32 B + 1 B de índice de forma. Se anota cuántas
   semillas eligen la forma verdadera (a=1, c=1, d=1).
5. Saturación de vida: símbolo simple con vida 300, 600, 1200,
   2400, 4800, 9600; curva OOD contra vida.
6. Dibujo contraejemplo: roseta con ley (receta 8 B, de la
   lateral anterior) contra 36 puntos aleatorios sin ley con la
   misma receta elaborada ajustada por mínimos cuadrados a la
   mitad; error de deducción de la otra mitad en mm.
Rechazo fuera de mundo: símbolo o contexto fuera de vocabulario
se rechaza, cero alucinación exigido. metrica_secundaria:
dolores por 100 y supervivencia energía 20/+1/−3 sobre retenido
del brazo simple, derivada, no puerta; umbral metrica_secundaria
reportado: supervivencia >= 90% y dolores <= 15/100 se anotan
sin puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias de
10 semillas salvo dibujo y rechazo:
1. Curva: OOD 2 bits < OOD 3 bits < OOD 4 bits; OOD 4 bits
   >= 90%; ganancia 8 bits sobre 4 bits <= 1 punto (saturación
   de bytes); I máxima en b <= 4.
2. Elaborada: |OOD elaborada − OOD simple| <= 2 puntos y
   I_simple >= 3 × I_elaborada; barajado <= 25%; constante
   <= 25%; rechazo 100%.
3. Sin ley: símbolo elaborado retenido_ood <= 25% y tabla
   <= 25% (la forma sin ley no deduce).
4. Dado >= 99%; descubierto valores >= 90%; forma descubierta
   >= 85% y forma verdadera elegida en >= 80% de semillas.
5. Vida: ganancia OOD de 4800 a 9600 <= 2 puntos y OOD 9600
   >= 95% (saturación de vida cerca del techo).
6. Dibujo: receta con ley error <= 1 mm; misma receta sin ley
   error >= 20 mm.
PARCIAL si cláusulas 1, 2, 3 y 6 cumplen y simple >= 70%.
NEGATIVO en otro caso. Parada declarada (parada): no se ajustan
semillas, vida, ruido, bytes ni umbrales tras ver resultados;
determinismo repetido cifras idénticas salvo cpu_seconds.
Veredicto honesto (veredicto). Riesgos: inteligencia definida
por nosotros para este mundo con ley, no inteligencia general;
forma candidata dentro de familia pequeña en el brazo 4; alias
exactos y clases discretas; el límite medido es el de este
mundo (techo = ley misma), extrapolar a LLM real es hipótesis.
Siguiente pieza sin encolar: descubrir forma fuera de familia, o
puntuar I en artefacto real con sonda de conducta.
