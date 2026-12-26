# Lateral elaboración simbólica (2026-12-26), puerta declarada antes de medir

Orden de Antonio 2026-12-26: «La elaboracion de lo observado hasta el
pensamiento simbolico seria aplicable a wsplang? Las capas del llm de lo
concreto a lo simbolico» y «Anota en el roadmap y lanzalo». Fuera de la
cadena, sin tocar la cadena ni la ronda 187, sin commit ni push, nada
encolado, repo intacto (árbol ocupado por la ronda 187: la nota de roadmap
se deja preparada en scratch como ROADMAP-NOTA.md, no se aplica).
MCP real del repo (engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir; propuesta de mejora en
MCP-PROPUESTA.md si el uso revela algo. Checkpoint: results.json.

## Pregunta

¿Puede el organismo ELABORAR lo observado hasta símbolo sin recibir el
símbolo hecho? Fase 8 cruzó solo con la base que ya contenía la ley;
el bloque looped y el transpilador escriben la ley. Aquí la elaboración
debe aprenderse viviendo, sin trampas: el aprendiz no sabe qué orden
busca ni cuántos símbolos hay; anota lo aprendido.

## Mundo composicional (solo en scratch)

48 símbolos superficiales; cada uno esconde un valor en Z12 (4 alias por
valor, asignación aleatoria por semilla, desconocida para el aprendiz).
Encuentro: pareja (x, y) -> clase (v(x)+v(y)) mod 12. La ley no se da.
Parejas totales 48x48=2304; held-out OOD: 25% de parejas (576) nunca
vividas, elegidas por semilla; vida: 1200 experiencias muestreadas solo
de las parejas restantes, con ruido de resultado 5% en vida (la clase
observada se sustituye por otra al azar con prob. 0,05). Evaluación
held-out limpia (sin ruido) sobre las 576 parejas nunca vividas.
20 semillas. Azar = 1/12 = 8,3%. Presupuesto de bytes que viaja: máximo
4096 bytes para todos los brazos, contados desde el artefacto real
empaquetado (bits por campo declarados abajo + cabecera 16 bytes).
Coste en experiencias: idéntica corriente de vida para todos los brazos
por semilla (1200); se declara también CPU solo como referencia.
Comidas/dolores: en evaluación, acierto = comida, fallo = dolor, por
100 encuentros held-out.

## Brazos de comparación

- A tabla (base actual): guarda lo observado tal cual, pareja -> clase
  por mayoría de lo vivido; pareja nunca vivida -> clase mayoritaria
  global de la vida. Artefacto: entradas únicas vividas, 2 bytes por
  entrada (x 6 bits, y 6 bits, clase 4 bits) + cabecera.
- B2 relación (elaboración capa 1, ablación por capa): misma tabla que
  viaja; para pareja nunca vivida busca un x' cuya fila vivida (clases
  por compañero compartido) coincide con la de x en >=70% de >=3
  compañeros compartidos y que sí vivió con y; copia su clase. Si no
  hay, mayoría global. No crea símbolo: analogía concreta.
- B3 símbolo (elaboración completa concreto->relación->símbolo):
  agrupa símbolos por intercambiabilidad vivida (filas que coinciden
  >=70% en >=3 compañeros compartidos, cierre transitivo); cada grupo
  es un código descubierto (número de códigos no dado); aprende tabla
  código x código -> clase por mayoría de la vida; descarta la tabla
  concreta. Artefacto: código por símbolo (4 bits x48) + tabla de
  códigos (n_codigos^2 x 4 bits) + cabecera. Estructura mínima dada,
  declarada: solo el sesgo genérico «lo intercambiable en contexto es
  lo mismo» y la forma factorizada código-pareja; no se da la ley, ni
  Z12, ni el número de valores, ni qué símbolos son alias. No es
  trampa en el sentido de Antonio porque el orden (los alias y la
  tabla de códigos) se descubre de la experiencia; sí es un sesgo de
  arquitectura, y el límite se declara en el informe.
- constante: control constante, siempre la clase mayoritaria de la vida.
- revuelto: control revuelto/shuffled, mismos brazos B3 pero con las
  clases de la vida barajadas entre experiencias (estructura destruida,
  mismos conteos); debe caer cerca del azar.
- pieza apagada: B3 con la elaboración apagada reproduce A cifra a
  cifra (misma tabla, mismo artefacto, misma accuracy por semilla).
- estructura dada (control tipo fase 8): códigos = valores verdaderos
  v(s) dados, tabla código x código aprendida de la misma vida; separa
  «elaborar» de «recibir el símbolo».

## Puerta (declarada antes de medir, no se mueve)

POSITIVO si todo, en media de 20 semillas:
1. B3 accuracy held-out OOD >= 90% (umbral numérico principal).
2. B3 supera a A en >= 30 puntos porcentuales.
3. Bytes que viajan de B3 <= 4096 y <= bytes de A; métrica secundaria
   con umbral: bytes de B3 <= 1/4 de los bytes de B2 (el símbolo
   comprime frente a la mera relación).
4. Dolores de B3 <= 10 por 100 encuentros held-out (secundaria).
5. Controles: constante <= 25%, revuelto <= 25%, pieza apagada = A
   cifra a cifra en las 20 semillas, estructura dada >= 90%.
PARCIAL si B3 >= 70% y supera a A en >= 20 puntos pero falla alguna
cláusula de POSITIVO. NEGATIVO en otro caso. Veredicto honesto según la
puerta literal; parada declarada: no se ajusta umbral de agrupación
(70%, >=3) ni ruido ni tamaños tras ver resultados; incidentes se
declaran. Riesgos: mundo con alias exactos puede hacer el símbolo
demasiado descubrible (límite, no generaliza a lenguaje); el sesgo de
intercambiabilidad es estructura dada de arquitectura; B2 puede bastar
para accuracy y dejar a B3 solo la compresión (eso también es
resultado: qué aporta cada capa).

## Límites declarados de antemano

No demuestra lenguaje ni escala; demuestra, si cruza, que una capa de
elaboración aprendida viviendo puede crear el símbolo que la tabla no
tiene, en un mundo donde la intercambiabilidad es observable. Siguiente
pieza se propone sin encolar nada en la cadena.
