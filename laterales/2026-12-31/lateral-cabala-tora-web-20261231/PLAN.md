# Plan lateral — herramienta cabalística de la Torá en la web (2026-12-31)

Antonio, ante una captura de una herramienta cabalística (círculo
negro y rojo con las 22 letras hebreas alrededor, cuerdas entre
letras y la palabra חמה en un panel): «¿Podemos reproducirlo?»

## Objetivo

Reproducir la herramienta como demo viva de la vista previa:
círculo concéntrico negro/rojo con las 22 letras hebreas en
orden, cuerdas que unen las letras de la palabra elegida en
secuencia (animadas, en marcha al abrir), panel con la palabra,
su guematría, valores por letra y métricas geométricas (longitud
de cuerdas, ángulos, área). Palabras predefinidas de la Torá y
entrada libre en hebreo. Solo título superior, como las demás
demos. Añadida como tarjeta y al carrusel de la portada.

Además, ángulo WSPLang honesto: los pesos son una matriz de
transición entre letras (22×22) que se reescribe en forma
cerrada al «vivir» palabras; predice la siguiente letra. Se ve
aprender: cuanto más se usa, mejor predice. No se afirma ningún
significado cabalístico: es geometría y estadística de letras,
declarado en la página.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, más server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/libro/cabala-tora.html; vista previa privada
  actualizada releyendo la vigente justo antes de escribir:
  se añade solo la página cabala-tora, su tarjeta y su entrada
  de carrusel; hash de las demás páginas intacto.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.
- Sin copiar código ni diseño protegido de terceros: se
  reproduce la idea visible en la captura (letras en círculo,
  cuerdas, panel) con código propio.

## Puerta (declarada antes de medir)

1. Reproducción visual: 22 letras hebreas en orden alrededor
   del círculo, anillos concéntricos negro/rojo, cuerdas entre
   letras consecutivas de la palabra, palabra por defecto חמה
   como en la captura, panel con guematría y métricas.
2. Geometría exacta: guematría de חמה = 53 (ח=8, מ=40, ה=5);
   coordenadas de letras en el círculo unitario; longitudes
   de cuerda por la fórmula 2·sin(Δθ/2), verificadas en node.
3. Aprendizaje sellado: matriz de pesos entrenada viviendo
   palabras de entrenamiento; predicción de siguiente letra
   en palabras selladas nunca vividas supera al control
   revuelto (pesos permutados) en ≥ 10 puntos y a la base
   uniforme. Determinista, semilla fija.
4. Página sin red, solo título superior, animación en marcha
   al abrir, frames sin errores en node con stubs de canvas.
5. Vista previa actualizada: solo se añade cabala-tora
   (página, tarjeta, carrusel), hash de las demás páginas
   intacto, enlace nuevo entregado o límite de subida
   declarado.

## Límites honestos previstos

Reproducción de la idea, no del programa original: no sabemos
sus reglas internas ni afirmamos lectura cabalística alguna.
Corpus pequeño de palabras hebreas escrito a mano, no el texto
completo de la Torá. Sin captura en navegador real en esta VM:
verificación por geometría y node. La web pública no tendrá la
demo hasta aplicar el parche sobre el main vigente.

## Declaraciones MCP

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json, reanudacion desde results.json y la pagina
generada. Presupuesto CPU segundos: 600 maximo.
Parada declarada: no se ajustan semillas ni umbrales tras
ver resultados; si no cruza, parada y veredicto honesto.
Riesgos declarados antes de medir: la vista previa puede
cambiar por laterales en paralelo; la subida del enlace
puede devolver 429.
Metrica secundaria: guematria exacta de la palabra por
defecto, umbral declarado = 53.
Brazos de comparacion declarados a igual coste: aprendiz,
control_revuelto (pesos permutados), constante (paso cero)
y base (pesos cero) para el nucleo de prediccion.
Presupuesto de bytes a igual coste: pesos contados en
float32, mismos bytes en todos los brazos.
Controles declarados: revuelta, apagada (constante cero) y
sin memoria (base estatica). Medida en retenido_ood sellado:
palabras nunca vividas, fuera de distribucion de la vida del
aprendiz. Veredicto POSITIVO solo si cruza toda la puerta;
si no, PARCIAL o NEGATIVO honesto.
