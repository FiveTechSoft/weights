# Lateral solución mundo nuevo (2026-12-27), puerta declarada antes de medir

Orden de Antonio 2026-12-27 14:36 CET: «Lanza agentes que exploren
posibles soluciones». Pieza 2 de 3: cambiar el mundo, no la acción.
Contexto: vetar/escribir/graduar fallaron en la semilla; la elaboración
crea información en mundos alias pero en la semilla repricaba el trueque
dolores/supervivencia, porque las cuentas lado×clase ya habían elaborado
lo que había. Pregunta: ¿el cuello era el mundo (sin información
elaborable que la base no tuviera) o la pieza (la elaboración no sirve
en un organismo)? Fuera de la cadena, sin_tocar_cadena, ronda 187
intacta, sin_push, sin commit ni push, nada_encolado, repo weights
intacto, sin tocar tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con validate_plan
kind='lateral' antes de medir; propuesta en MCP-PROPUESTA.md si el uso
revela algo, sin tocar el servidor. Checkpoint: results.json.

## Mundos (declarados antes de medir)

W1 alias + contexto observable (el mundo nuevo): 48 símbolos concretos,
valor oculto v en Z12 (4 alias por valor, asignación aleatoria por
semilla, desconocida), contexto observable z en {0,1} por encuentro
(«el contexto habla», como C1/C2 donde la escalera aguantó
98,2%/97,4%). Encuentro (x,y,z) -> clase (v(x)+(1+z)·v(y)) mod 12;
ley no dada. Vida: 1200 experiencias sobre el 75% de parejas, z
aleatorio, ruido de resultado 5%. Retenido_ood: 576 parejas nunca
vividas × 2 contextos = 1152 encuentros, evaluación limpia. Azar
1/12 = 8,3%. Supervivencia derivada sobre la corriente retenida en
orden sembrado: energía inicial 20, comida (acierto) +1, dolor
(fallo) -3, muerte si energía <= 0; supervivencia = % de semillas
que terminan vivas. Comidas/dolores por 100 retenido_ood.

W2 sin estructura elaborable (diagnóstico): mismos símbolos, parejas,
vida, ruido y retenido, pero clase = tabla aleatoria sembrada por
(pareja,z), sin ley de alias. Si la elaboración «crea» información
también aquí, hay fuga o trampa; si no, la información la pone el
mundo.

20 semillas, misma corriente de vida para todos los brazos por semilla
y mundo. Experiencias: 1200 para todos. Bytes que viajan <= 4096,
contados del artefacto empaquetado real declarado por brazo.

## Brazos de comparación

- base tabla concreta (base sin elaboración): memoriza (x,y,z) ->
  clase mayoría; nunca vivido -> mayoría global. Bytes: cabecera 16 +
  entradas únicas × 17 bits (6+6+1 clave + 4 clase), redondeo arriba.
- candidato elaboración: agrupa símbolos intercambiables en contexto
  vivido (perfil sobre compañeros (y,z): filas que coinciden >=70%
  en >=3 compañeros, cierre transitivo union-find, sin dar número de
  códigos) + tabla código×código×z por mayoría; descarta la tabla
  concreta. Bytes: cabecera 16 + 48 símbolos × 4 bits + códigos² × 2
  contextos × 4 bits. Estructura dada declarada: sesgo genérico «lo
  intercambiable es lo mismo» y forma factorizada código-pareja×z. No
  se dan ley, coeficientes, alias ni número de valores.
- ablación sin contexto: idéntico candidato pero tabla código×código
  agrupando z (ignora el contexto al predecir); mide qué aporta que
  el contexto hable.
- constante: control constante, clase mayoritaria de la vida.
- revuelto: control_revuelto/shuffled, candidato con clases barajadas
  entre experiencias en W1; debe caer cerca del azar.
- pieza apagada: candidato con elaboración apagada reproduce base
  cifra a cifra en cada mundo y semilla (misma tabla, bytes, accuracy).
- estructura dada: códigos = valores verdaderos + tabla código×código×z
  aprendida de la misma vida; separa elaborar de recibir el símbolo.

## Puerta (declarada antes de medir, no se mueve)

POSITIVO si todo, en media de 20 semillas, umbral_numerico en cada
cláusula:
1. W1 candidato >= 90% retenido_ood y mínimo por semilla >= 80%.
2. W1 candidato >= base + 50 puntos y base <= 25% (la base no cruza
   donde el candidato sí, a igual vida).
3. Supervivencia W1: candidato >= 90% de semillas vivas y base
   <= 10% (la información nueva se convierte en vida, no solo en
   accuracy).
4. Bytes candidato <= 4096 y <= bytes base / 2; metrica secundaria
   con umbral: dolores candidato <= 10/100 en W1.
5. Ablación sin contexto <= candidato - 15 puntos en W1 (el contexto
   observable aporta; sin él la elaboración pierde).
6. W2 diagnóstico: candidato <= 25% y base <= 25% (sin estructura en
   el mundo, la elaboración no inventa información).
7. Controles: constante <= 25% y revuelto <= 25% en W1, pieza
   apagada = base cifra a cifra en ambos mundos y semillas,
   estructura dada >= 90% en W1.
PARCIAL si no POSITIVO pero W1 candidato >= 70% y >= base + 30 puntos
con controles de la cláusula 7 en verde. NEGATIVO en otro caso.
Veredicto honesto según la puerta literal (veredicto); parada
declarada (parada): no se ajustan vida, ruido, umbral 70%, energía,
contextos ni umbrales tras ver resultados; incidentes se declaran.
Presupuesto CPU declarado: segundos, CPU local. Riesgos: el sesgo de
arquitectura encaja con W1 por diseño (eso es lo que se prueba: si el
mundo contiene alias+contexto, la pieza paga; no demuestra lenguaje);
supervivencia derivada de accuracy con energía declarada, no organismo
completo con herencia ni deriva; W2 aleatorio es extremo sin
estructura, la semilla real está entre W1 y W2 (cuentas ya elaboradas).

## Límites declarados de antemano

No demuestra que la cadena gane con esta capa en su mundo actual;
demuestra, si cruza, que el cuello era el mundo: donde hay alias
observables y contexto que habla, la elaboración crea información que
la base no tiene y eso se convierte en supervivencia a igual vida y
menos bytes; donde no hay estructura (W2) no inventa nada. Siguiente
pieza se propone sin encolar nada en la cadena: llevar alias+contexto
al mundo de la semilla (kind con alias observables) con la puerta
entera como no-regresión.
