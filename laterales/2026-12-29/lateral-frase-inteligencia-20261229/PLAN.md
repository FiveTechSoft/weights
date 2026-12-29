# Lateral frase e inteligencia: elaborar la frase, en paralelo en el nano (2026-12-29)

Antonio el 2026-12-29 07:49 CET: escribe una frase y mide su
"inteligencia"; elabórala más de forma que su inteligencia
aumente; en paralelo en el LLM usando nuestro MCP.
Definición operativa declarada, la misma de la escalera:
**I = (retenido_ood% − control_revuelto%) / bytes que viajan
× 1000**, en preguntas selladas nunca usadas para construir
la frase ni el artefacto. Retorno y corrección: si un
peldaño no cruza, volver al último positivo, cambiar una
cosa con puerta nueva declarada antes en PLAN-CORRECCION.md
y repetir sin mover esta puerta.

Fuera de la cadena, sin tocar la cadena, ronda 187 intacta,
sin commit ni push, nada encolado, repo weights intacto, sin
tocar roadmap, tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, más server_info
y round_status de solo lectura. Checkpoint: results.json.
Presupuesto CPU segundos: 10 semillas, determinismo repetido.
Presupuesto de bytes a igual coste: longitud UTF-8 exacta de
cada frase; en el nano,
bytes que viajan con la codificación declarada de la
escalera; control_revuelto con los mismos bytes en ambos
brazos. Parada declarada: no se ajustan semillas, preguntas,
frases ni umbrales tras ver resultados; veredicto honesto.

## Mundo, brazos y peldaños declarados

Mundo con ley, el de la escalera: 48 símbolos s0..s47 con
valor v en Z12 (4 alias por valor, nombres barajados por
semilla), contexto z=0..3, clase = (v[x] + (1+z)·v[y]) mod 12,
azar 8,33%. Nivel 2: clase2 = (c1 + 2·c2) mod 12 sobre dos
parejas. Preguntas selladas retenido_ood: 2304 parejas
(x,y,z) retenidas × 4 contextos y 2000 cuádruplas por
semilla, generadas aparte y
nunca mostradas al construir frase o artefacto (parejas
retenidas apartadas de la vida, como en la escalera).
Control
constante: clase de reserva. Control_revuelto: en la frase,
dígitos de los valores permutados (mismos bytes); en el
nano, códigos permutados (mismos bytes). Rechazo fuera de
mundo: símbolo o contexto fuera de vocabulario se rechaza.
metrica_secundaria: bytes por punto OOD sobre el azar;
umbral de metrica secundaria declarado: se reporta, sin
puerta.

Brazo frase: un lector determinista declarado lee SOLO el
texto de la frase (extrae valores y reglas por patrones
literales); sin valores o sin regla, responde constante.
Peldaños, cada uno añade una relación que implica:
F0 simple: "Dos símbolos y un contexto dan una clase."
F1 datos sin relación: F0 + lista de valores v de s0..s47.
F2 relación sin contexto: F1 + "clase=(v[x]+v[y]) mod 12".
F3 relación con contexto: F2 corregida a
   "clase=(v[x]+(1+z)v[y]) mod 12".
F4 composición: F3 + "clase2=(c1+2c2) mod 12".
F5 elaborada redundante: F4 repetida con adorno, ~2× bytes.
Contraejemplo: frase elaborada y florida de bytes >= F3,
sin valores ni ley (poesía sobre símbolos y clases).
Las frases exactas de la semilla 0 van al INFORME.md.

Brazo nano en paralelo, misma escalera y misma I:
N0 tabla memorizada 4608 B; N1 símbolo sin contexto 28 B;
N2 símbolo+contexto 32 B; N3 +composición 104 B. Vida
2400 experiencias ruido 2%, códigos por descenso por
coordenadas sin backprop, composición aprendida con 600,
como en lateral-escalera-inteligencia-20261229.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias
de 10 semillas salvo rechazo:
1. F0 y F1 retenido_ood nivel1 <= 25% (datos sin relación
   no deducen); F2 >= 25% y >= F1 + 15 puntos.
2. F3 nivel1 >= 90% y >= F2 + 30 puntos; control_revuelto
   de F3 <= 25%; constante <= 25%; I_F3 > I_F2 > I_F1.
3. F3 nivel2 <= 25%; F4 nivel2 >= 90%; rechazo 100%.
4. Contraejemplo elaborado sin ley <= 25% con bytes >= F3.
5. F5 ganancia sobre F4 <= 2 puntos y I_F5 < I_F4
   (elaborar sin relación nueva resta).
6. Paralelo nano: N0 <= 25%, N2 >= 90%, N3 nivel2 >= 90%,
   y el orden de I coincide en signo con la frase
   (I_N2 > I_N1 y I_N0 el menor).
PARCIAL si cláusulas 1, 2 y 4 cumplen. NEGATIVO en otro
caso. Determinismo repetido cifras idénticas salvo
cpu_seconds. Veredicto honesto (veredicto). Riesgos:
inteligencia definida por nosotros para este mundo con ley,
no inteligencia de una frase en general; el lector conoce
el formato de extracción (forma dada); la frase F3 contiene
la ley escrita por nosotros, no descubierta por la frase;
el nano sí descubre valores desde vida; extrapolar a LLM
real o a lenguaje natural es hipótesis. Siguiente pieza
sin encolar: frase que el propio nano elabora y se juzga
sellada, si la cadena elige.
