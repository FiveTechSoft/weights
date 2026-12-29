# Lateral frases y relaciones: relacionar, combinar, deducir (2026-12-29)

Antonio el 2026-12-29 08:09 CET: aplicar el nivel de
organización y relaciones alcanzado a frases, para constatar
su capacidad de relacionar, combinar y deducir. No adornar:
dotar de más relaciones, más verdad, más estructura.
Definición operativa declarada, la misma de la escalera:
**I = (retenido_ood% − control_revuelto%) / bytes que viajan
× 1000**, en preguntas selladas nunca escritas en la frase
ni usadas para construirla. Retorno y corrección: si un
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
cada frase; control_revuelto con los mismos bytes (nombres de
3 letras permutados solo en las relaciones). Parada
declarada: no se ajustan semillas, preguntas, frases ni
umbrales tras ver resultados; veredicto honesto.

## Mundo, frases y preguntas declaradas

Mundo con ley por semilla: 18 personas con nombres de 3
letras, árbol de progenitor único (cada persona salvo raíces
tiene un progenitor), ciudad y oficio por persona, y cadena
de maestro. Azar: responder una persona al azar ~5,6%,
ciudad/oficio ~25%, sí/no 50%. Un lector determinista
declarado lee SOLO el texto de la frase por patrones
literales y aplica solo las reglas escritas en ella; sin
dato o sin regla, responde constante. Peldaños, cada uno
añade relaciones verdaderas, no adorno:
F0 nombres: "Hay personas: ..." sin datos ni relaciones.
F1 datos sueltos: F0 + "Ana vive en Roma y es medico." por
   persona. Datos sin relación.
F2 relacionar: F1 + "Ana es progenitor de Leo." por arista.
F3 deducir: F2 + reglas escritas: abuelo es el progenitor
   del progenitor; hermano comparte progenitor; ancestro
   repite progenitor.
F4 combinar más lejos: F3 + aristas "Ana es maestro de Leo."
   y regla: maestro indirecto repite maestro.
Contraejemplo: frase elaborada y florida de bytes >= F3,
sin datos ni ley. Las frases exactas de la semilla 0 van al
INFORME.md.

Preguntas selladas retenido_ood, ninguna escrita en la frase,
200 por categoría y semilla, generadas aparte:
- relacionar: ¿quién es el progenitor de X?
- combinar: ¿en qué ciudad vive el progenitor de X? y
  ¿qué oficio tiene el progenitor de X? (dato + relación).
- deducir: ¿quién es el abuelo de X?, nombra un hermano de
  X, ¿es A ancestro de B? (mitad sí, mitad no).
- lejos (solo F4): ¿es A maestro indirecto de B?
Control constante: primera persona / primera ciudad.
Control_revuelto: F3 con nombres permutados en las
relaciones, mismos bytes. Rechazo fuera de mundo: persona
fuera de la frase se rechaza. metrica_secundaria: bytes por
punto OOD sobre el azar; umbral de metrica secundaria
declarado: se reporta, sin puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias
de 10 semillas salvo rechazo:
1. F0 y F1 relacionar <= 25%, combinar <= 25% y deducir
   <= 40% (datos sueltos no relacionan ni deducen; el 40%
   deja sitio al azar sí/no de ancestro).
2. F2 relacionar >= 90% y combinar >= 90%, y deducir
   <= 40% (sin reglas escritas no deduce); I_F2 > I_F1.
3. F3 deducir >= 90% y relacionar/combinar >= 90%;
   control_revuelto global <= 40%; constante <= 40%;
   rechazo 100%.
4. F3 lejos <= 60% (azar sí/no); F4 lejos >= 90% y
   global >= 90%.
5. Contraejemplo elaborado sin ley global <= 40% con
   bytes >= F3.
PARCIAL si cláusulas 1, 2 y 3 cumplen. NEGATIVO en otro
caso. Determinismo repetido cifras idénticas salvo
cpu_seconds. Veredicto honesto (veredicto). Riesgos:
inteligencia definida por nosotros para este mundo con ley,
no inteligencia de una frase en general; el lector conoce
el formato de extracción y solo aplica reglas escritas
(forma dada), así que F2 contiene información de la que un
lector más capaz deduciría sin regla explícita: se mide la
frase más su lector declarado, no la frase sola; las
relaciones son verdaderas por construcción, no descubiertas
por la frase; extrapolar a lenguaje natural libre o a un
LLM real es hipótesis. Siguiente pieza sin encolar: frases
con relaciones que el propio nano descubre y escribe, si la
cadena elige.
