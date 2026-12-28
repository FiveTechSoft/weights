# live-weights revisado y miniatura propia (2026-12-28)

Repo https://github.com/Aero-by-AI/live-weights, commit
bbcf6352e8cde1e4d1b815bb980b2b298fb444bf leído sin ejecutar
código de terceros ni cargar pesos suyos; clon de lectura
retirado del scratch tras la revisión.

## Qué hace, fácil

Edita los pesos de un LLM local en marcha, sin recargar ni
entrenar: pregunta, cambia un número, pregunta, deshaz.
Encuentra el proceso (Gufo o llama.cpp), casa los tensores
del GGUF con sus direcciones en memoria GPU y escribe por
/proc/<pid>/mem; deshacer copia los bytes del fichero.
Panel con 46 herramientas, depurador que para a mitad de
palabra, Pulse que busca la edición mínima que bate a un
control aleatorio, y sandbox donde el modelo se edita a sí
mismo con 16 reglas escritas, hipótesis y pronóstico
obligatorios, y juez de código llano: el modelo nunca se
califica. Su MCP stdio fuera del sandbox solo lee y mide;
las ediciones se rechazan. Servidor como root, sin
contraseña, red de confianza: riesgo declarado por ellos.

Honestidad del repo: experimental, un modelo
(Qwen4-35B-A3B) y una máquina AMD, nadie lo ha corrido
desde clon limpio, y ninguna edición ha sobrevivido aún
su prueba sellada. El caso famoso: capas 20-23, cifra en
6/12 formulaciones frente a aleatorio 3/60 y original
0/12; con razonamiento el original ya la daba; dos
preguntas vecinas empeoraron.

## Licencia

AGPL-3.0 todo el repo; parches para Gufo MIT. No copiar
código a WSP-Lang sin asumir AGPL; la idea y el protocolo
sí se pueden reimplementar propios, como aquí.

## Miniatura propia: PARCIAL tras retorno y corrección

Puerta MCP validate_plan 17/17 antes de medir, y otra vez
17/17 antes de la corrección. Protocolo traducido:
validación sellada 48 + control aleatorio 10 + rollback
byte-exacto frente a aceptar siempre la candidata de la
sonda de 6. Principal NEGATIVO (mezcla 68,49% frente a
ingenuo 81,64%): el aleatorio sorteaba el coeficiente
verdadero y bloqueaba. Corrección de una cosa, aleatorios
distintos de la candidata: mezcla 81,87% frente a ingenuo
81,61% y nunca editar 59,02%; coeficiente verdadero
aceptado 99,7% con OOD 99,72%; falsa aceptación 0%;
rollback 100%; vecino daño 0; determinismo exacto; 544 B.
PARCIAL según puerta: gana a ambos pero no por los
+3 puntos exigidos, porque aquí la candidata ya era casi
inofensiva. El protocolo es un seguro: cuesta 48
etiquetas de validación y paga cuando quien propone la
edición es arriesgado —un modelo editándose—, no cuando
la sonda ya acierta sola.

## Cómo aplicarlo en WSP-Lang y desde MCP

1. Sesión de edición viva sobre GGUF propio: leer tensor,
   proponer edición con hipótesis/pronóstico/qué me haría
   desistir, aplicar en memoria o copia, medir antes/
   después a temperatura 0, control aleatorio distinto,
   validación sellada, rollback byte-exacto, diario.
2. Reglas 16 como checklist MCP: hecho ya en los pesos,
   respuesta y palabras correctas escritas antes, vecinos
   elegidos antes, fragilidad aleatoria previa (regla 16),
   barrido en bandas, un cambio cada vez, pulso, parte
   mínima, robustez de fuerza ±10%, si no pasa se dice.
3. MCP nuestro: herramientas nuevas de solo lectura por
   defecto (ver MCP-PROPUESTA.md); editar solo en sandbox
   con puerta declarada, nunca dejar edición encendida
   sin validación sellada. Nada encolado; la cadena elige.
   Ronda 187 intacta, sin push.
