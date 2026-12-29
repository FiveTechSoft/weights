# Lateral frases con estructura de la lapida templaria (2026-12-29)

Antonio el 2026-12-29 08:10 CET: de la geometria de la
lapida templaria, genera frases con igual estructura.
Definicion operativa declarada, la misma de la escalera:
**I = (retenido_ood% - control_revuelto%) / bytes que viajan
x 1000**, en preguntas selladas nunca escritas en la frase.
Retorno y correccion: si un peldano no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

Fuera de la cadena, sin tocar la cadena, ronda 187 intacta,
sin commit ni push, nada encolado, repo weights intacto, sin
tocar roadmap, tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura. Checkpoint: results.json.
Presupuesto CPU segundos: determinismo repetido, sin semillas
que ajustar. Presupuesto de bytes a igual coste: longitud
UTF-8 exacta de cada frase; control_revuelto con los mismos
bytes. Parada declarada: no se ajustan preguntas, frases ni
umbrales tras ver resultados; veredicto honesto.

## Mundo, brazos y peldanos declarados

Mundo con ley, estructura medida de la lapida: centro,
dos cadenas de radios divididos por raiz de 2 (240 ->
169,7 -> 120 y 205 -> 145 -> 102,5), cuadrado inscrito
girado 45 grados, estrella de 12 puntos uniendo cada
quinto, hueco al sur, orientacion con el hueco al sur y
primer punto al norte. Preguntas selladas retenido_ood:
radios de niveles no escritos en cada peldano, coordenadas
de vertices del cuadrado, secuencia de la estrella
{12/5}, direccion del hueco y angulos, generadas aparte y
nunca mostradas al construir la frase. Tolerancia 1 mm en
radios/coordenadas, exacta en secuencia/direccion.
Control constante: respuesta de reserva. Control_revuelto:
misma frase con la relacion cambiada de raiz de 2 a raiz
de 3 y el hueco al norte (mismos bytes). Rechazo fuera de
mundo: pregunta sobre estructura no declarada se rechaza.
metrica_secundaria: bytes por punto OOD sobre el azar;
umbral de metrica secundaria declarado: se reporta, sin
puerta.

Un lector determinista declarado lee SOLO el texto de la
frase (extrae numeros y relaciones por patrones literales);
sin relacion, responde constante. Peldanos, cada uno anade
una relacion que implica:
F0 simple: centro y circulo.
F1 datos sin relacion: F0 + radio mayor 240.
F2 cadena: F1 + cada radio es el anterior entre raiz de 2,
   tres niveles.
F3 segunda cadena: F2 + otra cadena empieza en 205 con la
   misma relacion.
F4 cuadrado: F3 + cuadrado inscrito en el circulo de radio
   120, girado 45 grados.
F5 estrella y orientacion: F4 + 12 puntos cada 30 grados,
   estrella uniendo cada quinto, hueco al sur, primer punto
   al norte.
F6 elaborada redundante: F5 repetida con adorno, ~2x bytes.
Contraejemplo: frase elaborada y florida de bytes >= F5,
sin numeros ni ley (poesia sobre templarios y estrellas).
Las frases exactas van al INFORME.md.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula:
1. F0 y F1 retenido_ood <= 25% (datos sin relacion no
   deducen); F2 >= 50% en radios de su cadena.
2. F3 deduce la segunda cadena >= 90% en sus preguntas;
   F5 retenido_ood total >= 90%; control_revuelto de F5
   <= 25%; constante <= 25%; I_F5 > I_F2 > I_F1.
3. F4 deduce vertices del cuadrado >= 90%; F3 en esas
   preguntas <= 25%; rechazo 100%.
4. Contraejemplo elaborado sin ley <= 25% con bytes >= F5.
5. F6 ganancia sobre F5 <= 2 puntos y I_F6 < I_F5
   (elaborar sin relacion nueva resta).
6. F5 deduce secuencia estrella y hueco sur >= 90%;
   F4 en esas preguntas <= 25%.
PARCIAL si clausulas 1, 2 y 4 cumplen. NEGATIVO en otro
caso. Determinismo repetido cifras identicas salvo
cpu_seconds. Veredicto honesto (veredicto). Riesgos:
inteligencia definida por nosotros para esta estructura con
ley, no inteligencia de una frase en general; el lector
conoce el formato de extraccion (forma dada); la frase
contiene la ley escrita por nosotros, no descubierta por la
frase; extrapolar a LLM real o a lenguaje natural es
hipotesis. Siguiente pieza sin encolar: frase que el propio
nano elabora con esta estructura y se juzga sellada, si la
cadena elige.
