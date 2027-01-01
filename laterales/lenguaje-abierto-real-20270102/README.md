# Barrio 3: escala con frases reales (2027-01-02)

**POSITIVO, todo con MCP** (`validate_plan` válido 17/17 antes de
medir, con el servidor actual de main; `round_status` consistente,
última ronda 187, siguiente 188; ronda 187 intacta, nada encolado,
sin push).

Fácil: salimos del mundo cerrado. Ya no hay plantillas ni claves
dadas: son 8.807 frases reales en español de los 217 informes de
laterales de estas semanas (antes, la pieza de códigos usó 945).
El aprendiz solo cuenta qué palabras viven juntas en las frases
vividas (85 %), elabora un código de 8 bytes por palabra y adivina
la palabra enmascarada en frases selladas nunca vividas, entre 8
candidatas de frecuencia parecida.

## Cifras (puerta declarada antes de medir, en PLAN.md)
10 semillas, 200 preguntas selladas por semilla y escala; azar 12,5 %.

| Vocabulario | Sellado % | Revuelto % | Frecuencia % | Bytes modelo | % tabla |
|---:|---:|---:|---:|---:|---:|
| 500 | 29,3 | 14,3 | 11,8 | 7.386 | 5,7 |
| 1.000 | 28,7 | 12,0 | 14,3 | 15.206 | 7,0 |
| 2.000 | **31,9** | 12,1 | 13,8 | 31.156 | 9,6 |
| 4.000 | **28,4** | 12,5 | 12,2 | 64.298 | 15,3 |

Puerta: sellado ≥30 % a 2.000 y ≥25 % a 4.000, controles ≤20 %,
candidato ≥2× revuelto, abstención 100 % en palabras nunca vividas,
bytes <25 % de la tabla de co-ocurrencia: **todo cruzado**.
Determinismo repetido idéntico.

Curva de escala en bytes por palabra (misma puerta, exploratorio
declarado): 4 B/palabra NEGATIVO honesto (26,2 % a 2.000, 18,3 % a
4.000: no cruza); 8 B positivo; 16 B mejor (36,8 % a 2.000,
38,3 % a 4.000, 22,9 % de la tabla). El código paga sus bytes y
escalar vocabulario no lo derrumba: de 500 a 4.000 palabras el
sellado se mantiene ~29-32 % a 8 B.

Vecinos del código (vocabulario 2.000): «web» cerca de
libro/wsplang/online/vivo/github; «sellado» cerca de
bytes/juicio/generación/azar; «pesos» cerca de
lineal/ridge/datos. El código guarda el vecindario real.

## Procedencia y superficie, sin maquillar
Frases reales pero de dominio técnico (nuestros informes), no
español abierto general. Adivinar una palabra enmascarada entre 8
no es hablar ni generar: es comprensión de contexto en miniatura.
Palabra nunca vivida no tiene código y se rechaza (abstención
100 %). La composición vive en el arnés Python (`miniatura.py`);
no hay pesos .wspl ejecutando esto. Lo dado: ventana ±4 y
dimensión del código, cargados en bytes. Lo descubierto: los
códigos, solo de frases vividas.

## Para qué sirve
Es el primer barrio fuera del mundo cerrado y la curva de escala
medida: 9× más frases reales que la pieza de diciembre y 15× más
vocabulario, con el sellado aguantando y los bytes por palabra
bajo control. Siguiente con puerta, sin encolar: barrio 4,
generación abierta con rechazo fuera de mundo y juicio ciego;
antes, componer estos códigos con la ley del barrio 0.

Staging: `push-lenguaje-abierto-real-20270102/`, SHA-256
verificado, sin workflows ni `data/nanowsp_key.npz`. Sin push ni
commit: lo lanza el agente del chat.
