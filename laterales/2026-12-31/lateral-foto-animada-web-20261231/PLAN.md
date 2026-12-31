# Lateral: demo foto animada WSP-Lang en web (2026-12-31)

Antonio el 2026-12-31: «Publica demo foto animada usando wsplang»,
tras preguntar dónde estaba el ejemplo tipo wspx en nuestra web.
Este lateral publica la demo honesta en la web (parche + vista
previa actualizada): foto animada base vs editada vs placebo lado
a lado y sincronizados, con la op fit_tensor_closed_form ya
construida en el lateral de paridad escala/difusión.

Fuera de la cadena, sin tocar la ronda 187, ronda 187 intacta,
sin push, sin commit ni push, nada encolado, la cadena elige.
Licencia y procedencia primero: wspx/wspx-anime (Apache-2.0) se
leen como referencia; no se copia codigo ni se descargan pesos
de terceros, todo es reimplementacion propia con escena sintetica
declarada. MCP real del repo (engine/wsplang_mcp_server.py) por
stdio con validate_plan kind='lateral' antes de construir, mas
server_info y round_status de solo lectura: mcp. Checkpoint:
results.json reanudable por bloques (pagina, verificacion,
preview). Presupuesto de bytes: parche <= 262144 bytes de
codigo+docs; igual presupuesto para controles. Riesgos: fingir
Wan/anime real cuando es miniatura CPU con escena sintetica,
placebo que parezca edicion buena, pagina que no arranque sola,
cifras no selladas presentadas como selladas. Parada declarada:
si la pagina no verifica en node o el placebo iguala al editado,
se declara parcial y no se maquilla. Retorno y correccion: si
una clausula no cruza, volver al ultimo positivo, cambiar una
cosa con puerta nueva declarada antes y repetir sin mover esta
puerta.

## Piezas del parche (parche/, espejo de rutas del repo)

1. docs/libro/foto-animada.html — demo en vivo sin red: escena
   sintetica animada (foto) en tres paneles sincronizados: base
   estatica, editada con pesos reescritos por formula cerrada
   (look pintado/posterizado con contorno) y placebo de misma
   norma. Pesos visibles reescribiendose al vivir episodios,
   controles de intensidad y pausa, slogan y frase de Antonio,
   limites honestos en la propia pagina.
2. Nucleo JS determinista verificable en node: misma escena y
   mismos pesos pagina==node por hash.
3. Cifras selladas ya medidas citadas sin inventar: miniatura
   con estructura 99,9 % de reduccion de distancia frente a
   placebo -98,7 % (paridad escala) y encoder aleatorio 3,28 %
   (lateral anime negativo). Sin GPU no hay Wan real: declarado. La metrica de la pagina se mide en retenido OOD:
escenas selladas fuera de distribucion no usadas al ajustar.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo: (a) validate_plan MCP ok antes de construir;
(b) pagina abre sin red, demo en marcha al abrir, tres paneles
base/editado/placebo sincronizados y pesos reescribiendose;
(c) nucleo JS identico pagina==node por hash, determinismo 2/2,
>= 120 frames ejecutados sin errores en node; (d) editado se
acerca al objetivo dibujo mas que base y placebo en la metrica
de la pagina (distancia de rasgos), placebo misma norma;
(e) limites honestos visibles: escena sintetica, sin Wan, sin
GPU, miniatura; (f) vista previa actualizada con tarjeta nueva
y pagina embebida verificada por relectura; (g) parche sin tocar
ronda 187, tests hash ni workflows, y sin data/nanowsp_key.npz.
PARCIAL si falta una clausula de (b)-(f). NEGATIVO si (c) y (d)
fallan a la vez. Control revuelto y constante obligatorios en
la metrica citada. Metrica secundaria: bytes de parche
<= 262144. Umbral de metrica secundaria declarado: <= 262144
bytes.
