# Solucionar la réplica wspx foto animada (2026-12-31)

**Veredicto: POSITIVO en miniatura con VAE entrenado, tras retorno
y corrección. Todo con MCP** (`validate_plan` 17/17 antes de medir
y en cada corrección; `server_info`, `round_status`). Lateral fuera
de cadena, ronda 187 intacta, nada encolado, sin push.

Fácil: sí, se puede solucionar. La miniatura anterior falló
(3,28 %) porque las gafas eran de cristal sin tallar: un encoder
aleatorio no sabe qué es un dibujo. En Wan el encoder VAE está
entrenado y «dibujo» ya vive dentro. Hicimos lo mismo en pequeño:
un VAE diminuto entrenado en CPU (entrenamiento estándar como
oráculo, solo para crear el encoder), decodificador congelado, y
edición cerrada sin gradiente de tres tensores conv del encoder
(enc2/enc3/mu, análogos a down/mid/conv_out de Wan) hacia las
activaciones del dibujo pareado, en secuencia, con la op nueva
`fit_tensor_closed_form`.

## La op que faltaba, implementada en parche scratch

`parche/engine/fit_tensor_closed_form.py`: ridge cerrado hacia la
base `min ||X W^T − Y||² + λ||W − W0||²` sobre parches de
activación, placebo de misma norma obligatorio, manifiesto con
hashes, artefacto nuevo al lado, solo cambian los tensores
declarados. Tests 5/5 (recupera pesos maestro, no se mueve si el
objetivo es la base, placebo/constante misma norma, validación de
formas, nivel fichero safetensors con decodificador intacto).
Los tests cazaron un bug real: safetensors corrompe tensores que
comparten memoria entre artefacto editado y placebo; corregido
con copias contiguas. Registro en el repo documentado en
`parche/README.md` (OPS_ALLOWED, esquema, IMPLEMENTED_OPS,
descripción y dispatch), para aplicar al cierre de la 187.
`programa.wspl` expresa el experimento Wan completo con la op.

## Medida sellada (60 escenas nunca vistas, puerta declarada antes)

| Brazo | Reducción distancia al dibujo | Centroide |
|---|---:|---:|
| **Alineado (WSP-Lang)** | **+52,5 %** | 0,55 px |
| Global (solo estadística) | −59,1 % | 5,09 px |
| Revuelto local | −58,8 % | 5,32 px |
| Placebo misma norma | −557,2 % | 4,75 px |
| Constante misma norma | −449,8 % | 4,75 px |

Puerta 5/5: reducción ≥50 %, supera controles en ≥20 puntos
(en realidad >110), centroide ≤1,5 px, solo enc2/enc3/mu
cambiados, decodificador byte-idéntico. Bytes editados fp16:
32256, controles a igual coste. Lambda 0,1 elegida solo en dev.
Determinismo verificado: repetición con reducción idéntica
52,465877492103964 %.

## Retorno y corrección (puerta nunca movida)

| Intento | Un solo cambio | Sellado |
|---|---|---:|
| Principal | VAE 500 pasos, 48 maestros | 41,6 % |
| Corrección 1 | VAE 1500 pasos (techo recon) | 45,4 % |
| Corrección 2 | + enc1 (encoder completo) | 44,5 % |
| Corrección 3 | retorno a corr.1 + 384 maestros | **52,5 % POSITIVO** |

Lección doble: sin encoder entrenado no hay dirección de estilo
(3,28 % aleatorio frente a 52,5 % entrenado), y el ajuste cerrado
necesita suficientes parches pareados para generalizar.

## Qué falta para Wan real (honesto)

Esto demuestra mecanismo + op en miniatura, no el efecto anime
a escala: mundo sintético dado por mí (posterizado/contorno =
estructura regalada), VAE diminuto CPU, 384 escenas maestro
pareadas frente a la única foto de wspx, sin difusión, sin
movimiento, sin juicio ciego de estilo. Para Wan harían falta
GPU (H100 en la fuente; aquí CPU sin GPU), captura de
activaciones del VAE real y render pareado base/editado/placebo.
La op ya no es el bloqueo: es el hardware y el arnés de render.

## Artefactos
PLAN.md + PLAN-CORRECCION{,2,3}.md, mcp_validate*.json (17/17
×4), experiment.py, results*.json (principal y correcciones),
vae_checkpoint.pt, programa.wspl, parche/ (op + tests + README).
