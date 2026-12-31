# Plan lateral — audio audible en demo de música (2026-12-31)

Antonio: «la demo de musica no se escucha».

## Objetivo

Corregir solo la salida de audio de la demo de música clásica
viva en la vista previa y en su parche de página. Al pulsar
«Escuchar» debe sonar inmediatamente una confirmación musical
y seguir la melodía con volumen claramente audible. También
debe activarse al tocar la demo, porque el navegador exige un
gesto del usuario para permitir audio; no se promete sonido
automático sin gesto. Botón grande y estado visible
«Sonando / Pausar». Núcleo de aprendizaje intacto.

## Diagnóstico a comprobar

La versión anterior crea AudioContext al pulsar, pero no
espera a que resume() termine, no toca ninguna nota inmediata
de confirmación, usa ganancia baja (0,25 × velocidad) y un
solo oscilador triangular por nota. Si el contexto queda
suspendido o la siguiente nota tarda, parece que no suena.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, más server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/libro/musica-clasica.html; vista previa privada
  actualizada releyendo la vigente justo antes de escribir y
  sustituyendo solo la página musica-clasica embebida.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.

## Puerta (declarada antes de medir)

1. Al activar: AudioContext creado/reanudado con promesa
   tratada, estado running comprobado cuando el navegador lo
   permite, ganancia maestra y compresor, y al menos 3 notas
   de confirmación programadas en el mismo gesto.
2. Volumen: ganancia de nota ≥ 0,45 × velocidad y dos
   osciladores por nota (fundamental + armónico), sin
   saturación por compresor/limitador.
3. Activación robusta: botón Escuchar/Pausar y primer toque o
   clic en la demo; errores visibles en el botón/info, nunca
   silencio fingido como «Sonando» si el contexto no corre.
4. Núcleo idéntico: sellado repetido 79,5 % frente a 22,4 %
   revuelto, 4.160 pasos; página sin red, solo título
   superior, frames sin errores en node con stubs de audio.
5. Vista previa actualizada: solo cambia musica-clasica,
   hash de las demás páginas intacto, enlace nuevo entregado
   o límite de subida declarado.

## Límites honestos previstos

Los navegadores bloquean audio automático sin gesto; por eso
la animación arranca sola y el sonido arranca al tocar.
Sin altavoz/navegador real en esta VM: se verifica la ruta
WebAudio con stubs y la programación de notas, no la escucha
física. La web pública no tendrá el arreglo hasta aplicar el
parche sobre el main vigente.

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
cambiar por laterales en paralelo; el navegador puede exigir
gesto o bloquear AudioContext.
Metrica secundaria: notas programadas al activar, umbral
declarado ≥ 3.
Brazos de comparacion declarados a igual coste: audio nuevo,
control_revuelto (pesos permutados), constante (paso cero)
y base (pesos cero) para el nucleo intacto.
Presupuesto de bytes a igual coste: pesos contados en
float32, mismos bytes en todos los brazos.
Controles declarados: revuelta, apagada (constante cero) y
sin memoria (base estatica). Medida en retenido_ood sellado:
frases nunca vividas, fuera de distribucion de la vida del
aprendiz. Veredicto POSITIVO solo si cruza toda la puerta;
si no, PARCIAL o NEGATIVO honesto.
