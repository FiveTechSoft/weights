# Piloto Logistica 3D alta calidad — POSITIVO (2026-12-31)

Todo con MCP real (`validate_plan` kind=lateral 17/17 antes de
construir, mas `server_info` y `round_status`; evidencia en
`mcp_validate.json`). Lateral fuera de la cadena, ronda 187
intacta, nada encolado, sin push, sin tocar workflows ni
`tests/test_wsplang_model_fails.py` ni `data/nanowsp_key.npz`.

## Facil

El piloto de logistica ya no es 2D: es un puerto 3D de alta
calidad que se abre ya en marcha. Barco portacontenedores con
puente y contenedores en cubierta balanceandose con el viento,
tres gruas portico STS cuyo spreader baja al barco, agarra un
contenedor, lo desplaza y lo deja sobre el muelle de verdad,
pilas de contenedores de colores con corrugado, camiones con
ruedas que giran circulando segun la congestion prevista,
reach stacker, mar con olas y reflejos, faro con haz
giratorio, gaviotas, banderas segun viento, barcos en espera
en el horizonte segun el rasgo y turno de noche con focos y
farolas. Camara arrastrable que se mueve sola hasta tocarla,
rueda para acercar. Frase en pagina: «Un modelo estatico de
IA esta muerto. Los modelos de IA nuestros estan vivos.»
Slogan: «Tecnologia para mejorar la vida de todos».

## Puerta (declarada en PLAN.md antes de medir, sin mover)

1. Pagina sin red, canvas 3D yaw/pitch arrastrable, 6
   deslizadores, boton vivir 20, pesos visibles, demo en
   marcha al abrir: SI.
2. Calidad: 22/18 rasgos por marcador: SI.
3. Nucleo identico a `core.js` de pilotos (hash SHA-256
   `a9ec6ec7...` en ambos) y sellado en node: aprendiz
   R2 0,990191 MAE 0,014233; revuelto R2 -0,665579;
   constante -7,708729; base -0,014069: SI (mismas cifras
   que el piloto 2D; la calidad no maquilla nada).
4. Distancia entre lotes 0,019782 > 0,01: SI.
5. Determinismo 2/2 exacto en node: SI.
6. Pagina 23.861 bytes < 90 KB, regeneracion byte-identica
   (doble ejecucion de `build_page.py`, mismo SHA-256
   `9bd7469d...`), bytes=14, I=118,27: SI.
7. Vista previa actualizada: tarjeta «Piloto Logistica 3D»
   y pagina embebida identica a la del parche por relectura
   (`update_preview.py`): SI.
Extra: 150 frames de render ejecutados en node con DOM/canvas
simulados, 0 errores, demo automatica activa.

Veredicto: POSITIVO en su puerta.

## Limite honesto

Datos simulados declarados, ley lineal construida, rasgos
dados; mecanismo real medido, aun sin datos reales de un
puerto. Render 3D propio en canvas sin WebGL ni texturas
fotograficas. Parche sin aplicar al repo (sin push): la web
publica puede seguir sin esta pagina hasta aplicarla. Sin
captura en navegador real.

## Artefactos

- `parche/docs/libro/piloto-logistica-3d.html` (23.861 B)
- `build_page.py`, `verify.js`, `update_preview.py`
- `PLAN.md`, `results.json`, `mcp_validate.py/.json`
- Vista previa privada actualizada (enlace temporal en el
  parte al agente principal; caduca 2027-01-02).
