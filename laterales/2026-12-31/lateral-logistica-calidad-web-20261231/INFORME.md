# Piloto Logística 3D calidad WebGL — POSITIVO (2026-12-31)

Antonio: «mejora los graficos de Piloto Logística 3D». Todo con MCP
(`validate_plan` 17/17 antes de construir, más `server_info` y
`round_status` de solo lectura); lateral fuera de la cadena, ronda
187 intacta, nada encolado, sin push.

## Fácil

El puerto ya no es canvas plano con proyección casera: ahora es
**WebGL real** como la movilidad de alta calidad. Iluminación por
píxel con especular y luz hemisférica, niebla, gamma, antialiasing
con DPR hasta 2 y texturas procedurales en el shader: hormigón del
muelle con juntas y manchas, mar con olas animadas, espuma según
viento y brillo del sol, contenedores corrugados con óxido. Barco
portacontenedores balanceándose con proa, puente con ventanas que se
encienden de noche y chimenea; tres grúas STS cuyo spreader baja,
agarra un contenedor del barco y lo deja en el muelle (las activas
obedecen a «Grúas libres» y su ritmo a la predicción); pilas según
«Contenedores», camiones con ruedas, faros y cola según «Camiones»
y el cuello previsto, reach stacker, farolas con halo y cono de
luz, faro con haz giratorio, gaviotas y banderas según «Viento»,
cola de barcos en el horizonte según «Barcos en espera», noche con
focos, estrellas y reflejos según «Turno de noche», holograma de
los 7 pesos vivos y demo en marcha al abrir.

## Verificado (puerta declarada antes, sin mover)

- Núcleo idéntico al `core.js` de pilotos (hash página == referencia).
- Sellado 120 turnos nunca vividos: R² **0,990**, error 0,014;
  revuelto −0,666, media estática −0,014, cero −7,709. 14 bytes,
  I = 118,3, determinismo 2/2, pesos se mueven 0,0198 entre lotes.
- 40/40 rasgos de calidad por marcador (puerta ≥30).
- Runtime node con GL simulado: 30 frames sin errores, 76.647
  vértices/frame, mediana 11–14 ms/frame en node tras optimizar
  esferas (antes 163k vértices y 53 ms: retorno y corrección de
  rendimiento sin tocar la puerta).
- Página 39.677 B sin red, regeneración byte-idéntica
  (sha256 `5e94c11b…`), vista previa embebida idéntica por relectura.

## Límite honesto

Datos simulados declarados (ley lineal + ruido, rasgos dados);
WebGL propio sin texturas fotográficas ni captura en navegador real
en esta VM (shaders no compilados por GPU aquí; fallback declarado
si no hay WebGL). Parche sin aplicar: la web pública sigue con la
versión anterior hasta que se aplique.

Vista previa privada actualizada (tarjeta «Piloto Logística 3D»):
https://muse.ai/files/1206987052509189/1526602610540850/eoyx7ajcmiys1hmsijq1breq/web-nueva-wsplang-preview.html
— caduca el 2027-01-02; cualquiera con el enlace puede abrirlo, no
compartir; puede descargarse en vez de abrirse: abrirlo desde
Descargas.
