# Correccion invernadero perspectiva (2026-12-31)

Retorno y correccion: la puerta principal dio PARCIAL/NEGATIVO
por una clausula: a pitch 0.62 la esquina lejana del suelo
cae a y=-9 px, fuera del lienzo 1120x560; las demas 19
clausulas cruzaron (R2 sellado 0,983, 160 frames, nucleo
identico). Vuelta al ultimo positivo (pagina embebida
actual, pitch 0.34) y un solo cambio distinto, declarado
antes de medir: pitch por defecto 0.58 rad (33,2 grados) en
los 3 sitios (inicial, deriva +-0.03, vuelta de vista
normal), en vez de 0.62. Todo lo demas igual: yaw -0.42,
zoom 1, boton cenital 1.52, nucleo intacto, fuera de la
cadena, sin_tocar_cadena, ronda 187 intacta, sin_push
(sin commit ni push por el agente lateral), nada_encolado
(nada encolado a la cadena; la cadena elige), mcp validate_plan kind='lateral' antes de
medir, checkpoint results.json, presupuesto CPU segundos
600 maximo, parada declarada sin ajustar semillas ni
umbrales tras ver resultados, veredicto honesto.

Medida en retenido_ood: 120 episodios sellados nunca
vividos. Presupuesto de bytes a igual coste: 14 B en todos
los brazos. Controles a igual coste de bytes (14 B):
constante = pesos cero, control_revuelto = pesos permutados
mismos bytes, base = predecir la media. metrica_secundaria:
pitch por defecto y operaciones/frame; umbral_numerico de
metrica secundaria: pitch entre 0.55 y 0.70 rad y >= 2000
operaciones/frame (150 frames sin errores).

## Puerta corregida (declarada antes, no se mueve)

POSITIVO si todo, con umbral_numerico en cada clausula:
1. Pitch por defecto 0.58 rad en los 3 sitios, 0 sitios con
   pitch=0.34 ni pitch=0.62 de camara, rango de deriva
   0.55-0.61 rad dentro de 0.55-0.70 y bajo el umbral
   cenital 1.15.
2. Perspectiva: yaw -0.42 en inicial/deriva/vuelta, boton
   cenital pitch 1.52 intacto; suelo a pitch 0.58 con
   esquinas dentro del lienzo 1120x560 (margen >= 0 px) y
   alto >= 1.15 veces el alto a pitch 0.34.
3. 160 frames sin errores en node (75 por defecto + 75
   cenitales + 10 vuelta a vista normal).
4. Nucleo identico salvo nombre WSPLang y R2 sellado
   >= 0,80, MAE <= 0,08, revuelto <= aprendiz - 0,30,
   constante <= 0,10.
5. Determinismo 2/2; pagina < 110 KB; bytes=14 e I.
6. Vista previa actualizada: embebida identica al parche y
   tarjeta que anuncia la perspectiva ligeramente desde
   arriba.
PARCIAL si cruzan 1, 2 y 4 pero no todo. NEGATIVO en otro
caso. Riesgos: datos simulados declarados, sin WebGL ni
texturas fotograficas, sin captura en navegador real,
parche no aplicado a la web publica.
