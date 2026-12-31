# Lateral invernadero vista desde arriba web (2026-12-31)

Antonio el 2026-12-31: «el modelo del invernadero no permite
ser visto desde arriba, arreglalo». Pregunta: puede la pagina
del invernadero realista llegar arrastrando a vista cenital
(pitch casi 90 grados) y verse el plano completo —hileras,
pasillo, cubierta de cristal— sin romper el nucleo medido ni
la demo en marcha.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 600 maximo.
Parada declarada: no se ajustan semillas ni umbrales tras
ver resultados; veredicto honesto.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Diseno declarado

Base: la pagina embebida actual de la vista previa (con el
nombre WSPLang ya aplicado), no una version vieja. Cambios
solo de camara/dibujo:
1. Limite de pitch al arrastrar: de 1.05 rad (60 grados) a
   1.52 rad (87 grados), casi cenital; minimo 0.08 igual.
2. Boton «Vista desde arriba» que lleva la camara a pitch
   1.52 con yaw pi/2 (plano apaisado, largo en horizontal) y
   centro de proyeccion que sube a media pantalla en cenital
   para que el plano quepa entero; deja de derivar, para
   llegar sin arrastrar mucho; la pista en pantalla lo
   anuncia. Pulsarlo otra vez vuelve a la vista normal.
3. En vista alta (pitch > 1.15) el fondo deja de ser cielo
   con montanas: pasa a campo visto desde arriba (verde con
   franjas), sin sol/nubes/pajaros/montanas ni primer plano
   desenfocado que tapen el plano; transicion por umbral
   declarado. La cubierta de cristal se sigue dibujando
   translucida encima, con arcos y correas visibles.
4. Nucleo intacto: mismos 7 pesos, 14 bytes, ridge cerrado,
   datos simulados declarados; el aprendizaje no cambia.
   Medida en retenido_ood: 120 episodios sellados nunca
   vividos, igual que en el piloto ya positivo.
Presupuesto de bytes a igual coste: 14 B en todos los
brazos. Controles a igual coste de bytes (14 B):
constante = pesos cero, control_revuelto = pesos permutados
mismos bytes, base = predecir la media. metrica_secundaria:
pitch maximo alcanzable y operaciones de dibujo por frame
en cenital; umbral de metrica secundaria declarado: pitch
maximo >= 1.50 rad y >= 2000 operaciones/frame en cenital
en node con stub (150 frames sin errores entre vista normal
y cenital).
Vista previa privada actualizada: la tarjeta de agro de
web-nueva-wsplang-preview.html pasa a la pagina nueva
embebida; sin aplicar al repo.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, con umbral_numerico en cada clausula:
1. Arrastre permite pitch >= 1.50 rad (limite en codigo) y
   existe boton de vista cenital que fija pitch >= 1.50.
2. Geometria cenital: proyectando las esquinas del suelo
   del invernadero a pitch 1.52, el plano se despliega:
   alto en pantalla del suelo >= 300 px y ancho >= 500 px
   (antes, a pitch 1.05, alto menor), todo dentro del
   lienzo 1120x560 con margen >= 0 px en x y >= 0 en y
   para las esquinas del suelo.
3. Fondo cenital declarado por umbral pitch > 1.15 sin
   montanas/sol en esa rama; 150 frames sin errores en
   node (75 normales + 75 cenitales forzando pitch).
4. Nucleo identico al de la pagina embebida anterior salvo
   el nombre WSPLang en un comentario (hash normalizado
   igual al core.js del piloto) y en node: R2 sellado
   aprendiz >= 0,80, MAE <= 0,08, revuelto R2 <= aprendiz
   - 0,30, constante R2 <= 0,10.
5. Determinismo 2/2; pagina < 110 KB; bytes=14 e I en
   results.json.
6. Vista previa actualizada: pagina embebida identica a la
   del parche (relectura) y tarjeta que anuncia la vista
   desde arriba.
PARCIAL si cruzan 1, 2 y 4 pero no todo. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: datos
simulados declarados, render propio sin WebGL ni texturas
fotograficas, sin captura en navegador real, parche no
aplicado a la web publica. Siguiente pieza sin encolar:
aplicar a la web publica y avisar a Antonio.
