# Lateral fluidos, mundos 3D y videojuegos (2026-12-29)

Antonio el 2026-12-29 11:09 CET: «fluidos, mundos 3D,
video juegos», tras pedir mas dificultad y estructuracion.
Tres mundos con ley exacta, misma organizacion de siempre:
receta pequena que regenera la ley, aprendiz que la descubre
viviendo experiencias sin recibir los valores, controles que
caen. Definicion operativa: **I = (retenido_ood% -
control_revuelto%) / bytes que viajan x 1000**, y alcance =
combinaciones deducibles / bytes. Retorno y correccion: si
una clausula no cruza, volver al ultimo positivo, cambiar
una cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md y repetir sin mover esta puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas por
dominio, determinismo repetido. Parada declarada: no se
ajustan semillas, reglas, parametros ni umbrales tras ver
resultados; veredicto honesto. Riesgos declarados abajo.

## Los tres mundos (declarado antes)

1. **Fluido en rejilla (gas reticular HPP)**: rejilla
   toroidal 16x16, cada celda guarda 4 bits de particula
   (N,E,S,O). Paso = colision (pareja opuesta exacta rota
   90 grados a la otra pareja) + corriente (cada particula
   avanza en su direccion, toro). Receta: 8 bytes (tamano,
   regla de colision, borde, direcciones). Aprendiz: vive
   transiciones estado->estado de semillas de entrenamiento
   y elige, entre una familia declarada de reglas de
   colision candidatas (rotar, pasar de largo, reflejar,
   aniquilar), la unica que reproduce exactas sus
   transiciones vividas; bytes que viajan 8 (regla elegida
   y rejilla). Sellado: configuraciones iniciales de
   semillas nunca vividas; predecir el estado exacto por
   celda a 1 paso y a 5 pasos. Alcance: estados posibles
   de la rejilla (16^256, se reporta log10) por byte.
2. **Mundo 3D de navegacion (voxels)**: caja 8x8x8,
   obstaculos por formula (esfera central, pilares
   periodicos verticales, losa horizontal con hueco).
   Receta: 12 bytes de parametros de la formula. Aprendiz:
   palpa la ocupacion de una fraccion de celdas (experiencia
   contada) y elige, entre la familia declarada de formulas
   candidatas, las que reproducen exactos todos sus
   palpados; si quedan varias, vota por mayoria en cada
   consulta; bytes que viajan 12. Sellado: parejas
   inicio-meta nunca consultadas; predecir alcanzable si/no
   y longitud exacta del camino mas corto (BFS 6
   direcciones) en el mundo verdadero. Alcance: parejas
   inicio-meta libres deducibles por byte.
3. **Videojuego de reglas (plataformas en rejilla)**:
   nivel 24x8 con plataformas, monedas, llave, puerta y
   enemigos que patrullan; jugador con gravedad, salto,
   vida y puntuacion. Acciones: izquierda, derecha, saltar,
   esperar. Receta: 12 bytes (gravedad, impulso de salto,
   dano de enemigo, valor de moneda, llave obligatoria,
   periodo de patrulla). Aprendiz: vive transiciones
   (estado, accion) -> (estado, recompensa, terminal) en
   niveles de entrenamiento y elige, entre la familia
   declarada de parametros candidatos, los que reproducen
   exactas todas sus transiciones vividas; bytes que
   viajan 12. Sellado: estados y acciones en niveles nunca
   vividos (misma ley, otra disposicion); predecir la tupla
   exacta siguiente (posicion, vida, monedas, terminal).
   Alcance: tuplas estado-accion deducibles por byte
   (estimacion declarada en el informe).

## Brazos

- receta: regenera la ley desde sus bytes y deduce lo
  sellado sin haberlo vivido.
- aprendiz: descubre los valores viviendo; la familia de
  hipotesis se da declarada, los valores no. Sin gradiente;
  experiencia contada en cada dominio.
- controles: control_revuelto (mismos bytes que viajan,
  correspondencia permutada: direcciones del fluido
  permutadas, coordenadas del mundo 3D permutadas,
  parametros del juego permutados entre si), tabla
  memorizada de experiencias vividas exactas (busca la
  consulta exacta; si no la vivio, responde la constante),
  constante (respuesta fija mayoritaria declarada).

Tareas selladas identicas entre brazos por semilla,
balanceadas donde la clase mayoritaria pudiera inflar
(fluido: estado exacto por celda, 16 clases; 3D:
alcanzable balanceado si/no y longitud exacta; juego:
tupla exacta). retenido_ood por dominio = media de sus
subtareas selladas. metrica_secundaria: rechazo fuera de
mundo (fluido: celda con 5 particulas o direccion
inexistente; 3D: meta dentro de obstaculo o fuera de la
caja; juego: accion inexistente o estado dentro de pared);
umbral de metrica secundaria declarado en la clausula 3. Presupuesto de bytes a
igual coste: receta, aprendiz y revuelto declaran los
mismos bytes por dominio; la tabla declara sus experiencias
exactas contadas con la misma formula en el informe.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula, medias
de 10 semillas por dominio:
1. en los tres dominios, receta y aprendiz:
   retenido_ood >= 90%.
2. en los tres dominios, control_revuelto, tabla y
   constante <= 65% de retenido_ood; I de la receta > 0.
3. rechazo fuera de mundo >= 95% en receta y aprendiz.
4. las consultas selladas no aparecen entre las experiencias
   vividas (verificado por construccion: 0 solapes).
PARCIAL si la receta cruza la clausula 1 en los tres
dominios pero el aprendiz no en alguno. NEGATIVO en otro
caso. Determinismo repetido cifras identicas salvo
cpu_seconds. Veredicto honesto (veredicto). Riesgos: las
familias de hipotesis, las plantillas de consulta y la
codificacion en bytes se dan (forma dada); los valores se
descubren viviendo en el aprendiz y se dan en la receta;
mundos miniatura con ley exacta, no fluidos reales de
Navier-Stokes, no navegacion 3D abierta, no un videojuego
comercial; otra codificacion cambia I. Siguiente pieza sin
encolar: descubrir la familia misma desde residuos, si la
cadena elige.
