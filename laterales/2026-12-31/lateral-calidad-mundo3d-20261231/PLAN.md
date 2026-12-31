# Lateral calidad mundo 3D (2026-12-31)

Antonio pide usar un referente de mundo abierto de gran
produccion como modelo de calidad a conseguir, sin nombrar
ese referente en los artefactos del repo. Pregunta: puede
la miniatura anterior escalar a la vez en calidad visual
medible y en comportamiento aprendido, reescribiendo sus
pesos dinamicamente con formula cerrada, sin gradientes ni
maestro, y mostrarse en una pagina web dinamica?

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

Escalera de calidad en 4 peldaños (0 a 3), misma ciudad
semilla: rejilla 12, 16, 20 y 24; alturas de edificio
1, 3, 5 y 8 niveles; materiales distintos 6, 12, 18 y 24;
sombras/luz 1, 2, 3 y 4 pasos; props por celda libre
(arboles, farolas, toldos, senales) 0, 1, 2 y 3 tipos;
agentes dinamicos (trafico y peatones) 5, 10, 16 y 24.
Indice de detalle visual declarado antes:
  indice = caras_renderizables * (1 + materiales/24)
           * (1 + pasos_luz/4) * (1 + tipos_prop/3)
donde caras_renderizables se cuenta de la escena generada
(suelo + caras laterales por nivel de altura + props).
Es un proxy de riqueza de escena, NO fotorrealismo ni
calidad artistica; se declara asi en informe y pagina.

Comportamiento: ciudad 24x24 del peldaño 3, agente voraz
1 paso con 10 rasgos dados (distancia, progreso, choque,
trafico en celda, trafico cercano, calle, revisita, borde,
acera/parque, seguir recto) y 10 pesos. Vida: 600
episodios semillas 2000.., epsilon 0,2, maximo 160 pasos;
tras cada episodio reescribe los 10 pesos con ridge en
formula cerrada sobre sus propias transiciones (rasgos ->
retorno), sin gradientes ni maestro. Recompensa declarada:
+10 meta, -0,05 paso, +0,3 por acercarse, -1 choque,
-2 trafico, -0,2 revisita.

Retenido_ood sellado: 80 episodios semillas 12000.. nunca
vividos, epsilon 0. Controles: control_revuelto = pesos
finales permutados mismos bytes; constante = pesos cero;
base dada = pesos a mano declarados antes. Presupuesto de
bytes: artefacto que viaja = 10 pesos float16 = 20 bytes.
metrica_secundaria: pasos medios sellados del aprendiz;
umbral de metrica secundaria declarado: <= 70 pasos.
Umbral_numerico en cada clausula.

## Parche preparado (parche/, espejo de rutas, no aplicado)

1. `examples/calidad_mundo3d.py`: solo stdlib, `--quick`.
2. `docs/calidad_mundo3d.md`: capitulo del libro, sin
   nombrar el referente externo.
3. `docs/libro/calidad-mundo3d.html`: pagina autocontenida
   canvas isometrico, selector de peldaño de calidad,
   agente aprendiendo en vivo con barras de pesos; nivel
   online D (corre en el navegador, sin backend). Nucleo
   JS identico al verificado en node.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo:
1. Indice de detalle peldaño 3 >= 4x peldaño 0 y escalera
   monotona creciente en los 4 peldaños.
2. Sellado aprendiz exito >= 75% (80 episodios) y mejora
   >= 40 puntos sobre pesos cero.
3. Revuelto <= aprendiz - 20 puntos; constante = cero.
4. Pesos cambian tras episodios (distancia > 0,01) y
   0 movimientos ilegales.
5. JS en node: mismo nucleo, aprende y sellado >= 60%.
6. Python --quick determinista 2/2; pagina sin red.
7. I y bytes declarados: 20 B, I = (exito - revuelto)/20*1000.
PARCIAL si cruzan 1 y 2 pero no 3 o 5. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: proxy visual
no es fotorrealismo, rasgos dados, voraz 1 paso, ciudad de
juguete; parche no aplicado hasta cierre 187 (web publica
sigue antigua, vigilancia activa).
Siguiente pieza sin encolar: aplicar al cierre 187 junto
al web-libro y avisar a Antonio al verse online.
