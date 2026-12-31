# Lateral geometria viva web (2026-12-31)

Antonio pide otro ejemplo para la web del repo: una figura
geometrica que se va volviendo mas compleja y organizada
conforme sus pesos van mejorando de forma interactiva, hasta
conseguir estructuras organizadas muy complejas que reflejan
la inteligencia de su modelo. Pregunta medible: puede un
modelo pequeno, viviendo experiencias y reescribiendo sus
pesos con formula cerrada sin gradientes ni maestro, pasar
de una mancha sin forma a una estructura geometrica
organizada, y se mide esa organizacion deduciendo puntos
nunca vividos, no decorando?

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

Figura verdadera oculta (ley, no se le da al aprendiz):
curva armonica p(t) = suma sobre h en {1,5,9} de
a_h * [cos(h t + f_h), sin(h t + f_h)] con amplitudes
1, 0.45, 0.18 y fases 0, 0.7, -0.4. Como todo h es
1 mod 4, la figura tiene simetria rotacional exacta de
orden 4. Sobre la curva se dibujan 24 nodos, cuerdas
estrella paso 5 entre nodos y dos anillos escalados
1/sqrt(2) y 1/2: la estructura compleja (nodos, cuerdas,
anillos) siempre se dibuja; lo que cambia con los pesos es
si cristaliza organizada o es un garabato.

Aprendiz: rasgos dados phi(t) = [cos t, sin t, cos 2t,
sin 2t, ..., cos 12t, sin 12t] (24 rasgos) y 48 pesos
W (24x2), inicialmente cero: un punto, sin forma.
Vida: experiencias (t, p(t) + ruido gaussiano sigma 0.01)
con t uniforme semilla declarada; tras cada lote
reescribe los 48 pesos con ridge en formula cerrada
(W = (Phi^T Phi + lambda I)^-1 Phi^T Y, lambda 1e-3)
sobre todo lo vivido, sin gradientes ni maestro.
Generaciones medidas: 0, 5, 10, 20, 40, 80, 160
experiencias acumuladas.

Organizacion medida (declarada antes, no decoracion):
- Deduccion sellada: 200 puntos t nunca vividos (semilla
  distinta), acierto si error euclideo <= 0.05 (radio
  tipico ~1.1); RMSE sellado tambien.
- Simetria: 1 - RMSE(p_w(t+pi/2) - Rot90 p_w(t)) / RMS(p_w)
  sobre 200 t; con pesos cero se define 0 (mancha).
- Relaciones: fraccion de pares de cuerdas estrella cuya
  longitud coincide con la mediana dentro del 2 por ciento
  (en la figura verdadera todas las cuerdas paso 5 miden
  igual por simetria).
- Complejidad: armonicos con energia > 1 por ciento del
  total y longitud de arco de la curva aprendida.
- Indice de organizacion O = acierto_sellado * simetria *
  relaciones, en [0,1].

Retenido_ood sellado: los 200 t de semilla distinta nunca
vividos. Controles: control_revuelto = filas de W final
permutadas mismos bytes; constante = pesos cero; base dada
= pesos verdaderos escritos a mano (techo). Presupuesto de
bytes: artefacto que viaja = 48 pesos float16 = 96 bytes.
metrica_secundaria: RMSE sellado final;
umbral de metrica secundaria declarado: <= 0.05.
Umbral_numerico en cada clausula.

## Parche preparado (parche/, espejo de rutas, no aplicado)

1. `examples/geometria_viva.py`: solo stdlib, `--quick`.
2. `docs/geometria_viva.md`: capitulo del libro.
3. `docs/libro/geometria-viva.html`: pagina autocontenida
   canvas, boton vivir experiencias, deslizador de
   generacion, barras de los 48 pesos y metricas en vivo;
   nivel online D (corre en el navegador, sin backend).
   Nucleo JS identico al verificado en node.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo:
1. Acierto sellado final (160 experiencias) >= 90% y
   mejora >= 50 puntos sobre pesos cero.
2. Indice de organizacion O final >= 0.8 y O crece de la
   generacion 5 a la final (organizacion emergente).
3. Revuelto <= final - 40 puntos de acierto; constante
   acierto <= 5%.
4. Pesos cambian en cada generacion (distancia > 0,001)
   y complejidad final >= 3 armonicos con energia > 1%.
5. JS en node: mismo nucleo, aprende y acierto sellado
   final >= 80%.
6. Python --quick determinista 2/2; pagina sin red.
7. I y bytes declarados: 96 B,
   I = (acierto - revuelto)/96*1000.
PARCIAL si cruzan 1 y 2 pero no 3 o 5. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: rasgos
armonicos dados (descubre valores, no la familia), ley
construida, organizacion medida en esta familia, no
inteligencia general; parche no aplicado hasta cierre 187
(web publica sigue antigua, vigilancia activa).
Siguiente pieza sin encolar: aplicar al cierre 187 junto
al web-libro y avisar a Antonio al verse online.

Correccion de diseno antes de medir (2026-12-31): los
rasgos llegaban a cos 8t y la ley usa h=9, irrepresentable;
ampliados a cos 12t (48 pesos, 96 B) y puerta revalidada
con MCP antes de medir. Clausulas de la puerta intactas.
