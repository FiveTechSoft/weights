# Cierre acelerado ronda 187 + parches (2026-12-31)

Antonio el 2026-12-31: «hazlo» (cerrar 187 con veredicto
honesto y aplicar parches ya para que la web se actualice).
Hecho medido al empezar: la ronda 187 ya estaba medida el
2026-12-24 (round187/results187.json, 7080 pruebas, suite
3041 en verde) con veredicto NEGATIVO bajo su puerta
pre-declarada: deriva larga heredero 80,0 % y fresh 88,3 %
frente a 90 %, dolores 9,88/10,25 frente a 10; todo lo
demas cruza, nivel 5 91,08 y vieja heredero 90,0 %. No se
re-mide ni se mueve esa puerta: se cierra con ese veredicto
honesto y se trasplanta sobre el main actual
(c99f66b al empezar, verificado por ls-remote).

Piezas a aplicar en clon scratch sobre main actual, en orden:
1. Ronda 187: engine/nano_heir_graded_hurt_bonus_bit.py,
   su test, nota spec 0.7 §9.151, entrada WSP-LANG.md y
   mejora MCP de la ronda (validate_plan no_tocar_ajeno).
2. Integra 1.0 (lateral-cierre10-integra-20261230/
   integra10.patch): cierre 1.0 + parche MCP + roadmap §28.
3. Falso fallo MCP NanoWSP2 (lateral-aplica-investigacion).
4. imprint dual (lateral-revision-libro-p0p2-20261231/
   imprint-dual.patch).
5. Web libro + ejemplos dinamicos + menu profesional +
   pilotos por categoria: espejos parche/ de los laterales
   web-libro, ajedrez-web, go, rubik, sudoku-web, mundo3d,
   calidad-mundo3d, menu-web, geometria-viva, musica-viva y
   pilotos-categorias, en orden cronologico; generar
   docs/libro con scripts/build_book_site.py y --check.
6. .devcontainer y notebook de probar online (web-libro).

Sin tocar workflows, sin tocar
tests/test_wsplang_model_fails.py (hash tests),
data/nanowsp_key.npz intacto y fuera del staging,
sin_push, sin commit en el repo principal, nada_encolado.
MCP real del repo (engine/wsplang_mcp_server.py) usado por
stdio con validate_plan kind='lateral' antes de medir, mas
server_info y round_status de solo lectura: mcp.
Checkpoint: results.json. Presupuesto CPU segundos: 3600
maximo (suite completa). Presupuesto de bytes: staging
solo texto UTF-8, sin binarios ni caches.
Parada declarada: no se ajustan umbrales tras ver
resultados; veredicto honesto (veredicto).
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

Diseno de verificacion: retenido_ood = suite completa del
repo trasplantado (tests nunca usados para ajustar los
parches en este cierre) mas --check de la web generada.
Controles a igual coste: control_revuelto = main actual sin
parches (web antigua, marcadores libro 0) y constante =
declarar 1.0 sin aplicar nada. Metrica: tests en verde y
marcadores web presentes. metrica_secundaria: enlaces rotos
en la web generada. Umbral_numerico: suite exit 0 con fallos = 0, enlaces
rotos = 0, marcadores web >= 3, falsos exitos = 0.
umbral de metrica secundaria declarado: enlaces rotos <= 0.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo:
1. Clon de main actual + piezas 1-6 aplicadas sin conflicto
   sin resolver; git diff --check limpio.
2. Suite completa en verde (exit 0; saltados declarados
   permitidos, 0 fallos) y ruff limpio en ficheros tocados.
3. Web generada: build_book_site --check exit 0, marcadores
   libro/Codespaces/Colab y paginas dinamicas presentes,
   enlaces rotos = 0.
4. Falsos exitos 1.0: --plan invalido exit != 0 y MCP
   compile_program ok=false (sonda del integra).
5. Staging push preparado (paths + nul, identidad SHA-256
   verificada) sin workflows, sin hash tests, sin
   data/nanowsp_key.npz, sin binarios; sin empujar.
PARCIAL si cruzan 1 y 5 pero suite o web fallan en algo
acotado y declarado. NEGATIVO en otro caso.
Riesgos: parches de dias distintos pueden chocar entre si;
la suite completa tarda ~25 min; CI timeout 45 sigue
bloqueado por permiso GitHub App (workflows no se tocan);
1.0 no se declara si alguna clausula falla.
Siguiente pieza sin encolar: el agente principal empuja el
staging con tarjeta de Antonio, avisa a la otra Muse antes
y despues, y la vigilancia web cada 10 minutos confirma.
