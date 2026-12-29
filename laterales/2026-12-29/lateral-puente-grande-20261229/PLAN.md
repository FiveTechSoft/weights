# Lateral puente grande: palabras manteniendo coherencia (2026-12-29)

Antonio el 2026-12-29 09:51 CET: modelo más grande usando
palabras y manteniendo coherencia. Escalar el puente de
palabras (50 palabras, POSITIVO 4/4, OOD 98,63% en 92 B)
a 200 y 800, midiendo si la coherencia se mantiene.
Definición operativa: **I = (retenido_ood% −
control_revuelto%) / bytes que viajan × 1000**.
Retorno y corrección: si una cláusula no cruza, volver al
último positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, más server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas por
escala y régimen, determinismo repetido. Parada declarada:
no se ajustan semillas, vocabulario, ley, tareas ni
umbrales tras ver resultados; veredicto honesto. Riesgos
declarados abajo.

## Escalas y regímenes declarados

Misma forma del puente: plantillas de categoría («X es de
metal», «X es una persona») atan palabra a símbolo contando,
frases de acción enseñan qué categorías admite cada verbo,
gramática compone con concordancia. Ley oculta igual:
verbos admiten categorías de objeto y de lugar concretas;
un miembro de cada categoría admitida nunca aparece con
cada verbo (par retenido): generalizar exige el símbolo.

Vocabulario por composición declarada: raíces españolas
reales por categoría (sujetos persona/animal, objetos
papel/metal/comida/bebida/naturaleza, lugares
contenedor/hogar/lectura/aire/mueble, adjetivos, verbos) y,
para crecer, calificativos reales (color, tamaño) que
forman expresiones distintas («llave roja», «caja grande»)
con el mismo símbolo de su raíz. Escalas: 50, 200 y 800
palabras/expresiones en total entre todos los huecos.

Dos regímenes de vida, misma ley y tareas:
- vida proporcional: frases de categoría por palabra y
  frases de acción escalan con el vocabulario, vida por
  símbolo constante (como el puente: ~12 acciones por
  palabra de contenido).
- vida fija: el presupuesto del puente (600 acciones y
  frases de categoría solo para una fracción) repartido
  entre más palabras: vida por símbolo cae al crecer.
Dónde rompe se lee comparando regímenes por escala.

Brazos: candidato símbolos+gramática; control_revuelto
mismos bytes con ataduras permutadas dentro de cada hueco;
tabla memorizada de frases exactas; constante.

Tareas selladas retenido_ood por escala y régimen:
- generación: intención (sujeto, verbo, categoría objeto,
  categoría lugar), componer frase nueva lícita con pares
  retenidos, nunca vivida. 300 por semilla.
- juicio: 300 frases nuevas con sentido y 300 con una
  violación (objeto, lugar, sujeto o concordancia);
  acierto equilibrado.
retenido_ood media de generación y juicio.
metrica_secundaria: rechazo fuera de mundo (100 frases con
palabras desconocidas) y comprensión (200 frases nuevas); umbral de metrica secundaria declarado en la cláusula 3 de la puerta.

Presupuesto de bytes a igual coste: bytes que viajan: ataduras empaquetadas 5 bits por palabra
(categoría+género), matrices de compatibilidad y gramática
declaradas; el léxico compartido se reporta aparte y no
entra en I, como en el puente.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias
de 10 semillas:
1. vida proporcional: retenido_ood >= 90% en 200 y en 800
   (generación y juicio por separado >= 85% en ambas).
2. control_revuelto y tabla <= 65% en 200 y 800
   proporcional; I > 0 en ambas escalas.
3. rechazo fuera de mundo >= 95% en 200 y 800.
4. dónde rompe identificado: vida fija en 800 cae >= 20
   puntos bajo vida proporcional en 800, o se declara que
   no rompe con ese presupuesto.
PARCIAL si cláusulas 1 y 3 cumplen. NEGATIVO en otro caso.
Determinismo repetido cifras idénticas salvo cpu_seconds.
Veredicto honesto (veredicto). Riesgos: plantillas,
categorías con nombre, calificativos y morfología dados
(forma dada); valores y compatibilidades descubiertos;
expresiones compuestas comparten símbolo de raíz, así que
800 no son 800 raíces independientes; mundo cerrado, no
español abierto ni LLM real; sin gradiente, sí experiencia
contada. Siguiente pieza sin encolar: raíces independientes
a gran escala y categorías sin nombre, si la cadena elige.
