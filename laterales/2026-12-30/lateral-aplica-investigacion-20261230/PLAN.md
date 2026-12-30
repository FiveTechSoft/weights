# Lateral aplica investigacion 2026-12-30 a WSP-Lang+MCP 1.0

Antonio el 2026-12-30 21:00 CET: «Puedes aplicar todo lo que
nos sirva?» sobre la investigacion del 30 dic (MapWSP
fluidez sin transferencia arXiv:2612.45923, ForesightEdit
probar antes de escribir arXiv:2612.45929, ModuleFit
composicion jerarquica arXiv:2612.44671, mas el falso fallo
MCP hallado hoy en el portado sudoku: run_program ok=false
tras exito real por condition_number None en NanoWSP2).
Objetivo declarado por Antonio: completar WSP-Lang y MCP 1.0.
Esta pieza aplica en miniatura propia, sin copiar codigo de
terceros, las tres ideas utiles y prepara en scratch el
arreglo del falso fallo. Escala comun: **I =
(retenido_ood% - control_revuelto%) / bytes que viajan x
1000**, presupuesto de bytes a igual coste declarado entre
brazos (bytes que viajan contados enteros, piloto y
referencia incluidos donde se usen). metrica_secundaria:
retencion, coste piloto/referencia, rollback byte-exacto,
tests del parche; umbral de metrica secundaria en la puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto
(todo vive en scratch; el parche MCP se prepara en un clon
scratch del repo propio y no se aplica al repo hasta el
cierre de la 187), sin tocar roadmap,
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio antes de
medir: validate_plan kind='lateral' sobre este plan antes
de medir, mas server_info y round_status de solo lectura:
mcp. Checkpoint: results.json y evidencia MCP en
mcp_evidence.json. Presupuesto CPU segundos: semillas
declaradas, sellado disjunto de vida/piloto/referencia,
determinismo repetido. Parada declarada: no se ajustan
semillas, brazos ni umbrales tras ver resultados; veredicto
honesto. Retorno y correccion: si una clausula no cruza,
volver al ultimo positivo, cambiar una cosa con puerta
nueva declarada antes en PLAN-CORRECCION.md y repetir sin
mover esta puerta.

## Pieza A: puerta fluidez no es transferencia (MapWSP)

Mundo lineal declarado: entrada dim 32, ley verdadera w*,
etiqueta signo(w*.x). Dominio vida A: una senal espuria
correlaciona con la etiqueta; dominio sellado de
transferencia B: misma ley, correlacion espuria invertida,
ejemplos nunca vividos. Brazos a igual coste de bytes:
(1) edicion fluidez: ajustada solo a bajar el error en A
(incluye la senal espuria); (2) edicion ley: ajustada a la
ley invariante sin la senal espuria; (3) control_revuelto:
mismos bytes, pesos permutados; (4) constante. Puerta nueva
aplicada: una edicion solo se acepta si transferencia
sellada >= 90% y retencion en A >= 90%; la ganancia de
fluidez en A sola no acepta nada.

## Pieza B: probar antes de escribir (ForesightEdit)

20 ediciones candidatas delta sobre el mismo modelo base;
solo unas pocas ayudan, la mayoria danan. Brazo ciego:
elige por mayor norma/fluidez aparente sin probar. Brazo
vista previa: prueba cada candidata en un piloto declarado
(200 ejemplos, coste contado en bytes/etiquetas), restaura
siempre los pesos tras cada prueba (rollback byte-exacto
verificado por hash), y solo compromete la elegida por el
piloto. Controles: eleccion aleatoria y control_revuelto
de deltas, a igual coste. Sellado disjunto del piloto.

## Pieza C: composicion jerarquica (ModuleFit)

Cuatro especialistas, cada uno con tres niveles de modulo
(proyeccion, componente, bloque) y deltas que comparten
componente: sumar deltas elemento a elemento sobrepasa.
Brazo suma: W0 + suma de deltas. Brazo jerarquico: ajuste
cerrado secuencial proyeccion -> componente -> bloque
contra salidas de los especialistas en prompts de
referencia sin etiquetar (coste contado), sellado disjunto.
Controles: referencia revuelta (control_revuelto) y
constante/base sin fusionar, a igual coste de bytes.

## Pieza D: falso fallo MCP en scratch

Causa medida hoy: NanoWSP2 devuelve reg_condition, el
handler imprint_batch lee condition_number (None) y el
impresor formatea None:.2f, reventando tras escribir el
modelo: falso fallo. Arreglo en clon scratch: fallback
reg_condition/unreg_condition en el handler y guarda de
formato None en el impresor. Reproducir el crash antes,
verificar despues, tests dirigidos y ruff en el clon,
diff acotado. No se aplica al repo: espera cierre 187.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula:
1. MCP: validate_plan valido antes de medir, evidencia
   guardada; pieza D: crash reproducido antes del parche,
   ausente despues, tests dirigidos verdes y ruff limpio
   en el clon scratch, diff solo en los dos ficheros.
2. Fluidez: edicion fluidez gana en A (error baja >= 30%
   frente a base) pero transferencia sellada < 90% y la
   puerta la rechaza; edicion ley transferencia >= 90%,
   retencion A >= 90%, aceptada; control_revuelto <= 60%
   y constante <= 60% en transferencia.
3. Vista previa: sellado >= 90%, >= 20 puntos sobre el
   brazo ciego, retencion >= 90%, rollback byte-exacto
   20/20 pruebas, coste piloto declarado y contado.
4. Jerarquico: sellado >= 95% del oraculo especialista,
   retencion general >= 95%, >= 10 puntos sobre la suma
   de deltas; referencia revuelta por debajo del
   jerarquico.
5. I y determinismo identico declarados; veredicto honesto
   (veredicto) con limites: miniaturas lineales declaradas,
   no LLM real ni cifras de los papers reproducidas.

PARCIAL si cruzan al menos tres de las cuatro piezas con
controles en su sitio. NEGATIVO en otro caso. Riesgos: las
miniaturas prueban el mecanismo de la puerta, no la escala;
el piloto y la referencia cuestan y se cuentan; el parche
MCP en scratch no declara 1.0 hasta aplicarse al cerrar
187 con suite completa. Siguiente pieza sin encolar: aplicar
el parche al cierre 187 y puerta fluidez/transferencia en
el runtime real, solo si Antonio la lanza.
