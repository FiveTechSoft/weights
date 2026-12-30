# Aplica investigacion 2026-12-30 (WSP-Lang+MCP 1.0)

**POSITIVO tras retorno y correccion, todo con MCP**
(`validate_plan` 17/17 antes de medir en plan, correccion
y cierre D, mas server_info/round_status; ronda 187
intacta, nada encolado, sin push). Antonio autorizo el
2026-12-30 21:30 CET ejecutar y probar el clon scratch:
la pieza D se cerro en clon somero de main `40af037`
con la misma puerta de PLAN.md clausula 1.

Facil: lo que sirve de la investigacion ya esta aplicado
como puerta propia. Sonar bien no es saber, probar antes
de escribir evita el dano, componer por niveles gana a
sumar a lo bruto, y la puerta ya no dice «fallo» cuando
el trabajo salio bien.

| Pieza | Resultado sellado | Control |
|---|---|---|
| A fluidez!=transferencia | fluidez gana 61,8% en A, transferencia 0% rechazada; ley 100% transferencia y retencion, aceptada | revuelto 52,7%, constante 50,4% |
| B probar antes de escribir | vista previa 99,77%, retencion 99,78%, rollback 20/20 | ciego -289,3%, revuelto 15,0% |
| C composicion jerarquica | jerarquico 98,23%, retencion general 100% | suma 77,03%, referencia revuelta -2,05% |
| D falso fallo MCP | crash reproducido en clon, ausente tras parche 2/2 | clon sin parche ok=false |

Pieza D en detalle: programa NanoWSP2 imprint_batch
(90 pares) ejecutado de verdad via MCP del clon
(check_program + run_program). Antes: pasos ok, modelo
escrito, pero run_program ok=false por TypeError
None:.2f al imprimir condition_number (NanoWSP2
devuelve reg_condition). Despues del parche
(fallback reg_condition/unreg_condition en
engine/wsplang_ops.py y guarda None en
engine/wsplang.py, diff 2 ficheros +7/-2): ok=true,
Condition Number 7800.69, identico en 2 repeticiones.
Tests dirigidos 12 passed (test_nanowsp2 +
round39_imprint_file), ruff limpio, suite completa en
el clon: 3028 passed, 28 skipped, 323 subtests y
1 failed declarado: test_record_v6 sha_at_commit pide
el commit 6ba876c, ausente en clon somero; ajeno al
parche, mismo caso deseleccionado en el cierre 1.0.

I=358,7 en A (132 B). Piloto B: 200 ejemplos contados
(26.400 B). Referencia C: 400 prompts contados (38.400 B).
Determinismo identico repetido.

Principal NEGATIVO honesto: A fluidez con acceso a toda la
entrada aprendia la ley (transferencia 99,95%), B rollback
por resta 1/20 bits, C retencion general -173,2 con
dominios solapados. Correccion de una cosa por pieza,
misma puerta: atajo espurio solo, restaurar copia guardada,
dominios especialista/general disjuntos declarados.

Limites honestos: miniaturas lineales declaradas, no LLM
real ni cifras de los papers; A transferencia 0% es el
extremo del atajo puro; B la eleccion aleatoria cayo por
azar en una candidata buena (control debil, ciego y
revuelto si separan); C retencion 100% por dominios
disjuntos, no prueba retencion con solape. El parche D
esta probado en clon scratch, no aplicado a main: entra
al cierre 187 trasplantado con suite completa, y no
declara 1.0 por si solo.

Siguiente sin encolar: aplicar el parche D junto al
parche Integra 1.0 al cierre 187.
