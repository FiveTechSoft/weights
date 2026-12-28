# Lateral auditoría WSPLang ChatGPT (2026-12-28)

Antonio trae auditoría externa 2026-12-28 23:47 CET y pide
verificar cada hallazgo P1/P2 contra código real local/remoto:
1) CLI --plan éxito con programa inválido; 2) OPS_ALLOWED /
IMPLEMENTED_OPS / OP_HANDLERS y skipped con éxito; 3) stubs
leace_erase/surprise_fwp CLI vs API; 4) selección heurística
de modelo; 5) esquemas de argumentos incompletos; 6)
max_delta_norm = max_abs. Fuera de la cadena, sin tocar la
ronda 187, sin commit ni push, nada encolado, sin tocar
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real por stdio con
validate_plan kind='lateral' antes de medir, más server_info
y round_status solo lectura; fricción MCP anotada como
propuesta sin tocar repo. Checkpoint: results.json.
Presupuesto de bytes: bytes leidos del clon remoto somero;
CPU segundos, sin modelos ni pesos.

Método: clon somero del remoto main (HEAD verificado) en
scratch, lectura estática con líneas exactas + reproducción
ejecutable mínima de cada afirmación cuando sea posible sin
modelos (programas .wspl inválidos, stub, op sin handler
simulada en copia scratch). Brazos de comparación: brazo
auditoría (lo afirmado) vs brazo código (lo medido); control
constante sin cambio: programa válido debe seguir éxito;
control_revuelto: op inventada/permutada no debe cruzar;
retenido_ood: programas no vistos en la auditoría (variantes
propias) para no ajustar a sus ejemplos. Métrica secundaria:
fracción de hallazgos reproducidos, metrica secundaria
declarada. Exactitud de veredicto por hallazgo: confirmado /
parcial / falso con evidencia de línea y salida.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula:
1. Los 6 hallazgos clasificados con evidencia ejecutable o
   de línea en el remoto actual: 100% clasificados.
2. Si hay hallazgos reales P1 (falso éxito), corrección
   mínima en scratch (copia, no repo): registro único /
   inventarios automáticos + tests de contrato que fallen
   antes y pasen después: >= 90% de falsos éxitos cerrados
   en la copia, control constante válido sigue éxito.
3. Determinismo: repetir inventarios da cifras idénticas.
PARCIAL si solo inventarios sin corrección que cierre.
NEGATIVO si no se puede verificar contra remoto.
Veredicto honesto (veredicto). Parada declarada (parada):
no se toca el repo ni la cadena; si corrección no cierra,
retorno y corrección una cosa cada vez hasta positivo o
3 correcciones, puerta nueva antes de cada una.
Riesgos: clon somero sin historia; local desincronizado
(ronda 68 + sucio 187) no es fuente, manda remoto;
ejecutar CLI del clon es código propio del proyecto, sin
modelos; auditoría estática puede citar líneas ya movidas.
Siguiente paso sin encolar según veredicto.
