# Propuesta MCP desde sudoku WSP-Lang (2026-12-30)

Uso real: validate_plan kind='lateral' 17/17 antes de
medir en plan y tres correcciones, server_info y
round_status de solo lectura, y check_program,
compile_program y run_program sobre el .wspl de cada
brazo en cada correccion (evidencia mcp_evidence.json).

Friccion encontrada, reproducida: con NanoWSP2,
run_program devuelve ok=false y returncode 1 aunque los
pasos salen ok y el modelo se escribe. Causa: el handler
de imprint_batch (engine/wsplang_ops.py) lee
batch_res.get('condition_number') y NanoWSP2
memit_imprint_batch devuelve unreg_condition y
reg_condition; engine/wsplang.py imprime
res.get('condition_number') con formato :.2f sobre None
y revienta tras ejecutar. Es un falso fallo tras exito
real, clase auditoria cierre 1.0 (la puerta dice mal
cuando algo salio bien; el simetrico de los falsos
exitos ya corregidos en scratch).

Propuesta sin encolar, entra solo si la cadena lo elige
al cerrar la 187 con el parche MCP ya verificado:
handler acepta condition_number o reg_condition, y la
impresion tolera None; test de contrato run_program
sobre imprint_batch NanoWSP2 con ok=true y modelo
escrito. Con ese arreglo, la correccion 1 de esta pieza
(100% sellado, 20/20) seria POSITIVA entera sin tocar
ninguna puerta.
