# Propuesta MCP desde esta lateral (sin tocar el servidor)

1. `validate_plan kind='lateral'` validó 17/17 un plan cuya mezcla
   elegida en validación puede dar peso 0,0 a un componente,
   haciendo imposible su cláusula de ablación (pasó con vectores en
   el antecedente y con copia aquí). Propuesta: exigir declarar qué
   ocurre si un componente recibe peso cero en validación — retirar
   la pieza, peso mínimo declarado, o ablación con renormalización
   forzada — antes de medir.
2. El validador con el python del sistema falló sin salida (falta el
   módulo `mcp`); con el venv del repo funcionó. Propuesta: que el
   error de arranque del servidor sea una línea legible o que la
   documentación de setup nombre el intérprete exacto.
3. Exigir declarar reasignación de presupuesto entre componentes
   (aquí copia top-96→top-40 financió vectores dim 8) y ancla de
   constante con su protocolo, para que «misma puerta» sea auditable.
