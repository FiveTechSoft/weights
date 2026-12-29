# Propuesta MCP desde lateral Falcon (2026-12-29)

Uso real: validate_plan kind='lateral' 17/17 en PLAN.md y
en PLAN-CORRECCION.md, mas server_info y round_status,
antes de medir. Fricciones y mejora propuesta, sin aplicar
al repo en esta lateral (ronda 187 intacta):

1. Control isomorfo: permutar coordenadas de la clave al
   escribir y al leer no destruye la asociacion, solo
   renombra dimensiones; el control revuelto dio 100% en
   el principal. Propuesta: validate_plan podria avisar
   si el plan describe el control revuelto como permutacion
   consistente escritura+lectura, y sugerir permutar solo
   al leer o permutar columnas del artefacto tras la vida.
2. La clausula bytes del validador acepta «igual bytes» o
   «presupuesto de bytes» pero no «bytes que viajan» a
   secas, que es la frase de la casa. Propuesta: anadir
   «bytes que viajan» a los patrones aceptados.
