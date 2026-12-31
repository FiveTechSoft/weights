# Propuesta MCP (sin encolar)

`validate_plan` aceptó las cuatro puertas (principal y tres
correcciones, 17/17 cada una) antes de medir. Fricción: nada
en el plan registra qué pieza de la serie es la vigente; un
campo `supersedes` en validate_plan ayudaría a auditar
retorno y corrección sin leer todos los PLAN*.md.
