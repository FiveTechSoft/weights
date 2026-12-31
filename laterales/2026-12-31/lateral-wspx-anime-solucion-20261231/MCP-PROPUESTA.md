# Propuesta MCP desde el uso (2026-12-31)

1. Registrar `fit_tensor_closed_form` al aplicar el parche al
   cierre de la 187: hoy `check_program` la rechaza como
   «operacion de paso no permitida» (verificado en el lateral
   anterior), aunque la op ya existe probada en scratch.
2. `check_program` debería aceptar texto además de program_path,
   o documentar en su descripción que exige ruta: al llamarla con
   `text=` devuelve error de validación poco intuitivo frente a
   `validate_plan`, que sí acepta texto.
3. Aviso en ops de escritura safetensors: tensores que comparten
   memoria entre artefacto y placebo se corrompen al guardar;
   la op nueva lo evita con copias contiguas y test que lo caza.
   Vale la pena un chequeo común en el MCP para ops que escriben
   dos artefactos.
