# Configuración MCP para WSP-Lang

## Cambios realizados

### 1. Desactivado: wsp-challenge
- Archivo: `engine/wsp_mcp_server.py` (ya no se usa)
- Herramientas removidas del config: `run_challenge`, `inspect_feedback`, `experiment_history`, `sell_holdout`, `record_verdict`, `engine_status`

### 2. Activado: wsplang
- Archivo: `engine/wsplang_mcp_server.py` (nuevo)
- Config en: `opencode.json`

## Herramientas MCP de WSP-Lang

### compile_program(program_path)
Compila y valida un programa WSP-Lang (.wspl). Devuelve el plan estructurado, pasos validados, y manifiesto de ejecución.

**Ejemplo:**
```python
compile_program("retos/wsplang/example.wspl")
```

### list_programs()
Lista los programas WSP-Lang disponibles en `retos/wsplang/`. Devuelve lista de programas `.wspl` y manifiestos `.manifest.json`.

### get_manifest(program_name)
Obtiene el manifiesto de un programa WSP-Lang compilado. Lee de `retos/wsplang/{program_name}.manifest.json`.

### validate_syntax(text)
Valida sintaxis WSP-Lang sin compilar. Devuelve errores de validación si los hay. Útil para desarrollo interactivo.

### get_spec()
Devuelve la especificación WSP-Lang 0.1 completa (tipos, primitivas, sintaxis) desde `WSP-LANG.md`.

## Estructura del repositorio

```
/home/antonio/weights/
├── engine/
│   ├── wsplang_mcp_server.py    # Servidor MCP (nuevo)
│   └── wsplang.py                # Parser + runtime (existente)
├── retos/
│   └── wsplang/
│       ├── example.wspl          # Programa de ejemplo (nuevo)
│       └── *.manifest.json       # Manifiestos compilados
├── WSP-LANG.md                   # Especificación del lenguaje
└── opencode.json                 # Config MCP actualizado
```

## Uso

El servidor MCP se inicia automáticamente cuando opencode lo necesite. Para probar manualmente:

```bash
cd /home/antonio/weights
source .venv/bin/activate
python3 engine/wsplang_mcp_server.py
```

El servidor usa stdio para comunicación con opencode.

## Parser WSP-Lang (estado actual)

El parser MVP actual tiene limitaciones conocidas:
- Solo reconoce secciones al nivel 0 (sin indentación)
- Solo valida algunas operaciones: `intervene` con ops permitidas
- Las demás secciones se marcan como "ignuradas" pero no bloquean la compilación
- El programa debe empezar con `experiment <nombre>` en la primera línea sin indentación

Ejemplo mínimo válido:
```
experiment mi_experimento

intervene:
    project_out(direction)
```

## Próximos pasos

1. **Mejorar parser**: Soportar indentación correcta y más secciones
2. **Agregar validación de tipos**: Verificar que las operaciones tienen los tipos correctos
3. **Integrar con challenge.py**: Conectar las intervenciones con el sistema de retos
4. **Ejecutar experimentos**: Usar el runtime para ejecutar los programas compilados