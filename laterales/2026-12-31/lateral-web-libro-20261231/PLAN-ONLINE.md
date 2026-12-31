# Addenda puerta: probar cualquier ejemplo online (2026-12-31)
Antonio anade: el libro online debe permitir probar cualquier
ejemplo online. Honestidad tecnica medida: NanoWSP importa
torch+safetensors (engine/nanowsp_runtime.py), GitHub Pages es
estatico y Pyodide no trae torch: ejecutar en el navegador
sin backend seria falso. Niveles declarados por ejemplo:
A nube CPU 1 clic (Codespaces con .devcontainer del parche,
o Colab con notebook del repo): NanoWSP y canonicos.
B verificable online sin modelo: --check/--plan en la nube A.
C requiere backend/modelos (GGUF/safetensors grandes, GPU):
no se promete online; comando exacto + salida esperada +
motivo. Puerta anadida, umbral_numerico: 100% de programs/*.wspl
+ canonicos clasificados A/B/C con comando y ruta online o
motivo C; 0 ejemplos C etiquetados como ejecutables en
navegador; canonicos 00-03 y create_nanowsp en nivel A/B;
enlaces internos rotos 0; sincronia --check igual que PLAN.md.
Controles: control_revuelto y constante de PLAN.md siguen;
brazos a igual coste, presupuesto de bytes contados,
retenido_ood = mutacion sellada, metrica_secundaria tiempo,
checkpoint results.json, mcp validate_plan antes de medir,
sin_push, nada_encolado, sin_tocar_cadena, ronda 187 intacta,
riesgos y parada como PLAN.md, veredicto honesto.
sin commit ni push por el agente lateral; nada encolado a la
cadena; la cadena elige; sin tocar la ronda en curso ni la
cadena; umbral de metrica secundaria declarado: generacion
<= 60 s y navegacion >= 95%.
