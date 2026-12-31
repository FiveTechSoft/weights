# Forma geométrica que evoluciona y gana complejidad 3D (2026-12-31)

**POSITIVO, todo con MCP** (`validate_plan` 17/17 antes de
construir, más `server_info` y `round_status` de solo lectura;
ronda 187 intacta, nada encolado, sin push).

Fácil: nueva demo en la web. Al abrir ya está en marcha: una
esfera lisa, sin organización, vive experiencias y sus 25
pesos (100 B) se reescriben en fórmula cerrada (ridge, sin
gradientes). La forma 3D gana complejidad con estructura: al
principio 17–19 armónicos pelean y es ruido; aprender los
ordena y apaga los que sobran hasta dejar exactamente los 5
de la ley oculta. Botones: pausar, vivir +10, renacer y ver
los pesos revueltos (la forma se deshace). Arrastre para girar.

| Experiencias | Deducción sellada | R² sellado | Armónicos efectivos | Relieve |
|---:|---:|---:|---:|---:|
| 0 | 15,5 % | −0,008 | 0 | 0,00 |
| 5 | 4,0 % | −12,62 | 17 | 1,45 |
| 20 | 32,5 % | 0,360 | 19 | 1,15 |
| 40 | 72,0 % | 0,832 | 14 | 0,93 |
| 80 | 100 % | 0,995 | 6 | 0,84 |
| 160 | **100 %** | **0,998** | **5** | 0,82 |

Sellado: 200 direcciones nunca vividas. Controles a igual
coste (100 B): revuelto R² −10,54, cero −26,55, base esfera
−0,008. Puerta declarada antes de medir, 9/9: R²≥0,95,
revuelto ≤0,2, organización final 100 % ≥90 % y creciente,
armónicos finales = los de la ley, determinismo 2/2, 150
frames de proyección 3D sin errores en node, página sin red
(11.734 B), núcleo incrustado verbatim, regeneración
byte-idéntica. Diseño ajustado antes de la medición formal
(grado 4 en vez de 3) para que la evolución fuera gradual y
visible; la puerta no se movió.

Vista previa privada actualizada: tarjeta «Forma geométrica
que evoluciona 3D» tras la de foto animada, 12 páginas
embebidas, hash de las 11 anteriores intacto verificado por
relectura.

Límite honesto: rasgos armónicos dados (descubre los valores,
no la familia), ley construida en miniatura, experiencias
simuladas declaradas; mecanismo de organización emergente
medida sellada, no inteligencia general. Parche sin aplicar a
la web pública; sin captura en navegador real en esta VM.

Artefactos: PLAN.md, core.js, build_page.py, verify.js,
update_preview.py, results.json, mcp_validate.py/json,
MCP-PROPUESTA.md y parche/docs/libro/forma-geometrica-3d.html.
