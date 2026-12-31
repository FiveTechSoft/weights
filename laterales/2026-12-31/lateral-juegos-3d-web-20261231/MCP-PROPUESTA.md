# Propuesta MCP (lateral juegos 3D web, 2026-12-31)

Friccion observada: `validate_plan` valida el plan, pero no
hay herramienta que verifique que el nucleo incrustado en
una pagina dinamica es identico al nucleo medido en node.
Aqui se hizo a mano con marcadores CORE-BEGIN/CORE-END y
hash SHA-256 por pagina.

Propuesta: herramienta `check_page_core` que reciba ruta de
pagina y de nucleo, extraiga el bloque entre marcadores y
devuelva hash de ambos e igualdad, sin ejecutar la pagina.
Asi «lo que se ve es lo que se midio» queda comprobable
desde el MCP en cada ejemplo dinamico del libro.
