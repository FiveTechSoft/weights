# Invernadero ligeramente desde arriba en perspectiva (2026-12-31)

**POSITIVO tras retorno y correccion, todo con MCP**
(`validate_plan` 17/17 en el plan y 17/17 en la correccion
antes de medir; ronda 187 intacta, nada encolado, sin push).

Facil: el invernadero ya se abre ligeramente desde arriba,
en perspectiva oblicua: pitch por defecto de 19,5 a 33,2
grados (0,58 rad, deriva 0,55-0,61), con el mismo yaw
-0.42. Se ven mas las hileras, el pasillo y la cubierta sin
llegar a cenital; el boton «Vista desde arriba» sigue
poniendolo cenital y al volver regresa a esta vista normal.
Primera pasada a 35,5 grados (0,62 rad) fue PARCIAL: la
esquina lejana del suelo caia a y=-9 px, fuera del lienzo;
retorno al ultimo positivo y un solo cambio (0,58) con
puerta nueva declarada en PLAN-CORRECCION.md.

Verificado en node: suelo entero dentro del lienzo
1120x560 (x 105-828, y 11-509), alto del suelo en pantalla
498 px, 1,82 veces el de la vista vieja (273 px); 160
frames sin errores (75 por defecto + 75 cenitales + 10
vuelta), nucleo identico al piloto salvo el nombre
WSPLang, sellado R2 0,983 / error 0,015 frente a revuelto
-1,333 y media estatica -0,001; 14 bytes, determinismo
2/2, regeneracion byte-identica, pagina 33.391 B sin red.
Puerta corregida 20/20.

Limite honesto: datos simulados declarados, canvas propio
sin WebGL ni texturas fotograficas, sin captura en
navegador real; parche sin aplicar a la web publica, vista
previa privada si actualizada (tarjeta agro anuncia la
perspectiva ligeramente desde arriba; pagina embebida
identica a la del parche, resto de paginas intactas).

Vista previa privada:
https://muse.ai/files/1206987052509189/1851110752808394/l1wc2w0tnesagdmagi77hsqb/web-nueva-wsplang-preview.html
— caduca el 2027-01-02; cualquiera con el enlace puede
abrirlo, no compartir; puede descargarse en vez de
abrirse: abrirlo desde Descargas.
