# Invernadero vista desde arriba (2026-12-31)

**POSITIVO, todo con MCP** (`validate_plan` 17/17 antes de
construir; ronda 187 intacta, nada encolado, sin push).

Fácil: el invernadero ya se puede ver desde arriba. Antes el
arrastre se paraba a 60°; ahora llega a 87° (pitch 1.52 rad),
casi cenital. Hay además un botón «Vista desde arriba» sobre
la animación que pone el plano entero apaisado (636×497 px
dentro del lienzo 1120×560, esquinas con margen) y al
pulsarlo otra vez vuelve a la vista normal. En vista alta el
fondo pasa a campo visto desde arriba (sin cielo ni montañas
tapando), la pantalla térmica se hace más transparente y el
primer plano desenfocado desaparece: se ven hileras, pasillo,
cubierta de cristal con arcos y correas.

Verificado en node: 160 frames sin errores (75 normales +
75 cenitales con el botón real + arrastres extremos),
núcleo idéntico al piloto (salvo el nombre WSPLang en un
comentario), sellado R² 0,983 / error 0,015 frente a
revuelto −1,333 y media estática −0,001; 14 bytes,
determinismo 2/2, regeneración byte-idéntica, página
34.273 B sin red. Puerta 17/17.

Límite honesto: datos simulados declarados, canvas propio
sin WebGL ni texturas fotográficas, sin captura en
navegador real; parche sin aplicar a la web pública, vista
previa privada sí actualizada (tarjeta agro anuncia la
vista cenital; página embebida idéntica a la del parche).

Vista previa privada:
https://muse.ai/files/1206987052509189/1685170149769020/8ooy4vpsq038gjj8mg7nf38f/web-nueva-wsplang-preview.html
— caduca el 2027-01-02; cualquiera con el enlace puede
abrirlo, no compartir; puede descargarse en vez de
abrirse: abrirlo desde Descargas.
