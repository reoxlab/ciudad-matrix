# Ciudad Matrix v0.1.0

Ciudad procedural de Reox Lab, con 49 torres de caracteres, árboles en calles y azoteas, una carretera curva y cuatro autos con carrocería y rutas elípticas. La semilla 307 fija la distribución y la altura de las torres. La referencia visual se tomó del reel de Neil Richard. La geometría, la animación y el código son propios.

Se usa render por software con NumPy y pygame. En Magi, ModernGL no pudo inicializar el contexto EGL sin pantalla. Se registró `eglInitialize failed (0x3001)` tras errores de permisos al abrir `/dev/dri/renderD128` y `/dev/dri/card1`. NumPy calcula la cámara, la perspectiva y la proyección. pygame dibuja polígonos y caracteres en memoria, sin abrir una ventana. FFmpeg codifica H.264 sin pista de audio.

## Render en Magi

Se requiere el entorno Python 3.11 indicado, FFmpeg y la fuente Montserrat instalada en `~/.fonts/Montserrat-Variable.ttf`. Los comandos se ejecutan desde la raíz del repositorio.

```sh
/home/rixuko/venvs/autodromo/bin/python src/city.py ../ciudad-matrix-9x16.mp4
/home/rixuko/venvs/autodromo/bin/python -m pytest
```

`LOOP_SECONDS = 52.0` en `src/city.py` fija la duración del ciclo completo a 24 cuadros por segundo, en 1080 × 1920 píxeles y formato vertical 9:16.

| Intervalo (s) | Plano |
| --- | --- |
| 0–1.4 | Cero verde sobre negro |
| 1.4–4 | Título y subtítulo dorado y verde pálido |
| 4–8 | Terminal de Reox Lab y código real de la proyección |
| 8–20 | Avance por el cañón de torres que se construyen carácter por carácter |
| 20–26 | Ascenso de la mirada por una fachada |
| 26–38 | Desplazamiento aéreo hacia la cuadrícula, la carretera y los autos |
| 38–45 | Vista cenital durante la formación de la torre focal |
| 45–52 | Ciudad completa y lema «Ciencia y tecnología sin humo» |

La suite comprueba las matrices contra valores calculados a mano (incluido fov 50 y la vista vertical), la saturación de la interpolación, la geometría de las parcelas, la posición de los árboles, las mallas y rutas de los autos, los extremos de cada plano de cámara, la paleta y la fuente, y un cuadro de prueba del render. La prueba de vídeo codifica medio segundo de la toma aérea a resolución nominal y 4 cuadros por segundo. Se verifican la resolución, la duración de la muestra y la ausencia de audio mediante ffprobe. La duración del MP4 completo se mide por separado.
