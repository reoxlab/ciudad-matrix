"""Render sin pantalla y montaje vertical de Ciudad Matrix."""

import argparse
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
import pygame

from scene import HERO, generate_city, look_at, perspective, road_center, smoothstep

LOOP_SECONDS = 52.0
WIDTH, HEIGHT, FPS = 1080, 1920, 24
COAL = (19, 19, 21)
GOLD = (204, 167, 87)
GREEN = (83, 255, 151)
PALE = (181, 230, 195)
WINE = (128, 0, 30)
GLYPHS = "0101010011ABCDEF{}[]+-<>"
FONT_PATH = Path.home() / ".fonts/Montserrat-Variable.ttf"
CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
CAR_FACES = ((0, 1, 6, 5), (1, 2, 7, 6), (2, 3, 4, 7), (4, 5, 6, 7))


def camera(seconds):
    """Devuelve (posición, objetivo) de cámara en unidades de escena para el segundo dado.

    seconds es el instante dentro del ciclo, en segundos. Devuelve una tupla
    de dos arreglos de NumPy de 3 componentes: la posición del ojo y el punto
    al que mira. Cada plano tiene sus propios extremos y una interpolación
    suave (smoothstep) entre ellos; los cambios de plano son cortes en los
    segundos 20, 26, 38 y 45. Para seconds menor que 8 devuelve el inicio
    del primer plano y para seconds igual a 52, el final del último.
    """
    shots = (
        (8, 20, (0.3, 4.2, 52), (-1, 6.2, 10), (0, 9, 19), (1, 14, -16)),
        (20, 26, (0, 5, 17), (1, 10, 20), (-6, 14, 9), (-9, 53, 9)),
        (26, 38, (156, 151, 205), (48, 73, 67), (-2, 13, 8), (-15, 37, -4)),
        (38, 45, (9, 149, 9.6), (9, 105, 9.2), (9, 0, 9), (9, 0, 9)),
        (45, 52, (-151, 121, 213), (-174, 139, 234), (0, 15, 6), (0, 15, 6)),
    )
    for start, end, eye_a, eye_b, aim_a, aim_b in shots:
        if seconds < end or end == LOOP_SECONDS:
            u = smoothstep(start, end, seconds)
            return ((1 - u) * np.array(eye_a) + u * np.array(eye_b),
                    (1 - u) * np.array(aim_a) + u * np.array(aim_b))


@lru_cache(maxsize=48)
def font(size, mono=False):
    """Devuelve una fuente pygame de size píxeles, con variante de terminal.

    size es el alto en píxeles y mono selecciona la fuente monoespaciada de
    terminal (False usa Montserrat en negrita). Devuelve un objeto
    pygame.font.Font. Supone que el archivo Montserrat está instalado en
    Magi (FONT_PATH) cuando mono es False; con mono True usa la fuente del
    sistema "dejavusansmono". Los resultados se cachean (48 entradas).
    """
    if mono:
        return pygame.font.SysFont("dejavusansmono", size)
    face = pygame.font.Font(FONT_PATH, size)
    face.set_bold(True)
    return face


@lru_cache(maxsize=2400)
def glyph(character, size, tone):
    """Devuelve la superficie del carácter a size píxeles y tono discreto.

    character es un solo glifo, size su alto en píxeles y tone un entero de
    0 a 4 que elige el verde (0 el más oscuro, 4 el más claro). Devuelve
    una pygame.Surface con el carácter ya dibujado. Si tone sale de 0..4
    lanza IndexError; los resultados se cachean (2400 entradas) para no
    redibujar el mismo glifo.
    """
    colors = ((23, 101, 65), (37, 152, 88), (53, 203, 113), GREEN, (179, 255, 207))
    return font(size, True).render(character, True, colors[tone])


class Renderer:
    """Proyecta la escena 3D y compone los rótulos sobre una superficie RGB."""

    def __init__(self, width, height):
        """Prepara el lienzo de width por height píxeles y la geometría fija.

        Ambos tamaños son positivos. Las fachadas almacenan una muestra por
        celda para revelar los caracteres en un orden determinista.
        """
        pygame.font.init()
        self.width, self.height = width, height
        self.surface = pygame.Surface((width, height))
        self.projection = perspective(width / height)
        self.towers, self.trees, self.cars = generate_city()
        self.faces = []
        rng = np.random.default_rng(1701)
        for tower in self.towers:
            base = CORNERS * tower.half + [tower.x, tower.z]
            rows = int(tower.height / 1.65)
            columns, levels = np.meshgrid(np.linspace(.08, .92, 7), np.linspace(1.1, tower.height - .8, rows))
            for side in range(4):
                a, b = base[side], base[(side + 1) % 4]
                xz = a + columns.ravel()[:, None] * (b - a)
                points = np.column_stack((xz[:, 0], levels.ravel(), xz[:, 1]))
                self.faces.append((tower, side, a, b, points, rng.integers(0, len(GLYPHS), len(points)),
                                   rng.random(len(points)) * .45))
        self.road = []
        for x in np.arange(-77, 77, 2.5):
            segment = np.array([x, x + 2.5, x + 2.5, x])
            for offsets, color in (
                ([-4.6, -4.6, 4.6, 4.6], (15, 37, 31)),
                ([-4.5, -4.5, -4.28, -4.28], (38, 129, 89)),
                ([4.28, 4.28, 4.5, 4.5], (38, 129, 89)),
                ([-.12, -.12, .12, .12], (107, 132, 95)),
            ):
                if offsets[0] == -.12 and round((x + 77) / 2.5) % 2:
                    continue
                self.road.append((np.column_stack((segment, np.zeros(4), road_center(segment) + offsets)), color))
        self.source = Path(__file__).with_name("scene.py").read_text().splitlines()
        start = self.source.index("def perspective(aspect, fov=50):")
        self.code = [self.source[start], *self.source[start + 6:start + 14]]

    def size(self, pixels):
        """Escala pixels de diseño según el ancho del lienzo y devuelve un entero.

        pixels es una medida en píxeles de diseño (lienzo de 1080 de ancho).
        Devuelve el entero redondeado y como mínimo 1, para que ningún
        tamaño se anule al renderizar a menor resolución.
        """
        return max(1, round(pixels * self.width / WIDTH))

    def label(self, value, pixels, color, x, y, mono=False, center=False):
        """Dibuja value en coordenadas x, y normalizadas, con tamaño de diseño.

        value es el texto, pixels su alto en píxeles de diseño y color una
        tupla RGB. x e y van en [0, 1] respecto al ancho y alto del lienzo.
        center centra horizontalmente el texto en x y mono selecciona la
        fuente de terminal. No devuelve nada; la operación modifica el lienzo.
        """
        item = font(self.size(pixels), mono).render(value, True, color)
        self.surface.blit(item, (round(x * self.width - (item.get_width() / 2 if center else 0)),
                                 round(y * self.height)))

    def view_points(self, points):
        """Convierte puntos N×3 de escena a coordenadas de la cámara actual.

        points es un arreglo N×3 en unidades de escena. Devuelve un arreglo
        N×3 en coordenadas de cámara (z negativa hacia delante). Requiere
        que self.view ya esté fijado por world(); si no, usa el de la toma
        anterior.
        """
        return points @ self.view[:3, :3].T + self.view[:3, 3]

    def project(self, points):
        """Devuelve posiciones en píxeles para puntos de cámara delante del plano cercano.

        points es un arreglo N×3 en coordenadas de cámara. Devuelve un
        arreglo N×2 con las posiciones en píxeles del lienzo. Supone que
        todos los puntos tienen z menor que -0.25 (delante del plano
        cercano); con z en cero o positiva la división no tiene sentido.
        """
        scale = np.array([self.projection[0, 0], -self.projection[1, 1]])
        return (points[:, :2] * scale / -points[:, 2:3] + 1) * [self.width / 2, self.height / 2]

    def polygon(self, points, color, outline=0):
        """Recorta un polígono de escena contra el plano cercano y lo dibuja.

        points contiene vértices ordenados en unidades de escena, color es
        una tupla RGB y outline es el ancho en píxeles, con cero para
        relleno. No devuelve nada. Si todos los vértices quedan detrás del
        plano cercano (0.25) no dibuja nada; si solo algunos, recorta el
        polígono por interpolación lineal antes de proyectar.
        """
        vertices = self.view_points(np.asarray(points))
        depths = -vertices[:, 2]
        if np.all(depths < .25):
            return
        if np.any(depths < .25):
            clipped = []
            for i, a in enumerate(vertices):
                b = vertices[i - 1]
                da, db = depths[i], depths[i - 1]
                if (da >= .25) != (db >= .25):
                    clipped.append(b + (.25 - db) / (da - db) * (a - b))
                if da >= .25:
                    clipped.append(a)
            vertices = np.asarray(clipped)
        if len(vertices) >= 3:
            pygame.draw.polygon(self.surface, color, self.project(vertices).astype(int).tolist(), outline)

    def growth(self, tower, seconds):
        """Devuelve la fracción visible de tower en el segundo indicado.

        tower es una torre de la ciudad y seconds el instante en segundos.
        Devuelve un flotante en [0, 1]: 0 si la torre aún no empieza a
        formarse y 1 cuando está completa. La torre focal (HERO) se reserva
        para la toma cenital (de 38 a 44.5 s); las demás comienzan por las
        parcelas cercanas a la entrada del primer plano.
        """
        if (tower.x, tower.z) == HERO:
            return float(smoothstep(38, 44.5, seconds))
        start = 8.1 + max(0, 51 - tower.z) * .055 + abs(tower.x) * .033
        return float(smoothstep(start, start + 5.7, seconds))

    def facade(self, face, progress, seconds):
        """Dibuja una cara frontal y sus caracteres revelados hasta progress.

        face es la tupla (tower, side, a, b, points, signs, delays) con los
        puntos de escena precalculados, progress la fracción visible en
        [0, 1] y seconds el instante, que controla el parpadeo de los
        glifos. No devuelve nada. Requiere que self.view esté fijado por
        world(); solo dibuja la cara si mira hacia la cámara.
        """
        tower, side, a, b, points, signs, delays = face
        h = max(.25, tower.height * min(1, progress * 1.15))
        panel = [[a[0], 0, a[1]], [b[0], 0, b[1]], [b[0], h, b[1]], [a[0], h, a[1]]]
        self.polygon(panel, (7, 27 + side * 3, 21 + side * 2))
        self.polygon(panel, (25, 91 + side * 5, 60), 1)
        mask = points[:, 1] / tower.height * .78 + delays * .46 <= progress
        viewed = self.view_points(points[mask])
        forward = viewed[:, 2] < -.25
        viewed = viewed[forward]
        pixels = self.project(viewed)
        inside = ((pixels[:, 0] > -32) & (pixels[:, 0] < self.width + 32)
                  & (pixels[:, 1] > -32) & (pixels[:, 1] < self.height + 32))
        sizes = np.clip(2 * np.rint(self.height * 1.15 / (-viewed[inside, 2] * 2)), 4, self.size(64)).astype(int)
        for (x, y), size, sign in zip(pixels[inside].astype(int), sizes, signs[mask][forward][inside]):
            flicker = (int(sign) * 13 + int(seconds * 7)) % 29
            tone = 4 if flicker == 0 else 1 + int(sign) % 3
            item = glyph(GLYPHS[(int(sign) + (int(seconds * 4) if flicker < 3 else 0)) % len(GLYPHS)],
                         int(size), tone)
            self.surface.blit(item, (x - item.get_width() // 2, y - item.get_height() // 2))

    def tree(self, position):
        """Dibuja un árbol de copa verde pálido a partir de su base de escena.

        position es la base (x, y, z) en unidades de escena. No devuelve
        nada. Si la base o la copa quedan detrás del plano cercano (0.25)
        no dibuja nada; el radio de la copa se escala con la distancia a
        la cámara y se limita entre 2 y 45 píxeles de diseño.
        """
        x, y, z = position
        points = self.view_points(np.array([[x, y, z], [x, y + 2.5, z]]))
        if np.any(points[:, 2] >= -.25):
            return
        base, top = self.project(points).astype(int)
        radius = int(np.clip(self.height * .50 / -points[1, 2], 2, self.size(45)))
        pygame.draw.line(self.surface, (64, 123, 88), base, top, max(1, radius // 4))
        for dx, dy, color in ((-1, 1, (70, 143, 104)), (1, 1, (94, 170, 120)), (0, 0, PALE)):
            pygame.draw.circle(self.surface, color, top + [dx * radius // 2, dy * radius // 2], radius)

    def world(self, seconds):
        """Dibuja suelo, vía, torres, árboles y autos para el segundo dado.

        seconds es el instante en segundos dentro del ciclo. No devuelve
        nada; fija self.view con la cámara de ese instante y dibuja la
        escena en el lienzo, ordenando torres, árboles y autos por
        profundidad. Las torres se dibujan según su fracción visible
        (growth) y los árboles de azotea solo cuando su torre está casi
        completa (progress >= 0.88).
        """
        eye, aim = camera(seconds)
        self.view = look_at(eye, aim)
        self.polygon([[-85, 0, -68], [85, 0, -68], [85, 0, 90], [-85, 0, 90]], (12, 24, 22))
        # Las líneas cubren la cuadrícula hasta el borde de parcela 72. La
        # horizontal de z=72 no se dibuja porque cruzaría la carretera, cuyo
        # borde cercano baja hasta z=70.4; las verticales paran en z=69, que
        # cubre la fila frontal (huella hasta 68.5) sin tocar la carretera.
        for offset in range(-54, 73, 18):
            self.polygon([[offset-.10, 0, -57], [offset+.10, 0, -57],
                          [offset+.10, 0, 69], [offset-.10, 0, 69]], (28, 69, 51))
        for offset in range(-54, 55, 18):
            self.polygon([[-54, 0, offset-.10], [72, 0, offset-.10],
                          [72, 0, offset+.10], [-54, 0, offset+.10]], (28, 69, 51))
        for polygon, color in self.road:
            self.polygon(polygon, color)
        objects = []
        for i, tower in enumerate(self.towers):
            progress = self.growth(tower, seconds)
            if progress > 0:
                objects.append(((tower.x, tower.height * progress / 2, tower.z), "tower", (i, progress)))
        for tree in self.trees[1::2]:
            objects.append((tree.position, "tree", tree.position))
        for car in self.cars:
            vertices = car.pose(seconds)
            objects.append((vertices.mean(axis=0), "car", vertices))
        depths = self.view_points(np.array([obj[0] for obj in objects]))[:, 2]
        for index in np.argsort(depths):
            _, kind, data = objects[index]
            if kind == "tree":
                self.tree(data)
            elif kind == "car":
                self.polygon(data[:6], (18, 79, 69))
                for indices in CAR_FACES:
                    self.polygon(data[list(indices)], (38, 148, 119), 1)
                self.polygon(data[[0, 1, 6, 5]], PALE, 1)
                self.polygon(data[[2, 3, 4, 7]], GOLD, 1)
            else:
                i, progress = data
                tower = self.towers[i]
                for face in self.faces[i * 4:i * 4 + 4]:
                    _, side, a, b, *_ = face
                    edge = b - a
                    if np.dot(eye[[0, 2]] - a, [edge[1], -edge[0]]) > 0:
                        self.facade(face, progress, seconds)
                roof = np.column_stack((CORNERS[:, 0] * tower.half + tower.x,
                                        np.full(4, tower.height * min(1, progress * 1.15)),
                                        CORNERS[:, 1] * tower.half + tower.z))
                if eye[1] > roof[0, 1]:
                    self.polygon(roof, (12, 44, 33))
                    self.polygon(roof, (52, 165, 103), 1)
                    for j in range(5):
                        for k in range(5):
                            if (j + k * 5) / 25 < progress:
                                x, z = tower.x + (j - 2) * 1.8, tower.z + (k - 2) * 1.8
                                viewed = self.view_points(np.array([[x, roof[0, 1], z]]))[0]
                                if viewed[2] >= -.25:
                                    continue
                                loc = self.project(viewed[None, :])[0]
                                if 0 <= loc[0] < self.width and 0 <= loc[1] < self.height:
                                    item = glyph(GLYPHS[(j + k * 5) % len(GLYPHS)], self.size(19), 2)
                                    self.surface.blit(item, (int(loc[0]) - item.get_width() // 2,
                                                            int(loc[1]) - item.get_height() // 2))
                    if progress >= .88:
                        self.tree(self.trees[i * 2].position)

    def frame(self, seconds):
        """Devuelve el lienzo RGB reutilizado para el instante en segundos.

        seconds es el instante en segundos dentro del ciclo. Devuelve la
        superficie pygame del lienzo (se reutiliza entre cuadros). Antes de
        1.4 s muestra el 0 verde sobre negro; de 1.4 a 4 s el título; de 4
        a 8 s la terminal con el código; desde 8 s la ciudad en 3D, y desde
        45 s añade el cintillo final con el lema.
        """
        self.surface.fill((0, 0, 0) if seconds < 1.4 else COAL)
        if seconds < 1.4:
            self.label("0", 142, GREEN, .5, .444, True, True)
        elif seconds < 4:
            self.label("REOX LAB", 33, PALE, .5, .382, center=True)
            self.label("CIUDAD MATRIX", 89, GOLD, .5, .438, center=True)
            self.label("UNA CIUDAD ESCRITA EN CÓDIGO", 33, PALE, .5, .505, center=True)
            pygame.draw.rect(self.surface, WINE, (self.size(481), round(.56 * self.height),
                                                  self.size(118), self.size(4)))
        elif seconds < 8:
            pygame.draw.rect(self.surface, (12, 20, 17), (self.size(57), round(.29 * self.height),
                                                          self.size(966), round(.40 * self.height)))
            self.label("scene.py", 28, GOLD, .085, .311, True)
            self.label("rixuko@matrix:~$ python city.py", 39, GREEN, .085, .37, True)
            if seconds >= 5.1:
                for i, line in enumerate(self.code[:int((seconds - 5.1) * 5) + 1]):
                    self.label(line, 21, PALE, .085, .424 + i * .024, True)
        else:
            self.world(seconds)
            if seconds >= 45:
                pygame.draw.rect(self.surface, COAL, (0, round(.81 * self.height), self.width, self.height))
                self.label("CIUDAD MATRIX", 64, GOLD, .5, .831, center=True)
                self.label("Ciencia y tecnología sin humo", 39, PALE, .5, .895, center=True)
                self.label("REOX LAB", 25, GREEN, .5, .944, center=True)
        return self.surface


def render(output, width=WIDTH, height=HEIGHT, fps=FPS, duration=LOOP_SECONDS, start=0):
    """Escribe un MP4 H.264 silencioso en output y devuelve los cuadros codificados.

    width y height son píxeles pares. fps son cuadros por segundo, duration es
    la duración de la muestra y start su inicio dentro del guion, en segundos.
    """
    count = round(duration * fps)
    if min(width, height, fps, count) <= 0 or width % 2 or height % 2 or start < 0 or start + duration > LOOP_SECONDS:
        raise ValueError("Dimensiones pares positivas y muestra dentro del guion requeridas")
    renderer = Renderer(width, height)
    command = ["/usr/bin/ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
               "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
               "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in range(count):
            surface = renderer.frame(start + frame / fps)
            encoder.stdin.write(pygame.image.tobytes(surface, "RGB"))
        encoder.stdin.close()
        if encoder.wait():
            raise subprocess.CalledProcessError(encoder.returncode, command)
    return count


def main():
    """Lee la ruta MP4 de la CLI y renderiza el guion completo con los valores nominales.

    Sin argumentos escribe ciudad-matrix-9x16.mp4 en el directorio actual.
    No devuelve nada. El render usa 1080x1920 a 24 cuadros por segundo y
    52 segundos; si FFmpeg falla, propaga el error de subproceso.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", default="ciudad-matrix-9x16.mp4")
    render(parser.parse_args().output)


if __name__ == "__main__":
    main()
