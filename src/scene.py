"""Geometría y datos deterministas de Ciudad Matrix."""

from dataclasses import dataclass

import numpy as np


def smoothstep(a, b, t):
    """Interpola entre 0 y 1 en [a, b] y satura fuera de los bordes.

    a y b son límites crecientes en las mismas unidades que t. Devuelve un
    escalar o arreglo según t.
    """
    u = np.clip((np.asarray(t) - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def perspective(aspect, fov=50):
    """Devuelve la proyección OpenGL con planos a 0.25 y 4000 unidades.

    aspect es ancho/alto positivo y fov es la apertura vertical en grados.
    La cámara mira en la dirección de z negativa.
    """
    near, far = 0.25, 4000
    scale = 1 / np.tan(np.radians(fov) / 2)
    return np.array([
        [scale / aspect, 0, 0, 0],
        [0, scale, 0, 0],
        [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
        [0, 0, -1, 0],
    ])


def look_at(eye, target):
    """Devuelve la matriz de vista para eye y target, puntos 3D distintos.

    Las coordenadas están en unidades de escena. Y apunta arriba y, para una
    vista vertical, se usa Z como referencia para fijar el giro.
    """
    eye = np.asarray(eye)
    forward = np.asarray(target) - eye
    norm = np.linalg.norm(forward)
    if norm == 0:
        raise ValueError("La cámara y su objetivo deben ser distintos")
    forward = forward / norm
    up = (0, 0, 1) if abs(forward[1]) > 0.9999 else (0, 1, 0)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    view = np.eye(4)
    view[:3, :3] = [right, np.cross(right, forward), -forward]
    view[:3, 3] = -view[:3, :3] @ eye
    return view


@dataclass(frozen=True)
class Tower:
    """Torre cuadrada centrada en (x, z), con altura y semiancho de escena."""

    x: float
    z: float
    height: float
    half: float


@dataclass(frozen=True)
class Tree:
    """Árbol situado por su base y clasificado por su superficie de apoyo."""

    position: tuple
    surface: str


@dataclass(frozen=True)
class Car:
    """Vehículo definido por su ruta elíptica y su malla local."""

    center: tuple
    radius: tuple
    phase: float
    period: float
    mesh: tuple

    def pose(self, seconds):
        """Devuelve vértices de escena a los segundos dados, incluida la rotación.

        La nariz de la malla apunta al eje local X y se alinea con la tangente
        de la elipse. La fase se mide en radianes y el periodo en segundos.
        """
        angle = self.phase + 2 * np.pi * seconds / self.period
        rx, rz = self.radius
        center = np.array(self.center) + [rx * np.cos(angle), 1.2 * np.sin(2 * angle), rz * np.sin(angle)]
        yaw = np.arctan2(rz * np.cos(angle), -rx * np.sin(angle))
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return np.asarray(self.mesh) @ rotation + center


GRID = 7
PITCH = 18
ROAD_Z = 79
HERO = (9, 9)


def road_center(x):
    """Devuelve la coordenada Z del eje de la carretera en x, en unidades de escena.

    x acepta un escalar o un arreglo de NumPy y se devuelve lo mismo que se
    recibe, elemento a elemento. La carretera es una senoide de amplitud 4
    alrededor de Z = 79 con periodo 2*pi*24 unidades.
    """
    return ROAD_Z + 4 * np.sin(np.asarray(x) / 24)


def generate_city(seed=307):
    """Devuelve torres, árboles y autos para una semilla entera reproducible.

    seed es un entero para el generador de NumPy; la misma semilla produce
    siempre la misma ciudad. Devuelve una tupla (towers, trees, cars) con
    49 torres en cuadrícula 7x7, 98 árboles (uno de azotea y uno de calle
    por torre) y 4 autos. Las torres se centran en parcelas de 18 unidades
    y sus huellas dejan libres las calles y la carretera; la torre (-9, 9)
    mide 53 y la focal (9, 9) mide 57 con semiancho 6.0. Las rutas de los
    autos pasan por encima de la torre más alta.
    """
    rng = np.random.default_rng(seed)
    towers, trees = [], []
    for i in range(-(GRID // 2), GRID // 2 + 1):
        for j in range(-(GRID // 2), GRID // 2 + 1):
            x, z = (i + 0.5) * PITCH, (j + 0.5) * PITCH
            tower = Tower(x, z, float(rng.integers(17, 49)), 5.5)
            if (x, z) == (-9, 9):
                tower = Tower(x, z, 53, 5.5)
            if (x, z) == HERO:
                tower = Tower(x, z, 57, 6.0)
            towers.append(tower)
            trees.append(Tree((x + 2, tower.height, z + 2), "azotea"))
            trees.append(Tree((x + 7.3, 0, z + 4), "calle"))
    mesh = (
        (2.2, 0, 0), (0.7, 0, 0.95), (-1.8, 0, 0.85), (-2.2, 0, 0),
        (-1.8, 0, -0.85), (0.7, 0, -0.95), (0.2, 0.65, 0), (-1.0, 0.55, 0),
    )
    cars = [
        Car((0, 61 + i * 3, 5), (34 + i * 5, 27 + i * 3), i * 1.55, 11 + i, mesh)
        for i in range(4)
    ]
    return towers, trees, cars
