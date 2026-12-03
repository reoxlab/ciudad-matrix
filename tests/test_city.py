"""Verificaciones de geometría, generación y codificación del vídeo."""

import json
import subprocess

import numpy as np
import pygame
import pytest

from city import (
    COAL,
    FONT_PATH,
    GOLD,
    GREEN,
    HEIGHT,
    LOOP_SECONDS,
    PALE,
    WIDTH,
    WINE,
    Renderer,
    camera,
    render,
)
from scene import (
    GRID,
    HERO,
    PITCH,
    generate_city,
    look_at,
    perspective,
    road_center,
    smoothstep,
)


def test_perspective():
    """Comprueba la escala manual para 90 grados y los dos planos en NDC.

    Sin parámetros. Para aspecto 2 y fov 90 la escala es 1 y m00 es 0.5;
    el plano cercano (-0.25) debe caer en -1 de NDC y el lejano (-4000)
    en 1. No devuelve nada.
    """
    matrix = perspective(2, 90)
    np.testing.assert_allclose(matrix[:2, :2], [[.5, 0], [0, 1]])
    for z, expected in ((-.25, -1), (-4000, 1)):
        clip = matrix @ [0, 0, z, 1]
        assert clip[2] / clip[3] == pytest.approx(expected)


def test_perspective_fov50():
    """Comprueba la matriz completa para fov 50 y el aspecto 9:16 del vídeo.

    Sin parámetros. La escala 1/tan(25°) y los términos de los planos
    0.25 y 4000 se calculan a mano; también se comprueba que near y far
    caen en -1 y 1 de NDC. No devuelve nada.
    """
    matrix = perspective(9 / 16, 50)
    np.testing.assert_allclose(
        matrix,
        [
            [3.812456747572549, 0, 0, 0],
            [0, 2.144506920509559, 0, 0],
            [0, 0, -1.000125007812988, -0.500031251953247],
            [0, 0, -1, 0],
        ],
        rtol=0,
        atol=1e-12,
    )
    for z, expected in ((-.25, -1), (-4000, 1)):
        clip = matrix @ [0, 0, z, 1]
        assert clip[2] / clip[3] == pytest.approx(expected)


def test_look_at():
    """Comprueba el giro manual hacia X y la traslación de la cámara.

    Sin parámetros. Mirar de (2, 3, 4) a (3, 3, 4) es girar hacia +X con
    la matriz escrita a mano; en vista vertical el origen cae a 5
    unidades delante de la cámara. No devuelve nada.
    """
    matrix = look_at((2, 3, 4), (3, 3, 4))
    np.testing.assert_allclose(matrix, [[0, 0, 1, -4], [0, 1, 0, -3],
                                        [-1, 0, 0, 2], [0, 0, 0, 1]])
    np.testing.assert_allclose(look_at((0, 5, 0), (0, 0, 0)) @ [0, 0, 0, 1], [0, 0, -5, 1])


def test_look_at_vertical():
    """Comprueba la matriz completa en vista vertical y el cambio de referencia.

    Sin parámetros. Con forward casi vertical el código usa Z como
    referencia en vez de Y; se comprueba la matriz entera para (0, 5, 0)
    hacia (0, 0, 0) y que el ojo cae en el origen y el objetivo en -z a
    su distancia en la toma cenital real (9, 149, 9.6) hacia (9, 0, 9).
    Sin ese cambio de referencia el producto cruz se anula y la matriz
    saldría con NaN. No devuelve nada.
    """
    np.testing.assert_allclose(
        look_at((0, 5, 0), (0, 0, 0)),
        [[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, -5], [0, 0, 0, 1]],
    )
    eye, target = (9, 149, 9.6), (9, 0, 9)
    matrix = look_at(eye, target)
    np.testing.assert_allclose(matrix @ [*eye, 1], [0, 0, 0, 1], atol=1e-12)
    distance = float(np.linalg.norm(np.array(target) - np.array(eye)))
    np.testing.assert_allclose(matrix @ [*target, 1], [0, 0, -distance, 1], atol=1e-12)


def test_look_at_rejects_coincident():
    """Comprueba que mirar desde el mismo punto que el objetivo es un error.

    Sin parámetros. look_at debe lanzar ValueError cuando eye y target
    coinciden, porque la dirección de la mirada no está definida.
    No devuelve nada.
    """
    with pytest.raises(ValueError):
        look_at((1, 2, 3), (1, 2, 3))


def test_smoothstep():
    """Comprueba bordes, saturación y punto medio en el intervalo unitario.

    Sin parámetros. Fuera de [0, 1] la función satura en 0 y 1; dentro
    vale 0.5 justo en el punto medio. No devuelve nada.
    """
    np.testing.assert_allclose(smoothstep(0, 1, [-1, 0, .5, 1, 2]), [0, 0, .5, 1, 1])


def test_smoothstep_general():
    """Comprueba smoothstep en el intervalo [8, 20] y fuera de sus bordes.

    Sin parámetros. Los valores esperados se calculan a mano con
    u*u*(3-2*u) tras saturar u en [0, 1]. No devuelve nada.
    """
    np.testing.assert_allclose(
        smoothstep(8, 20, [5, 8, 11, 14, 17, 20, 25]),
        [0, 0, 0.15625, 0.5, 0.84375, 1, 1],
    )


def test_city():
    """Comprueba parcelas, superficies de apoyo y repetibilidad de la semilla.

    Sin parámetros. La misma semilla produce la misma ciudad y otra
    semilla cambia las alturas; hay 49 parcelas distintas, cada huella
    queda dentro de su parcela sin tocar la carretera, y cada árbol está
    en su superficie (calle con y=0 fuera de huellas, azotea con y igual
    a la altura de su torre). No devuelve nada.
    """
    towers, trees, cars = generate_city()
    assert (towers, trees, cars) == generate_city()
    assert towers != generate_city(12)[0]
    assert len({(t.x, t.z) for t in towers}) == GRID ** 2
    for tower in towers:
        assert -3 * PITCH <= tower.x - tower.half < tower.x + tower.half <= 4 * PITCH
        assert -3 * PITCH <= tower.z - tower.half < tower.z + tower.half <= 4 * PITCH
        assert tower.x % PITCH == tower.z % PITCH == PITCH / 2
        assert tower.z + tower.half < road_center(tower.x) - 4.6
    for tree in trees:
        x, y, z = tree.position
        footprints = [t for t in towers if abs(t.x - x) < t.half and abs(t.z - z) < t.half]
        if tree.surface == "calle":
            assert y == 0 and not footprints
        else:
            assert tree.surface == "azotea" and len(footprints) == 1
            assert y == footprints[0].height


def test_city_special_and_road():
    """Comprueba las torres especiales y que los árboles de calle libran la carretera.

    Sin parámetros. La torre (-9, 9) mide 53, la focal (9, 9) mide 57 con
    semiancho 6.0, y cada árbol de calle queda por debajo del borde
    cercano de la carretera curva (holgura mínima 3.4). No devuelve nada.
    """
    towers, trees, _ = generate_city()
    special = {(t.x, t.z): t for t in towers}
    assert special[(-9, 9)].height == 53
    assert special[HERO].height == 57 and special[HERO].half == 6.0
    for tree in trees:
        if tree.surface == "calle":
            x, _, z = tree.position
            assert z < road_center(x) - 4.6


def test_cars():
    """Comprueba mallas tridimensionales, continuidad periódica y altura libre.

    Sin parámetros. Cada auto tiene una malla de 8 vértices con rango 3,
    su pose se repite exactamente tras un periodo, cambia dentro del
    periodo y se mantiene siempre por encima de la torre más alta (57).
    No devuelve nada.
    """
    towers, _, cars = generate_city()
    assert cars
    for car in cars:
        initial = car.pose(0)
        assert initial.shape == (8, 3)
        assert np.linalg.matrix_rank(initial - initial.mean(axis=0)) == 3
        assert not np.allclose(initial, car.pose(car.period / 4))
        np.testing.assert_allclose(initial, car.pose(car.period), atol=1e-10)
        for time in np.linspace(0, car.period, 41):
            vertices = car.pose(time)
            assert np.isfinite(vertices).all()
            assert vertices[:, 1].min() > max(t.height for t in towers)


def test_camera_shots():
    """Comprueba los extremos de cada plano del guion y la finitud del ciclo.

    Sin parámetros. En cada corte (8, 20, 26, 38, 45 y 52 s) la cámara
    debe estar en el extremo del plano que empieza o termina, y en todo
    el ciclo las coordenadas deben ser finitas. No devuelve nada.
    """
    expected = {
        8: ((0.3, 4.2, 52), (0, 9, 19)),
        20: ((0, 5, 17), (-6, 14, 9)),
        26: ((156, 151, 205), (-2, 13, 8)),
        38: ((9, 149, 9.6), (9, 0, 9)),
        45: ((-151, 121, 213), (0, 15, 6)),
        52: ((-174, 139, 234), (0, 15, 6)),
    }
    for seconds, (eye, aim) in expected.items():
        got_eye, got_aim = camera(seconds)
        np.testing.assert_allclose(got_eye, eye)
        np.testing.assert_allclose(got_aim, aim)
    for seconds in np.linspace(0, LOOP_SECONDS, 105):
        eye, aim = camera(float(seconds))
        assert np.isfinite(eye).all() and np.isfinite(aim).all()


def test_palette_and_font():
    """Comprueba las constantes de color Reox Lab y la fuente Montserrat.

    Sin parámetros. Los valores RGB deben ser los de la marca (carbón,
    dorado, verde Matrix, verde pálido y vino) y la fuente Montserrat
    debe existir en Magi. No devuelve nada.
    """
    assert (COAL, GOLD, GREEN, PALE, WINE) == (
        (19, 19, 21), (204, 167, 87), (83, 255, 151), (181, 230, 195), (128, 0, 30),
    )
    assert FONT_PATH.exists()


def test_frame_smoke():
    """Renderiza dos cuadros pequeños y comprueba que la ciudad se dibuja.

    Sin parámetros. Un cuadro del inicio (el 0 verde) y uno aéreo deben
    diferir, y el aéreo debe contener píxeles verdes de los caracteres
    (canal verde mayor que 150 en más de 1000 píxeles). No devuelve nada.
    """
    renderer = Renderer(270, 480)
    early = pygame.image.tobytes(renderer.frame(0.5), "RGB")
    aerial = pygame.image.tobytes(renderer.frame(30.0), "RGB")
    assert len(early) == 270 * 480 * 3
    assert aerial != early
    pixels = np.frombuffer(aerial, dtype=np.uint8).reshape(-1, 3)
    assert int((pixels[:, 1] > 150).sum()) > 1000


def test_video(tmp_path):
    """Codifica una muestra 3D de medio segundo a resolución nominal y la mide.

    tmp_path recibe el MP4 temporal. Solo valida una muestra de 0.5 s a
    4 cuadros por segundo desde el segundo 31, no el vídeo completo:
    ffprobe comprueba el tamaño, el tiempo de la muestra y que contiene
    únicamente una pista de vídeo. No devuelve nada.
    """
    output = tmp_path / "muestra.mp4"
    assert 45 <= LOOP_SECONDS <= 60
    assert render(output, fps=4, duration=.5, start=31) == 2
    result = subprocess.check_output(
        ["/usr/bin/ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(output)],
        text=True,
    )
    info = json.loads(result)
    assert len(info["streams"]) == 1
    stream = info["streams"][0]
    assert stream["codec_type"] == "video"
    assert (stream["width"], stream["height"]) == (WIDTH, HEIGHT) == (1080, 1920)
    assert float(info["format"]["duration"]) == pytest.approx(.5)
