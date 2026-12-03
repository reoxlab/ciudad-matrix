"""Verificaciones de geometría, generación y codificación del vídeo."""

import json
import subprocess

import numpy as np
import pytest

from city import HEIGHT, LOOP_SECONDS, WIDTH, render
from scene import GRID, PITCH, generate_city, look_at, perspective, road_center, smoothstep


def test_perspective():
    """Comprueba la escala manual para 90 grados y los dos planos en NDC."""
    matrix = perspective(2, 90)
    np.testing.assert_allclose(matrix[:2, :2], [[.5, 0], [0, 1]])
    for z, expected in ((-.25, -1), (-4000, 1)):
        clip = matrix @ [0, 0, z, 1]
        assert clip[2] / clip[3] == pytest.approx(expected)


def test_look_at():
    """Comprueba el giro manual hacia X y la traslación de la cámara."""
    matrix = look_at((2, 3, 4), (3, 3, 4))
    np.testing.assert_allclose(matrix, [[0, 0, 1, -4], [0, 1, 0, -3],
                                        [-1, 0, 0, 2], [0, 0, 0, 1]])
    np.testing.assert_allclose(look_at((0, 5, 0), (0, 0, 0)) @ [0, 0, 0, 1], [0, 0, -5, 1])


def test_smoothstep():
    """Comprueba bordes, saturación y punto medio en el intervalo unitario."""
    np.testing.assert_allclose(smoothstep(0, 1, [-1, 0, .5, 1, 2]), [0, 0, .5, 1, 1])


def test_city():
    """Comprueba parcelas, superficies de apoyo y repetibilidad de la semilla."""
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


def test_cars():
    """Comprueba mallas tridimensionales, continuidad periódica y altura libre."""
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


def test_video(tmp_path):
    """Codifica una muestra 3D de medio segundo a resolución nominal y la mide.

    tmp_path recibe el MP4 temporal. ffprobe comprueba el tamaño, el tiempo
    y que la muestra contiene únicamente una pista de vídeo.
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
