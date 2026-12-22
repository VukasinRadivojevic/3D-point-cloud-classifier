import numpy as np
import pytest

from pcc.data.off import parse_off

BODY = "4 2 0\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n3 0 1 2\n3 0 2 3\n"


@pytest.mark.parametrize("header", ["OFF\n", "OFF", "OFF\r\n", "OFF\n# komentar\n"])
def test_header_variants(header):
    vertices, faces = parse_off((header + BODY).encode())
    assert vertices.shape == (4, 3)
    np.testing.assert_array_equal(faces, [[0, 1, 2], [0, 2, 3]])


def test_polygon_is_triangulated():
    _, faces = parse_off("OFF\n4 1 0\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 3\n")
    np.testing.assert_array_equal(faces, [[0, 1, 2], [0, 2, 3]])


@pytest.mark.parametrize(
    "content",
    ["PLY\n" + BODY, "OFF\n", "OFF\n4 1 0\n0 0 0\n", "OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 7\n",
     "OFF\n3 2 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"],
)
def test_invalid_files_are_rejected(content):
    with pytest.raises(ValueError):
        parse_off(content)
