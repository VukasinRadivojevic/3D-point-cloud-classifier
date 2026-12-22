"""Parser za OFF (Object File Format) mreže trouglova."""

import numpy as np


def parse_off(content: bytes | str) -> tuple[np.ndarray, np.ndarray]:
    """Vraća temena (V, 3) i trouglove (F, 3).

    Deo ModelNet fajlova ima zaglavlje spojeno sa brojevima ("OFF490 518 0"),
    pa se prefiks "OFF" uklanja umesto da se očekuje u zasebnom redu.
    """
    text = content.decode("ascii", errors="replace") if isinstance(content, bytes) else content
    text = text.lstrip()
    if not text.startswith("OFF"):
        raise ValueError("Fajl ne počinje sa 'OFF'.")
    text = text[3:]
    if "#" in text:
        text = "\n".join(line.split("#", 1)[0] for line in text.splitlines())

    values = np.array(text.split(), dtype=np.float64)
    if values.size < 3:
        raise ValueError("Nedostaje broj temena i strana.")
    n_vertices, n_faces = int(values[0]), int(values[1])
    faces_start = 3 + 3 * n_vertices
    if values.size < faces_start:
        raise ValueError("Fajl ima manje temena nego što je navedeno.")
    vertices = values[3:faces_start].reshape(n_vertices, 3)
    faces = _parse_faces(values[faces_start:], n_faces)
    if faces.size and (faces.min() < 0 or faces.max() >= n_vertices):
        raise ValueError("Strana pokazuje na nepostojeće teme.")
    return vertices, faces


def _parse_faces(values: np.ndarray, n_faces: int) -> np.ndarray:
    # Brzi put: sve strane su trouglovi, svaki red je "3 a b c".
    if values.size == 4 * n_faces:
        rows = values.reshape(n_faces, 4)
        if np.all(rows[:, 0] == 3):
            return rows[:, 1:].astype(np.int64)

    # Opšti slučaj: mnogougao se deli na trouglove koji dele prvo teme.
    triangles, pos = [], 0
    for _ in range(n_faces):
        if pos >= values.size:
            raise ValueError("Fajl ima manje strana nego što je navedeno.")
        size = int(values[pos])
        polygon = values[pos + 1 : pos + 1 + size].astype(np.int64)
        if size < 3 or polygon.size != size:
            raise ValueError("Neispravna strana.")
        triangles.extend((polygon[0], polygon[i], polygon[i + 1]) for i in range(1, size - 1))
        pos += 1 + size
    return np.array(triangles, dtype=np.int64).reshape(-1, 3)
