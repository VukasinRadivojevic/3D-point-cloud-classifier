"""Pretvaranje ModelNet arhive u oblake tačaka i učitavanje pripremljenih podataka."""

import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path, PurePosixPath

import numpy as np

from pcc.data.off import parse_off
from pcc.data.sampling import normalize_unit_sphere, sample_surface


@dataclass(frozen=True)
class PointCloudSplit:
    points: np.ndarray  # (N, P, 3), float32
    labels: np.ndarray  # (N,), int64
    names: np.ndarray  # (N,), putanje u izvornoj arhivi

    def subset(self, index: np.ndarray) -> "PointCloudSplit":
        return PointCloudSplit(self.points[index], self.labels[index], self.names[index])


def list_meshes(archive: Path) -> list[tuple[str, str, str]]:
    """Vraća (putanja, klasa, podela) za svaki model oblika <koren>/<klasa>/<train|test>/<ime>.off."""
    with zipfile.ZipFile(archive) as zf:
        meshes = []
        for name in sorted(zf.namelist()):
            parts = PurePosixPath(name).parts
            is_mesh = len(parts) == 4 and parts[3].endswith(".off") and not parts[3].startswith(".")
            if is_mesh and parts[0] != "__MACOSX" and parts[2] in ("train", "test"):
                meshes.append((name, parts[1], parts[2]))
    return meshes


def _convert(job: tuple[str, list[str], int, int]) -> np.ndarray:
    archive, names, n_points, seed = job
    clouds = np.empty((len(names), n_points, 3), dtype=np.float32)
    with zipfile.ZipFile(archive) as zf:
        for i, name in enumerate(names):
            # Seed zavisi od imena fajla, pa rezultat ne zavisi od broja procesa.
            rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
            try:
                vertices, faces = parse_off(zf.read(name))
                clouds[i] = normalize_unit_sphere(sample_surface(vertices, faces, n_points, rng))
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
    return clouds


def preprocess_archive(
    archive: Path, output: Path, n_points: int = 2048, seed: int = 0, workers: int = 6
) -> None:
    meshes = list_meshes(archive)
    if not meshes:
        raise ValueError(f"U arhivi {archive} nema ModelNet modela.")
    classes = sorted({class_name for _, class_name, _ in meshes})
    names = [name for name, _, _ in meshes]
    chunk = 32
    jobs = [(str(archive), names[i : i + chunk], n_points, seed) for i in range(0, len(names), chunk)]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        points = np.concatenate(list(pool.map(_convert, jobs)))

    labels = np.array([classes.index(class_name) for _, class_name, _ in meshes], dtype=np.int64)
    split = np.array([split_name for _, _, split_name in meshes])
    arrays = {"classes": np.array(classes)}
    for part in ("train", "test"):
        mask = split == part
        arrays[f"{part}_points"] = points[mask]
        arrays[f"{part}_labels"] = labels[mask]
        arrays[f"{part}_names"] = np.array(names)[mask]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **arrays)


def load_processed(path: Path) -> tuple[PointCloudSplit, PointCloudSplit, list[str]]:
    """Vraća zvanični train i test deo i imena klasa."""
    with np.load(path) as data:
        train, test = (
            PointCloudSplit(data[f"{p}_points"], data[f"{p}_labels"], data[f"{p}_names"])
            for p in ("train", "test")
        )
        return train, test, data["classes"].tolist()


def stratified_split(
    labels: np.ndarray, validation_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Deli indekse na trening i validaciju uz isti udeo svake klase."""
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for label in np.unique(labels):
        index = rng.permutation(np.flatnonzero(labels == label))
        n_validation = max(1, round(validation_fraction * len(index)))
        validation.append(index[:n_validation])
        train.append(index[n_validation:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(validation))
