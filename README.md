# Klasifikacija 3D oblaka tačaka

Projekat iz predmeta Računarska inteligencija, Matematički fakultet u Beogradu.

Cilj je da se na skupovima ModelNet10 i ModelNet40 uporede tri pristupa klasifikaciji 3D objekata:

1. Random Forest nad ručno konstruisanim geometrijskim obeležjima
2. neuronska mreža sopstvene arhitekture
3. Point Cloud Transformer

Projekat je u izradi. Završeni su priprema podataka i Random Forest.

## Pokretanje

Potreban je [uv](https://docs.astral.sh/uv/). Komande se izvršavaju iz korena repozitorijuma.

```bash
uv sync --python 3.12
uv run pytest -n 4

uv run python scripts/download_data.py modelnet10   # 473 MB
uv run python scripts/preprocess.py modelnet10
uv run python scripts/plot_samples.py
uv run python scripts/run_forest.py modelnet10
```

## Podaci

[ModelNet](https://modelnet.cs.princeton.edu/) (Wu i dr., *3D ShapeNets: A Deep Representation for Volumetric Shapes*, CVPR 2015) nije deo repozitorijuma, već se preuzima skriptom. Koristi se zvanična podela na trening i test skup.

Iz svake mreže trouglova uzorkuje se 2048 tačaka ravnomerno po površini. Oblak se zatim centrira i skalira u jediničnu sferu.

## Rezultati

ModelNet10, zvanični test skup, 1024 tačke po objektu, srednja vrednost ± standardna devijacija za 5 seed-ova:

| Model | Tačnost | Prosečna tačnost po klasi | Macro-F1 |
|---|---|---|---|
| Random Forest (200 stabala, 102 obeležja) | 83,9 ± 0,5% | 82,4 ± 0,5% | 82,9 ± 0,5% |
