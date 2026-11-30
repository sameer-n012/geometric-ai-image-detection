# Geometric AI Image Detection

Bofan Chen, Alan Luo, Sameer Narendran

CS 543 - University of Illinois Urbana-Champaign Fall 2026

### E1 data

Use the [paper's 256-pixel release](https://huggingface.co/datasets/amitabh3/Projective-Geometry/tree/35bb972) for E1. The SDXL and PixArt archives already include their corresponding real photos, so separate LSUN and BDD100K downloads are unnecessary for this benchmark.

From the repository root, try the paper's recent-image test set first. Its four downloads total about 66 MB:

```bash
scripts/download_sarkar.sh --recent
uv run scripts/prepare_e1.py --recent --count 10
```

This writes 10 indoor and 10 outdoor triplets under `data/e1_recent/`. For the standard E1 benchmark, download the four main archives (~19 GB) and sample 1,000 triplets per scene from their test split:

```bash
scripts/download_sarkar.sh
uv run scripts/prepare_e1.py --split test --count 1000 --seed 0
```

The standard output goes to `data/e1/`. Each triplet contains one real, one SDXL and one PixArt image. Within each archive, real and generated images share a publisher ID. Across archives, the script matches by real-image contents because the same photo can have different IDs. The selected release, scene and split define the candidate pool.

`manifest.csv` records each image's relative path, label, model, pair ID, original ID, archive and member. The script copies the released JPEG bytes as-is. The inspected archives contain no captions, so the `caption` field is blank. Use `--output` to create another sample in a new directory.

The individual LSUN, BDD100K, and 1024-pixel Sarkar downloaders are available in `scripts/` for separate datasets. Their files go under `data/raw/` by default. The 1024-pixel builds are separate from the paired 256-pixel release used above.
