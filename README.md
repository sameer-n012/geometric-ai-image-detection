# Geometric AI Image Detection

Bofan Chen, Alan Luo, Sameer Narendran

CS 543 - University of Illinois Urbana-Champaign Fall 2026

### Datasets
The datasets can be downloaded using the scripts in `scripts/*.sh` and then preprocessed using `scripts/process_*.py`.
Each of the BDD100k, LSUN, and Sarkar1024 datasets can be downloaded using their respective script.
Note that it is not necessary to download entire the Sarkar1024 dataset usig `scripts/download_sarkar1024.sh`. Each set is ~10GB.
The preprocessing script will download any non-local sets automatically as they are needed.

An example setup for an experiment looks like:
```bash
scripts/download_lsun.sh --split val bedroom classroom conference_room
uv run scripts/process_lsun.py --split val bedroom classroom conference_room
```
