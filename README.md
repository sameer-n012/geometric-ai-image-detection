# Geometric AI Image Detection

Bofan Chen, Alan Luo, Sameer Narendran

CS 543 - University of Illinois Urbana-Champaign Fall 2026

### Datasets
The datasets can be downloaded using the scripts in `scripts/*.sh` and then preprocessed using `scripts/process_*.py`.
Each of the BDD100k, LSUN, and Sarkar1024 datasets can be downloaded using their respective script.
Note that it is not necessary to download entire the Sarkar1024 dataset usig `scripts/download_sarkar1024.sh`. Each set is ~10GB.
The preprocessing script will download any non-local sets automatically as they are needed.
Also note that there is no real outdoor dataset in the Sarkar data at 1024px, so we will most likely need to use BDD100k for real outdoor images.

An example setup for an experiment looks like:
```bash
scripts/download_lsun.sh --split val bedroom classroom conference_room
uv run scripts/process_lsun.py --split val bedroom classroom conference_room
```

### Project Structure
- `scripts/` - contains scripts to download and preprocess datasets
- `src/` - contains the source code for the geometric feature Detection
- `results/raw` - contains the raw outputs of the experiments
- `experiments/` - contains the experiment scripts and configurations (see `experiments/README.md` for more details)
- `data/raw` - contains the raw datasets (BDD100k, LSUN, Sarkar1024)
- `data/processed` - contains the processed datasets (BDD100k, LSUN, Sarkar1024)
- `data/generated` - contains the generated data
