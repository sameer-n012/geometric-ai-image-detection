Each `e{k}_*/` folder should contain a `run.py` and `config.json` file.
The `run.py` file should contain the code to run the experiment, and the `config.json` file should contain the configuration for the experiment.

The `synth_check/` folder should evaluate known camera scenes to make sure VPs/focal lengths are being detected correctly.

Run from the repository root, for example `uv run python experiments/e0/run.py [--device mps] [--limit 10]`.
Shared helpers are in `common.py` and `pipeline.py`.

TODO (sameer):
- [x] synth_check: known-camera synthetic scenes
- [x] E0: Validation on phone photos
- [ ] E1: Paper replication (run.py done - needs improvements)
- [ ] E2: E1 experiments with modern models
- [ ] E3: Compare trends across model generations
- [ ] E4: Robustness to JPEG compression, resizing, random crops
- [ ] E5: Shadows, prompted focal length
