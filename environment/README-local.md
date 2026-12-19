# Local Python 3.10 / Blackwell baseline (P0)

Run installation commands from the repository root. The server constraints remain
an independent historical baseline; do not combine them with these requirements.

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda create -n hilserl python=3.10 pip -y  # only if the environment does not exist
conda activate hilserl
conda install -c conda-forge hidapi -y
python -m pip install --dry-run --report /tmp/hilserl-local-resolve.json \
  -c environment/constraints-local-candidate.txt -r environment/requirements-local.in
python -m pip install \
  -c environment/constraints-local-candidate.txt -r environment/requirements-local.in
python -m pip check
```

The bootstrap used Miniforge 26.7.2-0 from the official release and verified its
published SHA-256 before installation:
`281b0ac7d550802efc81af633225a5e6116d29ae72f3ab4eae7168c3931a4c05`.
Source: https://github.com/conda-forge/miniforge/releases/tag/26.7.2-0

Copy `examples/experiments/resnet10_params.pkl` to
`$HOME/.serl/resnet10_params.pkl` if absent. Expected SHA-256:
`175745d43d30233eb01b5369465d1c24c11b8ee71ccb734cc1c1bca13e07f57b`.

```bash
export HILSERL_PYTHON="$HOME/miniforge3/envs/hilserl/bin/python"
bash scripts/reproduce_local_p0.sh
```

This requires a CUDA GPU and runs the protocol tests, GPU BC/SAC/classifier
updates, distribution checks, checkpoint roundtrips, 100 consecutive visual SAC
updates, and a 1000-transition Mock actor/learner integration. Logs, generated
replay and checkpoints go under ignored `runs/p0/`; each review has a unique
name. It does not connect to a robot. The wrapper supplies the Conda library
path for legacy HID imports. Training entry points reserve TensorFlow for CPU
utilities while JAX owns the GPU.

`configs/fr3_preheld/hardware_manifest.example.json` records confirmed task
scope, simulation candidates, and unknown hardware measurements separately.
Copy actual deployment configuration into ignored `configs/local/`. Select and
freeze the control stack only after identifying System Image and checking the
vendor compatibility matrix. P0 does not validate FR3 motion or realtime control.

The GPU and integration checks passed on 2026-09-20. Validated exports are
`requirements-local.lock.txt` and `conda-local-linux-64.explicit.txt`. For a fresh
environment, create it from the Conda explicit list and then install the pip lock
from the repository root. See `docs/reports/sim/p0-20260920/README.md` for results.
Installation/resolve reports record wheel URLs, hashes and source revisions.

The first candidate exposed a dynamic-link incompatibility: cuSPARSE
12.5.10.65 requires a nvJitLink 12.9 symbol. The local candidate therefore allows
nvJitLink 12.9 (observed 12.9.86), while runtime/NVCC/NVRTC remain on 12.8.
This adjustment is required even though the original combination passed
`pip check`.
