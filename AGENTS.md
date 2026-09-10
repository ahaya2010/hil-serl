# Repository Guidelines

## Project Structure & Module Organization

- `serl_launcher/serl_launcher/` contains the reusable RL stack: agents, networks, replay/data utilities, vision models, wrappers, and shared helpers.
- `serl_robot_infra/` contains hardware-facing code: `franka_env/` Gym environments, `robot_servers/` Flask/ROS services, and `egg_flip_controller/` (a ROS catkin package).
- `examples/` holds training, demonstration, reward-classifier, and experiment-specific scripts. Experiment configurations live under `examples/experiments/<task>/`.
- `docs/` contains the Franka walkthrough and setup images. Keep hardware procedures and safety notes there; do not put credentials or robot addresses in source control.

## Build, Test, and Development Commands

Use Python 3.10 in the documented `hilserl` Conda environment. Install both packages in editable mode:

```bash
cd serl_launcher && pip install -e . && pip install -r requirements.txt
cd ../serl_robot_infra && pip install -e .
```

Run an example from the repository root, after configuring the required robot/network services, for example `python examples/train_bc.py` or a task's `run_learner.sh`/`run_actor.sh`. Robot-server commands and ROS workspace setup are documented in `serl_robot_infra/README.md`. Build the optional ROS controller with `catkin_make --pkg egg_flip_controller`.

## Coding Style & Naming Conventions

Use four-space indentation and standard Python `snake_case` for modules, functions, and variables; use `PascalCase` for classes and `UPPER_SNAKE_CASE` for constants. Keep imports grouped and public APIs small. Shell scripts should be executable and use descriptive lowercase names. Run the repository's pinned formatter/hooks when available with `pre-commit run --all-files`; avoid unrelated formatting churn.

## Testing Guidelines

There is no centralized automated test suite. Before submitting changes, run the affected example or environment end-to-end when hardware is available, and perform import/compile checks such as `python -m compileall serl_launcher serl_robot_infra`. The existing `serl_robot_infra/franka_env/spacemouse/spacemouse_test.py` is a hardware/manual smoke test; do not run it without the corresponding device.

## Commit & Pull Request Guidelines

Use short, imperative commit subjects with a conventional type when applicable, such as `fix(transformation): ...`, `update README`, or `add ...`. Keep commits focused. Pull requests should explain the behavior change, list validation performed, link related issues, and call out hardware, ROS, environment-variable, or network prerequisites. Include logs or screenshots for user-facing documentation and experiment changes, and document any safety impact for robot-control code.

## Security & Configuration Tips

Treat robot IPs, ROS master URLs, Flask endpoints, and experiment credentials as deployment configuration. Pass them through command-line flags or environment variables, verify robot state and workspace clearance before enabling controllers, and never commit secrets, generated datasets, or machine-specific build artifacts.
