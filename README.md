<div align="center">

<img src="https://raw.githubusercontent.com/Hiwonder/wonderduck/main/docs/media/simulator-arena-en.jpg" alt="WonderDuck RL Simulation & Training" width="92%" />

# WonderDuck RL

**MuJoCo Warp Reinforcement Learning & Sim-to-Real Pipeline for Hiwonder WonderDuck**

[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Models: CC BY-NC-SA 4.0](https://img.shields.io/badge/Models-CC%20BY--NC--SA%204.0-orange.svg)](LICENSE-WONDERDUCK-MODELS.md)
[![Online Simulator](https://img.shields.io/badge/Browser%20Sim-Try%20Live%20Demo-brightgreen.svg)](https://wonderrl.hiwonder.com/WonderDuck/Simulator/)
[![Main Repo](https://img.shields.io/badge/Robot%20Runtime-Hiwonder%2Fwonderduck-black.svg)](https://github.com/Hiwonder/wonderduck)

[**Try Live Browser Simulator**](https://wonderrl.hiwonder.com/WonderDuck/Simulator/) · [**Main Robot Repo**](https://github.com/Hiwonder/wonderduck) · [**WonderDuck Studio**](https://github.com/Hiwonder/wonderduck_studio) · [**Hardware CAD/PCB**](https://github.com/Hiwonder/wonderduck_hardware) · [**Buy WonderDuck**](https://www.hiwonder.com/products/wonderduck)

**English** | [简体中文](README.zh-CN.md)

</div>

---

Reinforcement learning for Hiwonder's **WonderDuck** bipedal robot. Train walking, fall recovery, sit-to-stand transitions, ground pickups, and ball kicks with PPO in **MuJoCo Warp**. This repository includes the WonderDuck MJCF model, fitted BAM actuator parameters, task configurations, browser replay, and ONNX policy export.

The training stack uses `mjlab` and `rsl_rl`.

> [!TIP]
> Prefer a visual no-code workbench? Download **WonderRL Desktop** to train, evaluate, and export WonderDuck policies without manually managing environments:
> [Windows (.exe)](https://hiwonder-overseas.oss-us-east-1.aliyuncs.com/wonderrl/releases/latest/WonderRL-windows-x64.exe) · [macOS Apple Silicon (.dmg)](https://hiwonder-overseas.oss-us-east-1.aliyuncs.com/wonderrl/releases/latest/WonderRL-macos-arm64.dmg) · [Linux (.deb)](https://hiwonder-overseas.oss-us-east-1.aliyuncs.com/wonderrl/releases/latest/WonderRL-linux-x64.deb)

---

## WonderDuck Open-Source Ecosystem

| Component | Repository / Link | Role |
| :--- | :--- | :--- |
| **RL Training Stack** | **[Hiwonder/wonderduck_rl](https://github.com/Hiwonder/wonderduck_rl)** *(this repo)* | MuJoCo Warp PPO training (`mjlab` + `rsl_rl`), BAM actuator physics & ONNX export |
| **Online Browser Simulator** | **[wonderrl.hiwonder.com](https://wonderrl.hiwonder.com/WonderDuck/Simulator/)** | Zero-install quick browser try-out of built-in policies ([China Mirror](https://wonderrl.hiwonder.com.cn/WonderDuck/Simulator/)) |
| **Web Console (Studio)** | **[Hiwonder/wonderduck_studio](https://github.com/Hiwonder/wonderduck_studio)** | Upload your exported `.onnx` policy into Model Management on the physical robot (`:8090`) |
| **Onboard Control Runtime** | **[Hiwonder/wonderduck](https://github.com/Hiwonder/wonderduck)** | Rust real-time runtime (`robotd`) executing exported `.onnx` policies at 50 Hz |
| **Hardware CAD & PCB** | **[Hiwonder/wonderduck_hardware](https://github.com/Hiwonder/wonderduck_hardware)** | Open-source 3D STL parts & RK3566 / AT32 schematics (`CC BY-NC-SA 4.0`) |

---

## Quickstart

Install `uv` and use a CUDA-capable NVIDIA GPU (RTX 3060 or better recommended for local parallel training). The project targets Python 3.12 ([uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)).

```bash
git clone https://github.com/Hiwonder/wonderduck_rl.git
cd wonderduck_rl
uv sync --locked
uv run list-envs
```

On ARM systems such as DGX Spark, use `UV_HTTP_TIMEOUT=600 uv sync --locked`
if downloading the CUDA wheels times out.

Run a five-iteration smoke test with 64 environments before starting a full
training run:

```bash
uv run train Mjlab-Velocity-Flat-Wonderduck \
  --env.scene.num-envs 64 --agent.max-iterations 5

uv run train Mjlab-Velocity-Flat-Wonderduck --env.scene.num-envs 4096
```

## Replay, resume, and export

Training logs and checkpoints for the walking task are written under
`logs/rsl_rl/wonderduck_velocity/`. Set `checkpoint` to the path of the
`model_N.pt` file from your run.

```bash
checkpoint=/path/to/model_N.pt

uv run play Mjlab-Velocity-Flat-Wonderduck --checkpoint-file "$checkpoint"

uv run train Mjlab-Velocity-Flat-Wonderduck --init-checkpoint "$checkpoint"

uv run scripts/export.py Mjlab-Velocity-Flat-Wonderduck \
  --checkpoint-file "$checkpoint" --onnx-file walking.onnx
```

The exported ONNX includes the trained observation normalizer. Use the task ID
that matches your checkpoint when replaying, resuming, or exporting it.

### Browser replay for ONNX

- **Online Inference Demo**: https://wonderrl.hiwonder.com/WonderDuck/Simulator/

Replay any locally exported `.onnx` policy directly in the browser on CPU:

```bash
uv run scripts/replay_policy.py stand /path/to/standing.onnx
```

Replay uses the WonderDuck browser simulator on the CPU. The viewer renders
the detailed appearance of the bundled robot and shows the simulation mesh
in collision mode. Open `http://localhost:8765` on the replay machine or
`http://<replay-machine-IP>:8765` from another device on the LAN.
The viewer offers simulation speed and force controls.
Recovery tasks also offer upright, prone, supine, and side starting poses.
Use `--robot-dir /path/to/robot-assets` to replay with the robot revision
used in training. The directory must contain its matching `mujoco/` and
`display/` files.

Task names are `velocity`, `stand`, `velstand`, `sitstand`, `ground-pick`,
`ball-kick-left`, and `ball-kick-right`. Use `--port` to choose a different port.

---

## Deploy to Real WonderDuck (Sim2Real)

Once your exported `.onnx` policy looks stable in `replay_policy.py` or **WonderRL Desktop** simulation validation, deploy it onto the physical robot in three steps:

1. Connect your WonderDuck to Wi-Fi and open **[WonderDuck Studio](https://github.com/Hiwonder/wonderduck_studio)** in a browser (`http://<DEVICE_IP>:8090`).
2. Navigate to **Model Management**, upload your exported `.onnx` (e.g., `walking.onnx`), and assign it to the corresponding behavior slot.
3. Click **Deploy / Apply** — **[Hiwonder/wonderduck](https://github.com/Hiwonder/wonderduck)** (`robotd`) loads the policy into ONNX Runtime on the RK3566 at `50 Hz` without reflashing firmware.

---

## WonderDuck tasks

| Task ID | Behavior |
| --- | --- |
| `Mjlab-Velocity-Flat-Wonderduck` | Track walking velocity and head-pose commands on flat terrain |
| `Mjlab-StandUp-Flat-Wonderduck` | Rise from the ground and stabilize in a standing pose |
| `Mjlab-SitStand-Flat-Wonderduck` | Transition between sitting and standing on command |
| `Mjlab-GroundPick-Flat-Wonderduck` | Lower the beak to the ground and return to standing |
| `Mjlab-BallKick-Left-Flat-Wonderduck` | Kick a ball with the left foot |
| `Mjlab-BallKick-Right-Flat-Wonderduck` | Kick a ball with the right foot |

## Project structure

- WonderDuck task registration, rewards, and training configurations.
  [WonderDuck tasks](src/mjlab_microduck/wonderduck/tasks/)
- Robot MJCF, meshes, and actuator calibration.
  [WonderDuck robot assets](src/mjlab_microduck/wonderduck/robot/wonderduck/)
- WonderDuck's fitted BAM actuator model.
  [Actuator implementation](src/mjlab_microduck/wonderduck/actuator/)

## Resources & Links

- **Official Wiki**: https://wiki.hiwonder.com/projects/WonderDuck/en/latest/
- **Buy WonderDuck**: [Hiwonder Official Store](https://www.hiwonder.com/products/wonderduck) · [China Tmall](https://detail.tmall.com/item.htm?id=1098489279281)
- **Community Forum**: [Global Forum](https://forum.hiwonder.com/) · [China Forum](https://forum.hiwonder.com.cn/)

## License

The code is licensed under Apache 2.0. [LICENSE](LICENSE)

The WonderDuck models and bundled upstream models listed in the following
notices are licensed under CC BY-NC-SA 4.0.
[WonderDuck model license](LICENSE-WONDERDUCK-MODELS.md) · [Upstream model license](LICENSE-MODELS.md)

## Acknowledgments

- [MicroDuck](https://github.com/pollen-robotics/microduck)
- [Microduck RL](https://github.com/pollen-robotics/microduck_rl)
- [MjLab](https://github.com/mujocolab/mjlab)
- [MuJoCo](https://mujoco.org/)
- [BAM](https://github.com/Rhoban/bam)
