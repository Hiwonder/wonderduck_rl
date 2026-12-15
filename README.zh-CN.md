<div align="center">

<img src="https://raw.githubusercontent.com/Hiwonder/wonderduck/main/docs/media/simulator-arena-en.jpg" alt="WonderDuck RL 强化学习与网页仿真" width="92%" />

# WonderDuck RL

**WonderDuck 双足机器鸭 MuJoCo Warp 强化学习训练与 Sim-to-Real 部署工程**

[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Models: CC BY-NC-SA 4.0](https://img.shields.io/badge/Models-CC%20BY--NC--SA%204.0-orange.svg)](LICENSE-WONDERDUCK-MODELS.md)
[![Online Simulator](https://img.shields.io/badge/在线仿真器-立即体验-brightgreen.svg)](https://wonderrl.hiwonder.com.cn/WonderDuck/Simulator/)
[![Main Repo](https://img.shields.io/badge/板端主仓-Hiwonder%2Fwonderduck-black.svg)](https://github.com/Hiwonder/wonderduck)

[**体验在线浏览器仿真器**](https://wonderrl.hiwonder.com.cn/WonderDuck/Simulator/) · [**板端主仓库**](https://github.com/Hiwonder/wonderduck) · [**WonderDuck Studio**](https://github.com/Hiwonder/wonderduck_studio) · [**开源硬件 CAD/PCB**](https://github.com/Hiwonder/wonderduck_hardware) · [**天猫购买整机**](https://detail.tmall.com/item.htm?id=1098489279281)

[English](README.md) | **简体中文**

</div>

---

WonderDuck RL 为 Hiwonder 的 WonderDuck 双足机器人提供强化学习训练环境。
项目使用 MuJoCo Warp 和 PPO 训练行走、跌倒恢复、坐站切换、地面拾取和踢球策略，
并提供 WonderDuck 的 MJCF 模型、执行器标定参数、任务配置、浏览器回放和 ONNX 导出工具。

训练基于 `mjlab` 和 `rsl_rl`。

> [!TIP]
> 如果你更倾向零代码可视化训练，可直接下载 **WonderRL 桌面端**（内置 PPO 训练、仿真预览与导出流程）：
> [Windows (.exe)](https://wonder-hub.oss-cn-shenzhen.aliyuncs.com/wonderrl/releases/latest/WonderRL-windows-x64.exe) · [macOS Apple Silicon (.dmg)](https://wonder-hub.oss-cn-shenzhen.aliyuncs.com/wonderrl/releases/latest/WonderRL-macos-arm64.dmg) · [Linux (.deb)](https://wonder-hub.oss-cn-shenzhen.aliyuncs.com/wonderrl/releases/latest/WonderRL-linux-x64.deb)

---

## WonderDuck 全栈开源生态联动

| 组件 | 仓库 / 入口 | 职责定位 |
| :--- | :--- | :--- |
| **强化学习训练工程** | **[Hiwonder/wonderduck_rl](https://github.com/Hiwonder/wonderduck_rl)** *（本仓库）* | MuJoCo Warp PPO 训练（`mjlab` + `rsl_rl`）、BAM 执行器建模与 ONNX 导出 |
| **在线浏览器仿真器** | **[wonderrl.hiwonder.com.cn](https://wonderrl.hiwonder.com.cn/WonderDuck/Simulator/)** | 免安装浏览器快速体验内置动作策略（[海外英文版](https://wonderrl.hiwonder.com/WonderDuck/Simulator/)） |
| **Web 控制台 (Studio)** | **[Hiwonder/wonderduck_studio](https://github.com/Hiwonder/wonderduck_studio)** | 在 `:8090` 控制台「模型管理」中直接上传导出的 `.onnx` 策略并下发真机 |
| **板端主控运行时** | **[Hiwonder/wonderduck](https://github.com/Hiwonder/wonderduck)** | Rust 实时控制程序（`robotd`）在 RK3566 上以 50 Hz 执行 ONNX 策略 |
| **开源硬件与结构** | **[Hiwonder/wonderduck_hardware](https://github.com/Hiwonder/wonderduck_hardware)** | 45 个 3D 结构 STL 文件与 RK3566 / 电源板原理图（`CC BY-NC-SA 4.0`） |

---

## 快速开始

安装 `uv`，并使用支持 CUDA 的 NVIDIA GPU（本地训练推荐 RTX 3060 及以上）进行训练。项目使用 Python 3.12（[uv 安装指南](https://docs.astral.sh/uv/getting-started/installation/)）。

```bash
git clone https://github.com/Hiwonder/wonderduck_rl.git
cd wonderduck_rl
uv sync --locked
uv run list-envs
```

如果在 DGX Spark 等 ARM 系统上下载 CUDA 软件包时超时，
可以运行 `UV_HTTP_TIMEOUT=600 uv sync --locked`。

正式训练前，先用 64 个并行环境运行 5 轮冒烟测试：

```bash
uv run train Mjlab-Velocity-Flat-Wonderduck \
  --env.scene.num-envs 64 --agent.max-iterations 5

uv run train Mjlab-Velocity-Flat-Wonderduck --env.scene.num-envs 4096
```

## 回放、续训与导出

行走任务的训练日志与检查点保存在 `logs/rsl_rl/wonderduck_velocity/` 下。
将 `checkpoint` 设为对应训练运行中 `model_N.pt` 文件的路径。

```bash
checkpoint=/path/to/model_N.pt

uv run play Mjlab-Velocity-Flat-Wonderduck --checkpoint-file "$checkpoint"

uv run train Mjlab-Velocity-Flat-Wonderduck --init-checkpoint "$checkpoint"

uv run scripts/export.py Mjlab-Velocity-Flat-Wonderduck \
  --checkpoint-file "$checkpoint" --onnx-file walking.onnx
```

导出的 ONNX 模型包含训练得到的观测归一化器。回放、续训与导出时，
请使用与检查点对应的任务 ID。

### ONNX 网页回放

- **在线推理演示**：https://wonderrl.hiwonder.com.cn/WonderDuck/Simulator/

```bash
uv run scripts/replay_policy.py stand /path/to/standing.onnx
```

回放在 CPU 上运行。网页使用仓库内机器人原始网格的精细外观，切换到碰撞视图可查看仿真使用的网格。
网页默认监听所有网络接口。
本机可打开 `http://localhost:8765`，局域网内的其他设备可打开
`http://<回放机器的局域网IP>:8765`。网页提供仿真速度和施力控制。
起身任务还可选择直立、俯卧、仰卧或侧卧开局。
要使用训练时的机器人版本，可通过 `--robot-dir /path/to/robot-assets` 指定模型目录。
该目录需包含配套的 `mujoco/` 和 `display/` 文件。

任务类型支持 `velocity`、`stand`、`velstand`、`sitstand`、`ground-pick`、
`ball-kick-left` 和 `ball-kick-right`。用 `--port` 可以更换端口。

---

## 部署到 WonderDuck 真机（Sim-to-Real）

通过 `replay_policy.py` 或 **WonderRL 桌面端**完成训练后仿真验证并确认表现稳定后，按以下三步把 `.onnx` 策略部署到实体机器鸭：

1. 将 WonderDuck 接入 Wi-Fi，在浏览器打开 **[WonderDuck Studio](https://github.com/Hiwonder/wonderduck_studio)**（`http://<设备IP>:8090`）。
2. 进入「**模型管理**」页面，上传你导出的 `.onnx` 文件（例如 `walking.onnx`）并绑定到对应的动作槽位。
3. 点击应用后，板端 **[Hiwonder/wonderduck](https://github.com/Hiwonder/wonderduck)**（`robotd`）会立即加载 ONNX Runtime 策略并以 `50 Hz` 控制真机，无需重新编译刷机。

---

## WonderDuck 任务

| 任务 ID | 行为 |
| --- | --- |
| `Mjlab-Velocity-Flat-Wonderduck` | 在平地行走并跟踪速度与头部姿态指令 |
| `Mjlab-StandUp-Flat-Wonderduck` | 从地面起身并稳定站立 |
| `Mjlab-SitStand-Flat-Wonderduck` | 按指令在坐姿和站姿之间切换 |
| `Mjlab-GroundPick-Flat-Wonderduck` | 低头使喙接触地面，随后恢复站姿 |
| `Mjlab-BallKick-Left-Flat-Wonderduck` | 用左脚踢球 |
| `Mjlab-BallKick-Right-Flat-Wonderduck` | 用右脚踢球 |

## 项目结构

- WonderDuck 任务注册、奖励函数与训练配置。
  [任务代码](src/mjlab_microduck/wonderduck/tasks/)
- 机器人 MJCF、网格和执行器标定参数。
  [机器人资源](src/mjlab_microduck/wonderduck/robot/wonderduck/)
- WonderDuck 的 BAM 执行器模型。
  [执行器实现](src/mjlab_microduck/wonderduck/actuator/)

## 资料与购买

- **官方课程与 Wiki**：[幻尔课程中心](https://hiwonder.com.cn/course.html) · [英文 Wiki](https://wiki.hiwonder.com/projects/WonderDuck/en/latest/)
- **购买渠道**：[天猫官方店](https://detail.tmall.com/item.htm?id=1098489279281) · [国内产品页](https://hiwonder.com.cn/product-detail/WonderDuck.html) · [海外官网](https://www.hiwonder.com/products/wonderduck?variant=44712030797911&utm_source=gi) · [Amazon US](https://www.amazon.com/dp/B0HT3L5KDB)
- **交流社区**：[Hiwonder 中文社区](https://forum.hiwonder.com.cn/) · [Global Forum](https://forum.hiwonder.com/)

## 许可证

代码采用 Apache 2.0 许可证。[LICENSE](LICENSE)

下列许可文件中列出的 WonderDuck 模型和随仓提供的上游模型采用 CC BY-NC-SA 4.0 许可证。
[WonderDuck 模型许可](LICENSE-WONDERDUCK-MODELS.md) · [上游模型许可](LICENSE-MODELS.md)

## 致谢

- [MicroDuck](https://github.com/pollen-robotics/microduck)
- [Microduck RL](https://github.com/pollen-robotics/microduck_rl)
- [MjLab](https://github.com/mujocolab/mjlab)
- [MuJoCo](https://mujoco.org/)
- [BAM](https://github.com/Rhoban/bam)
