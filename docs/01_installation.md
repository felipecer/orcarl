# Setting up the environment

ORCA-RL compiles its C++ engine during installation, so a compiler is needed. It has been tested on Linux (Ubuntu under
WSL2) with Python 3.11 and 3.12.

## 1. System requirements

- Python 3.10, 3.11 or 3.12
- A C++17 compiler with OpenMP
- Git

**Ubuntu / Debian / WSL**

```bash
sudo apt update
sudo apt install build-essential git python3-venv python3-dev
```

**Windows**: use [WSL2](https://learn.microsoft.com/windows/wsl/install) with Ubuntu and follow the Linux steps.

**macOS** (not tested): install the Xcode command line tools and OpenMP from Homebrew with
`xcode-select --install` and `brew install llvm`.

## 2. Get the code

```bash
git clone https://github.com/felipecer/orcarl.git
cd orcarl
```

## 3. Create a Python environment

With `venv`:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Or with conda:

```bash
conda create -n orcarl python=3.11
conda activate orcarl
```

## 4. Install

```bash
pip install ".[train]"
```

This compiles the engine (about a minute) and installs the platform, Stable-Baselines3 and TensorBoard. Variants:

| Command | Installs |
|---|---|
| `pip install .` | The platform only |
| `pip install ".[train]"` | Plus Stable-Baselines3 and TensorBoard |
| `pip install ".[train,dev]"` | Plus pytest |
| `pip install -e ".[train]"` | Editable: Python changes apply without reinstalling |

On Linux, `pip` installs PyTorch with CUDA by default. To get the smaller CPU version, install it first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 5. Check the installation

```bash
python examples/run_env.py --env circle --level 0
```

It runs one episode with the robot following ORCA and prints the number of steps, whether it reached the goal, and the
return. To see it, open a window or save a video:

```bash
python examples/run_env.py --env circle --level 0 --show
python examples/run_env.py --env metro --video videos/metro.mp4 --fps 20
```

To run the test suite:

```bash
pip install ".[dev]"
pytest
```

## Troubleshooting

- **`error: command 'g++' failed` or `'gcc' failed: No such file or directory`**: install the compiler (step 1).
- **`Python.h: No such file or directory`**: install `python3-dev`, or use a conda environment.
- **`Illegal instruction`**: the engine is compiled for the processor of the machine that installs it. Reinstall on the
  machine where it runs: `pip install --force-reinstall --no-deps --no-cache-dir .`
- **No window appears with `--show`**: there is no graphical display (remote server, WSL without WSLg). Use `--video`.

Next: [training an agent with Stable-Baselines3](02_training_sb3.md).
