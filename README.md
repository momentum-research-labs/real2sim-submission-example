# Submit a Real2Sim pipeline

A Real2Sim pipeline turns a recorded robot episode and an optional robot URDF into a runnable simulation. The benchmark opens that simulation twice. Open-loop evaluation replays the recorded actions. Closed-loop evaluation runs a fixed policy against the simulated camera images and robot state.

Use this template to create your submission repository. You may copy and adapt this example for your Real2Sim submission. [Class interface](submissions/pipeline.py) · [Worked examples](#worked-examples) · [Panda10 RawAstra example](submission_example/raw_astra.py)

## What you provide

A submission is a project folder with three things in it. The [worked examples](#worked-examples) have all three.

1. **Your pipeline**: a `Real2SimPipeline` subclass whose `build` turns an episode into a scene ([Implement one method](#implement-one-method)). `pipeline` in your `[tool.real2sim]` table names it.
2. **A `Simulation` for your simulator**, unless one we ship opens your scene. Every scene is reached only through `Simulation` ([Every scene opens as a Simulation](#every-scene-opens-as-a-simulation)). We ship `MujocoSimulation` for `SceneFormat.MJCF` and `RoboSimStudioSimulation` for `SceneFormat.ROBOSIMSTUDIO`. For any other simulator, return `SceneFormat.ADAPTER` and give your pipeline an `open_scene(entrypoint)` that yields your own `Simulation`.
3. **Your dependencies**: `pyproject.toml` with its `[project]` dependencies and the [`[tool.real2sim]` table](#declare-what-your-pipeline-needs), and `requirements.lock`, every dependency pinned with `==` and its hashes ([Send your project](#send-your-project)).

How we turn those into what runs:

1. **Package.** `python -m submissions.package` writes your package's own wheel from its source files, without running a build tool. It downloads every locked dependency that has a Linux x86_64 wheel for CPython 3.12, checked against your hashes. A dependency that publishes only source, or that you lock from git at a commit, is built into a wheel in a `manylinux_2_28` container with its network off. The result is one zip: your `pyproject.toml`, `requirements.txt` (each wheel and its sha256), `built.json` (what was built from source) and `wheels/`.
2. **Start from a clean base.** The job starts the public image of your declared `base`, pinned by digest, and runs that base's setup ([Bases](#bases)). Nothing of yours is in the image.
3. **Install.** The job installs the zip's wheels offline with `pip install --require-hashes`, then runs `pip check`. Installing runs none of your code.
4. **Build and check.** The job constructs your pipeline with no arguments and calls `build`. It then opens the scene as a `Simulation` and runs the structural check ([`submissions.contract`](submissions/contract.py)).

You can do the first and third steps yourself: [Package and check it yourself](#package-and-check-it-yourself).

## Worked examples

Two complete submissions, each a project folder laid out exactly as yours would be. In each one, a model builds the scene with tools, in a loop. They are the harnesses the benchmark team runs.

| Example | Scene | Base | What it shows |
| --- | --- | --- | --- |
| [`examples/minimal-mujoco`](examples/minimal-mujoco) | `SceneFormat.MJCF` | `cpu-python3.12` | A model converts the URDF to MuJoCo and writes `scene.xml`. It renders the scene and compares it with the recording: frames side by side, and each joint's tracking error. `python -m minimal_mujoco.side_by_side` writes a video of a built scene beside the recording. |
| [`examples/robosimstudio`](examples/robosimstudio) | `SceneFormat.ROBOSIMSTUDIO` | `robosimstudio-python3.12`, GPU | A model edits a RoboSimStudio `scene.py` on RoboSimStudio's live page and runs its `ctl` commands. RoboSimStudio is locked from git at a commit. The scene renders with the tiled renderer unless `ROBOSIMSTUDIO_RENDERER` names another. `ScriptedRoboSimStudioPipeline` replaces the model with a fixed list of tool calls: a few minutes of GPU, no tokens, run before a full build. |

Both are built from parts in this package that you can reuse:

- [`submissions.episode`](submissions/episode.py): reads the [episode directory](EPISODE.md) and each joint's recorded positions, in episode order.
- [`submissions.contract`](submissions/contract.py): the structural check. A harness runs it on its own scene while it builds.
- [`submissions.harness`](submissions/harness/__init__.py): the parts of a model-driven harness.
  - `run_tool_loop` takes a model and a tool set, and knows nothing about the simulator.
  - `FolderTools` holds the file tools plus `check_scene` and `finish`; your simulator's tools extend it.
  - `ScriptedModel` plays a fixed list of tool calls in place of a model.
  - There are also helpers for the first message, ffmpeg and PNG.

The examples pin this interface by its archive at an earlier commit, the newest one with these parts: a commit cannot pin itself. `python examples/repin.py <commit> <archive sha256>` moves both examples to another commit. Package either one from its folder:

```sh
cd examples/minimal-mujoco
python -m submissions.package --project . --out minimal-mujoco.zip
python -m submissions.check minimal-mujoco.zip
```

The tests run both examples on CPU, with fake models and a stand-in for RoboSimStudio (`tests/test_example_*.py`).

## Implement one method

```python
class Real2SimPipeline(ABC):
    @abstractmethod
    def build(self, inputs: PipelineInput, output_dir: Path) -> PipelineOutput:
        ...
```

Import `Real2SimPipeline`, `PipelineInput`, `PipelineOutput` and `SceneFormat` from `submissions`. The benchmark instantiates your class with no arguments.

| Argument or result | What your implementation does |
| --- | --- |
| `inputs.episode` | Read the recorded episode: a directory with `episode.json`, `telemetry.parquet` and one video per camera, whatever format the recording arrived in. [Episode directory](EPISODE.md) lists every file, what it holds, and how the telemetry maps to the robot's joints. The Panda10 reference uses a prepared episode archive instead. |
| `inputs.robot_urdf` | Read this robot description when supplied. Its default is `None`. |
| `output_dir` | Write the scene and everything it needs under this empty directory. Keep the source recording and robot file read-only. |
| `PipelineOutput` | Return the scene format and a path relative to `output_dir`, such as `PipelineOutput(SceneFormat.MJCF, Path("scene.xml"))`. The benchmark can move the directory before it opens the scene. Raise an exception if construction fails. |

Choose the format your pipeline produces.

| Format | What the benchmark opens |
| --- | --- |
| `SceneFormat.MJCF` | A self-contained MuJoCo XML file, opened with our `MujocoSimulation` ([submissions/mjcf.py](submissions/mjcf.py)). It needs at least one named camera, and one `<position>` actuator per joint it drives, named after that joint (a hinge or slide joint, unit gear): the recorded joints first, in episode order, then position actuators for the robot's other joints, each named after its joint, may follow. An optional `gripper_close` actuator comes last. Every file it names must be inside `output_dir`. |
| `SceneFormat.ROBOSIMSTUDIO` | A [RoboSimStudio](https://github.com/robosimstudio/robosimstudio) `scene.py` that binds `scene` (an `rss.Scene`) or a built `sim`, as RoboSimStudio's live page expects, with its assets and helper modules beside it. Opened with our `RoboSimStudioSimulation` ([submissions/robosimstudio.py](submissions/robosimstudio.py)): it drives the robot's arm joints, in the order an optional `JOINTS` list gives (the recorded joints first), its first gripper, and renders every camera the scene declares. Needs `base = "robosimstudio-python3.12"`. |
| `SceneFormat.PANDA10` | A native Panda10 candidate archive containing the reconstructed scene, its assets and episode data. RawAstra returns `candidate.tar.gz`. |
| `SceneFormat.ADAPTER` | A scene in a simulator of your choosing: a file or directory your class reopens with `open_scene(entrypoint)`. The context manager yields a fresh `Simulation`. [Adapter and simulation types](submissions/__init__.py) |

## Every scene opens as a Simulation

The benchmark reaches a scene only through `Simulation` ([submissions/\_\_init\_\_.py](submissions/__init__.py)), whatever its format: `submissions.open_output(output, output_dir, pipeline)` opens an MJCF scene with `MujocoSimulation`, a RoboSimStudio scene with `RoboSimStudioSimulation`, and an adapter scene with your `open_scene`.

| Member | What it gives |
| --- | --- |
| `joints` | The joints it drives, by name: the recorded joints first, in episode order, then any of the robot's other joints. |
| `observe()` | An `Observation`: one `(height, width, 3)` uint8 image per named camera, one position per joint in `joints`, and gripper closure from 0 to 1. |
| `step(action, dt_s)` | Advances `dt_s` seconds toward the `Action`'s targets. `joint_position` follows `joints`; a shorter one sets the first joints only, such as the recorded ones, and the rest hold their last target. |
| `time_s` | Simulated seconds since the scene opened. |
| `scoring_state()` | The physical state a task's evaluator measures, as JSON. |

After your build returns, the benchmark checks the scene the same way for every format. It opens it; `joints` starts with the recorded joints in episode order and names each joint once; `observe()` gives at least one image, all as above, and finite joint positions; holding the observed positions for 200 steps of 0.02 s keeps every observation finite and advances `time_s`; and `scoring_state()` is JSON without NaN or infinity. Opening an adapter scene runs your code, so the check runs in your pipeline's environment.

`MujocoSimulation` needs MuJoCo. A pipeline that returns MJCF depends on this package with its `mujoco` extra, `real2sim-submission-example[mujoco] @ …`; one for another simulator leaves it out.

## Try the interface locally

From this repository, use Python 3.11 or newer.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[test]'
python -m unittest discover -s tests -v
```

With uv: `uv run --frozen --extra test python -m unittest discover -s tests`. The tests run on CPU without API credentials. One builds a synthetic MuJoCo scene, moves the output directory, then drives the joint with recorded targets and with feedback from its simulated position. Another exercises RawAstra with local model and workspace responses, with and without a robot URDF.

## The RawAstra reference

`submission_example.raw_astra:RawAstra` implements the original Panda10 Raw construction loop. On PANDA‑01, Astra reconstructed a scene for placing an orange can in a black bowl over 84 model responses and 83 workspace calls. The example sends the same initial prompt, executes the requested file, image and simulator operations, and submits their results to the next model turn. [Implementation](submission_example/raw_astra.py) · [Workspace transport](submission_example/astra_workspace.py)

A live reference build requires a prepared Panda10 episode, a Linux NVIDIA Docker host, access to `gpt-6.2-astra` through `OPENAI_API_KEY`, and the benchmark's constructor image configured as `REAL2SIM_ASTRA_IMAGE`. Contact the benchmark team for the Panda10 inputs and runtime. Live builds make billable OpenAI calls and send the model the episode text and any images it inspects.

```python
from pathlib import Path
from submission_example.raw_astra import RawAstra
from submissions import PipelineInput

output = Path("astra-scene")
output.mkdir()
inputs = PipelineInput(episode=Path("prepared-episode.tar.gz"))
# Supply robot_urdf=Path("robot.urdf") when the episode needs it.
result = RawAstra().build(inputs, output)
print(result.resolve(output))
```

## Declare what your pipeline needs

Add a `[tool.real2sim]` table to your submission's `pyproject.toml`. The benchmark runs your pipeline from it, and `submissions.load_requirements` checks it against the same rules.

```toml
[tool.real2sim]
pipeline = "my_submission.pipeline:MyPipeline"
base = "cuda12-python3.12"
timeout_seconds = 7200
network = true
secrets = ["OPENAI_API_KEY"]

[tool.real2sim.compute]
gpu = true
gpu_memory_gb = 16
```

| Key | What you declare |
| --- | --- |
| `pipeline` | The import path of your `Real2SimPipeline` class. Required. |
| `base` | The image the benchmark runs yours on: `cpu-python3.12`, `cuda12-python3.12`, or `robosimstudio-python3.12` (the CUDA base with a GPU renderer's system libraries; needs `compute.gpu = true`). All run Python 3.12 on Linux x86_64; see [Bases](#bases). Required. |
| `timeout_seconds` | The longest one build may take. Required. |
| `network` | Whether the build needs internet access, for example to call a model API. Defaults to `false`. |
| `secrets` | Names of the environment variables your build reads credentials from. List names only, never values. Defaults to none. |
| `compute.gpu` | Whether the build needs an NVIDIA GPU. Needs `base = "cuda12-python3.12"` or `"robosimstudio-python3.12"`. Defaults to `false`, CPU only. |
| `compute.gpu_memory_gb` | The GPU memory the build needs, in gigabytes. Only with `gpu = true`. |
| `compute.graphics` | Whether the build needs the GPU's graphics stack (Vulkan, EGL, OptiX) in its container, as a ray-traced renderer does. Only with `gpu = true`. Defaults to `false`. |

The benchmark decides whether to grant each request. It maps your compute request to its own hardware, supplies only the secrets it agrees to provide, and may lower the time limit or decline the submission. Check your table locally:

```sh
python -c "from pathlib import Path; from submissions import load_requirements; print(load_requirements(Path('pyproject.toml')))"
```

## Send your project

Send your project's source folder, not built packages. The benchmark team reads your code before it runs, then packages it and every dependency for the runner. Lay the folder out like this:

```
my-submission/
├── pyproject.toml        # [project] name, version and dependencies, and the [tool.real2sim] table
├── requirements.lock     # every dependency pinned to one version, with its hashes
└── src/
    └── my_submission/    # the package your `pipeline` import path names
        ├── __init__.py
        └── pipeline.py
```

The package can also sit at the top level, as `my_submission/`, instead of under `src/`. Keep everything your pipeline loads inside the package, such as prompts and small model files. A pipeline may fetch other files at run time only if it declares `network = true`.

**Write the lock** with [uv](https://docs.astral.sh/uv/), from the folder:

```sh
uv pip compile pyproject.toml --python-version 3.12 --python-platform x86_64-manylinux_2_35 \
    --generate-hashes --no-header -o requirements.lock
```

This pins every dependency, including the ones your dependencies need, for the runner's Python 3.12 on Linux x86_64, wherever you run it. Run it again whenever you change `dependencies`. A package from NVIDIA's index, such as `ovrtx`, needs `--extra-index-url https://pypi.nvidia.com` too; uv then looks there first, which is what keeps it from taking PyPI's same-named `ovrtx` source archive.

**What we accept:**

- **Pure Python source in your package.** We build its wheel ourselves from your files, without running a build tool, so `setup.py` and `setup.cfg` are refused. So are compiled files (`.so`, `.pyd`, `.dylib`, `.dll`) and links, because we cannot read them.
- **Dependencies from PyPI or NVIDIA's index** (`https://pypi.nvidia.com`), each pinned with `==` and hashed in the lock. Prebuilt Linux wheels are downloaded and checked against your hashes. A dependency that publishes only source (C code, say) is built from the source archive your lock pins by hash, in a `manylinux_2_28` x86_64 container with its network off, and the compiled wheel ships in the zip. A package that builds with CUDA's toolchain (`.cu` files, `CUDAExtension`, `nvcc`) is refused: depend on a version with a wheel. Your own package stays pure Python.
- **Dependencies from git**, pinned to a full 40-character commit: `name @ git+https://host/owner/repo.git@<commit>`, upstream or your fork, from a public repository (no credentials). A branch, tag or short commit is refused. We clone the repository, check out that commit and build its wheel in the same container, compiled or not. `uv pip compile` writes these lines for you, without hashes; the commit fixes the source.
- **What was built is recorded:** `built.json` in the zip lists each dependency built from source, its source (repository and commit, or source archive and sha256), its wheel's sha256, and whether it is compiled.
- **This interface by its GitHub archive**, the one URL a lock may contain:

  ```toml
  dependencies = [
      "real2sim-submission-example @ https://github.com/momentum-research-labs/real2sim-submission-example/archive/<commit>.tar.gz",
  ]
  ```

Ask the benchmark team which commit the runner uses, and pin that one.

**How it runs.** The runner starts each build from your declared `base`, installs your packaged wheels offline, each checked against its hash, then calls your pipeline. Installing runs none of your code; your code first runs when the build starts. Packaging fails with a message naming the file or line to change.

## Package and check it yourself

The benchmark packages your folder with this repository's own code, so you can produce the same zip, then install it into your base the way a job does:

```sh
python -m pip install 'real2sim-submission-example @ https://github.com/momentum-research-labs/real2sim-submission-example/archive/<commit>.tar.gz'
python -m submissions.package --project ./my-submission --out submission.zip
python -m submissions.check submission.zip
```

`submissions.package` needs pip, git, the internet and, to build any dependency from source or git, Docker that runs `linux/amd64` images; without Docker it stops with a message saying so. `submissions.check` needs Docker that runs `linux/amd64` images (on an Apple-silicon Mac, one with Rosetta or QEMU). It starts your base's public image, runs the base's setup, installs the zip with the job's commands (offline, by hash, then `pip check`), and imports your pipeline class. It does not run a build, which needs an episode and, on the GPU bases, a GPU. If it passes, your zip installs and imports in a job.

## Bases

A base holds only what pip cannot install: the operating system, Python 3.12, and the system libraries a renderer needs. Everything else, a simulator included, is a dependency you lock and ship. Each is a public image pinned by digest plus a setup step the job runs first; both are in [`submissions/bases.py`](submissions/bases.py).

| Base | Image | What it holds | GPU |
| --- | --- | --- | --- |
| `cpu-python3.12` | `python:3.12-slim-bookworm` | Debian 12 (glibc 2.36), Python 3.12, Mesa OpenGL through EGL | None in the container |
| `cuda12-python3.12` | `nvidia/cuda:12.8.1-runtime-ubuntu24.04` | Ubuntu 24.04 (glibc 2.39), Python 3.12, CUDA 12.8 runtime, Mesa OpenGL through EGL | CUDA, through the host's NVIDIA driver |
| `robosimstudio-python3.12` | `nvidia/cuda:12.8.1-runtime-ubuntu24.04` | The CUDA base, plus the Vulkan and GLVND loaders and X11 client libraries a GPU renderer opens | CUDA; with `compute.graphics`, the host driver's Vulkan, EGL and OptiX (RTX) libraries |

Every base:

- **Wheels:** CPython 3.12 on Linux x86_64, `manylinux_2_35` or older.
- **GPUs:** `compute.gpu_memory_gb` picks the smallest that holds it: T4 (16 GB), L4 or A10G (24 GB), L40S (48 GB), or larger. `compute.graphics` needs ray-tracing cores, so T4, L4, A10G or L40S. The host's NVIDIA driver supports CUDA 12.8; its exact version is not fixed.
- **Installing is offline:** only your zip's wheels, each checked against its hash.
- **The zip:** at most 10,000 entries and 16 GiB unpacked.
- **Time:** a build runs at most 4 hours; a longer `timeout_seconds` is lowered.
- **Network at build time:** declare `network = true` if your build needs it.

## Share your submission

Send the benchmark team your project folder, as a zip or a link to its repository at a fixed commit. Its `[tool.real2sim]` table tells the team how to build and run your pipeline. [Email the Real2Sim team](mailto:real2sim@momentumbots.io) · [Benchmark and submission contact](https://real2sim.bot/#contact)
