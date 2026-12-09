# Submit a Real2Sim pipeline

A Real2Sim pipeline turns a recorded robot episode and an optional robot URDF into a runnable simulation. The benchmark opens that simulation twice. Open-loop evaluation replays the recorded actions. Closed-loop evaluation runs a fixed policy against the simulated camera images and robot state.

Use this template to create your submission repository. You may copy and adapt this example for your Real2Sim submission. [Class interface](submissions/pipeline.py) · [Panda10 RawAstra example](submission_example/raw_astra.py)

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
| `SceneFormat.MJCF` | A self-contained MuJoCo XML file with named cameras and position actuators named after the recorded joints, in episode order. An optional `gripper_close` actuator comes last. |
| `SceneFormat.PANDA10` | A native Panda10 candidate archive containing the reconstructed scene, its assets and episode data. RawAstra returns `candidate.tar.gz`. |
| `SceneFormat.ADAPTER` | A file or directory your class reopens with `open_scene(entrypoint)`. The context manager yields a fresh simulation exposing `time_s`, `observe()`, `step(action, dt_s)` and `scoring_state()`. [Adapter and simulation types](submissions/__init__.py) |

## Try the interface locally

From this repository, use Python 3.11 or newer.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[test]'
python -m unittest discover -s tests -v
```

The tests run on CPU without API credentials. One builds a synthetic MuJoCo scene, moves the output directory, then drives the joint with recorded targets and with feedback from its simulated position. Another exercises RawAstra with local model and workspace responses, with and without a robot URDF.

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

## Share your submission

Send the benchmark team your repository URL, the commit to evaluate, and the import path of your class (for example, `my_submission.pipeline:MyPipeline`). Include the install command and any runtime or accelerator requirements so the team can reproduce the build. [Email the Real2Sim team](mailto:real2sim@momentumbots.io) · [Benchmark and submission contact](https://real2sim.bot/#contact)
