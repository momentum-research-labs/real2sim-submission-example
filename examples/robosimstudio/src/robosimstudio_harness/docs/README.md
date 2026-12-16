# RoboSimStudio documents the RoboSimStudio harness reads

Copied unchanged from [RoboSimStudio](https://github.com/robosimstudio/robosimstudio) at commit
`73739abe`, the commit the `robosimstudio-python3.12` base installs. RoboSimStudio is licensed
under the Apache License 2.0; its `LICENSE` and `NOTICE` are here beside the copies.

| File here | In RoboSimStudio |
|---|---|
| `AGENTS.md` | `AGENTS.md` |
| `SKILL.md` | `.claude/skills/real-to-sim/SKILL.md` |
| `REFERENCE.md` | `examples/live/REFERENCE.md` |
| `scene.py.txt` | `examples/live/scene.py`, renamed so it is not Python source of this package |
| `LICENSE`, `NOTICE` | `LICENSE`, `NOTICE` |

`harnesses/robosimstudio.py` puts the first three into the model's instructions and starts each
build's `scene.py` from the fourth. Replace them together when the base's RoboSimStudio commit
changes.
