"""What a harness is built from: a model that writes and checks a scene with tools, in a loop.

Both examples (``examples/minimal-mujoco`` and ``examples/robosimstudio``) are made of these parts:

- :mod:`.loop`: :func:`~.loop.run_tool_loop`, the model loop. It knows nothing about any simulator:
  it takes a model and a tool set, and stops at the model's ``finish`` or at its limits.
- :mod:`.tools`: :class:`~.tools.FolderTools`, the tools every harness has (the output folder's
  files, ``check_scene`` and ``finish``), which a simulator's tool set extends.
- :mod:`.scripted`: :class:`~.scripted.ScriptedModel`, a fixed list of tool calls in place of the
  model, so a job proves the packages and the simulator without spending tokens.
- :mod:`.prompt`: the first message: the robot, the episode, the limits and a few camera frames.
- :mod:`.video`: camera frames with ffmpeg, and PNG images.

A harness needs ``openai`` for :class:`~.loop.OpenAIModel`, ``pyarrow`` to read telemetry and,
in a job (whose base has no ffmpeg), ``imageio-ffmpeg``; it lists them in its own dependencies.
"""
