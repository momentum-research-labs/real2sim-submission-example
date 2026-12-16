"""The RoboSimStudio harness: a model rebuilds the recorded scene in RoboSimStudio, on its live page.

:class:`~robosimstudio_harness.pipeline.RoboSimStudioPipeline` is the ``Real2SimPipeline``;
:class:`~robosimstudio_harness.scripted.ScriptedRoboSimStudioPipeline` runs it with a fixed list of
tool calls in place of the model. The tools are in :mod:`.tools`, starting and stopping the live page
in :mod:`.live_page`, and RoboSimStudio's documents the model reads in ``docs/`` (Apache-2.0).
"""
