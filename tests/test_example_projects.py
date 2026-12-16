"""The example folders are submission projects packaging accepts, pinned to one interface commit."""
import re
import tempfile
import unittest
from pathlib import Path

from submissions import load_requirements
from submissions.package import INTERFACE, LOCK, project_wheel, read_lock, read_project

import examples_support  # noqa: F401  (puts the examples' src/ folders on the path)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
PROJECTS = sorted(folder for folder in EXAMPLES.iterdir() if (folder / LOCK).is_file())


class ExampleProjectsTest(unittest.TestCase):
    def test_each_example_is_a_project_packaging_accepts(self):
        self.assertEqual([folder.name for folder in PROJECTS], ["minimal-mujoco", "robosimstudio"])
        for folder in PROJECTS:
            with self.subTest(example=folder.name):
                project = read_project(folder)
                module = project.requirements.pipeline.split(":")[0]
                wheel = project_wheel(project)[0]
                self.assertTrue(wheel.endswith("-py3-none-any.whl"), wheel)
                self.assertTrue((folder / "src" / Path(*module.split("."))).with_suffix(".py").is_file())

    def test_both_examples_pin_one_interface_archive_in_their_pyproject_and_lock(self):
        pins = set()
        for folder in PROJECTS:
            locked = [r.pin for r in read_lock((folder / LOCK).read_text()) if r.name == INTERFACE]
            declared = re.findall(r"@ (https://\S+\.tar\.gz)", (folder / "pyproject.toml").read_text())
            self.assertEqual(locked, [f"@ {url}" for url in declared], folder.name)
            pins.update(locked)
        self.assertEqual(len(pins), 1, pins)


    def test_the_robosimstudio_example_packages_as_a_scripted_run_by_two_line_changes(self):
        # Momentum's `package-robosimstudio --scripted` changes exactly these lines; keep them.
        from robosimstudio_harness.scripted import ScriptedRoboSimStudioPipeline

        text = (EXAMPLES / "robosimstudio" / "pyproject.toml").read_text()
        scripted = {'pipeline = "robosimstudio_harness.pipeline:RoboSimStudioPipeline"':
                    'pipeline = "robosimstudio_harness.scripted:ScriptedRoboSimStudioPipeline"',
                    'secrets = ["OPENAI_API_KEY"]': "secrets = []"}
        for line, replacement in scripted.items():
            self.assertEqual(text.count(line), 1, line)
            text = text.replace(line, replacement)
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "pyproject.toml"
        path.write_text(text)
        requirements = load_requirements(path)
        module, name = requirements.pipeline.split(":")
        self.assertIs(getattr(__import__(module, fromlist=[name]), name), ScriptedRoboSimStudioPipeline)
        self.assertEqual(requirements.secrets, ())


if __name__ == "__main__":
    unittest.main()
