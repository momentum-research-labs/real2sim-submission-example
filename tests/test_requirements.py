"""Read and check a pipeline's [tool.real2sim] declaration."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from submissions import Base, Compute, PipelineRequirements, load_requirements


def load(text: str) -> PipelineRequirements:
    with TemporaryDirectory() as tmp:
        pyproject = Path(tmp) / "pyproject.toml"
        pyproject.write_text(text)
        return load_requirements(pyproject)


class RequirementsTest(unittest.TestCase):
    def test_full_declaration(self):
        requirements = load(f"""
            [project]
            name = "my-submission"

            [tool.real2sim]
            pipeline = "my_submission.pipeline:MyPipeline"
            base = "cuda12-python3.12"
            timeout_seconds = 7200
            network = true
            secrets = ["OPENAI_API_KEY"]

            [tool.real2sim.compute]
            gpu = true
            gpu_memory_gb = 16
            """)
        self.assertEqual(requirements, PipelineRequirements(
            pipeline="my_submission.pipeline:MyPipeline", base=Base.CUDA12, timeout_seconds=7200,
            network=True, secrets=("OPENAI_API_KEY",), compute=Compute(gpu=True, gpu_memory_gb=16)))

    def test_defaults_are_cpu_only_offline_and_secretless(self):
        requirements = load("""
            [tool.real2sim]
            pipeline = "pkg:Pipeline"
            base = "cpu-python3.12"
            timeout_seconds = 600
            """)
        self.assertEqual((requirements.network, requirements.secrets, requirements.compute),
                         (False, (), Compute()))

    def test_rejected_declarations(self):
        valid = {"pipeline": '"pkg:Pipeline"', "base": '"cpu-python3.12"', "timeout_seconds": "600"}
        cases = {
            "missing table": None,
            "missing base": {**valid, "base": None},
            "unknown base": {**valid, "base": '"python3.12"'},
            "image instead of base": {**valid, "base": None, "image": '"ghcr.io/me/pipeline:latest"'},
            "no class in import path": {**valid, "pipeline": '"pkg.pipeline"'},
            "zero timeout": {**valid, "timeout_seconds": "0"},
            "float timeout": {**valid, "timeout_seconds": "60.5"},
            "secret value instead of name": {**valid, "secrets": '["sk-123"]'},
            "repeated secret": {**valid, "secrets": '["A", "A"]'},
            "string network": {**valid, "network": '"yes"'},
            "unknown key": {**valid, "setup": '"pip install x"'},
        }
        for name, fields in cases.items():
            with self.subTest(name):
                body = "" if fields is None else "[tool.real2sim]\n" + "".join(
                    f"{key} = {value}\n" for key, value in fields.items() if value is not None)
                with self.assertRaises(ValueError):
                    load(body)

    def test_rejected_compute(self):
        for compute in ("gpu_memory_gb = 16", "gpu = true\ngpu_memory_gb = 0",
                        "gpu = true\ncores = 8", 'gpu = "yes"', "graphics = true",
                        'gpu = true\ngraphics = "yes"'):
            with self.subTest(compute):
                with self.assertRaises(ValueError):
                    load('[tool.real2sim]\npipeline = "pkg:P"\nbase = "cuda12-python3.12"\n'
                         f"timeout_seconds = 60\n[tool.real2sim.compute]\n{compute}\n")

    def test_graphics_with_a_gpu(self):
        requirements = load('[tool.real2sim]\npipeline = "pkg:P"\nbase = "cuda12-python3.12"\n'
                            "timeout_seconds = 60\n[tool.real2sim.compute]\ngpu = true\ngraphics = true\n")
        self.assertEqual(requirements.compute, Compute(gpu=True, graphics=True))
        self.assertFalse(Compute(gpu=True).graphics)

    def test_the_robosimstudio_base_needs_a_gpu(self):
        head = '[tool.real2sim]\npipeline = "pkg:P"\nbase = "robosimstudio-python3.12"\ntimeout_seconds = 60\n'
        with self.assertRaises(ValueError):
            load(head)
        requirements = load(head + "[tool.real2sim.compute]\ngpu = true\ngraphics = true\n")
        self.assertEqual(requirements.base, Base.ROBOSIMSTUDIO)

    def test_gpu_needs_the_cuda_base(self):
        with self.assertRaises(ValueError):
            load('[tool.real2sim]\npipeline = "pkg:P"\nbase = "cpu-python3.12"\n'
                 "timeout_seconds = 60\n[tool.real2sim.compute]\ngpu = true\n")


if __name__ == "__main__":
    unittest.main()
