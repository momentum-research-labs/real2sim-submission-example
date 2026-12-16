"""Reading an episode directory: its manifest, cameras, telemetry and each joint's positions."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from episodes import write_episode
from submissions.episode import EpisodeError, joint_positions, read_episode

ARM = [{"limb": "arm", "id": "shoulder", "unit": "rad"}, {"limb": "arm", "id": "elbow", "unit": "rad"},
       {"limb": "neck", "id": "pan", "unit": "rad"}]
MEASURED = np.array([[0.0, 0.1], [0.2, 0.3], [0.4, 0.5]])


def channels(commanded: str | None = None) -> list[dict]:
    found = [{"role": "measured", "limb": "arm", "keys": ["shoulder", "elbow"], "values": MEASURED},
             {"role": "measured", "limb": "neck", "keys": ["pan"], "values": [[1.0], [1.1], [1.2]]},
             {"role": "measured", "quantity": "velocity", "limb": "arm", "keys": ["shoulder", "elbow"],
              "values": np.ones((3, 2))}]
    if commanded:
        found += [{"role": "commanded", "limb": "arm", "keys": ["shoulder", "elbow"],
                   "values": MEASURED + 0.01, "convention": commanded},
                  {"role": "commanded", "limb": "neck", "keys": ["pan"],
                   "values": [[1.01], [1.11], [1.21]], "convention": commanded}]
    return found


class ReadEpisodeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_the_manifest_cameras_and_telemetry_are_read(self):
        episode = read_episode(write_episode(self.tmp / "e", joints=ARM, channels=channels(),
                                             cameras={"top": b"a", "wrist": b"b"}))
        self.assertEqual(episode.joint_names, ["shoulder", "elbow", "pan"])
        self.assertEqual(episode.instruction, "wave")
        self.assertEqual(sorted(episode.cameras), ["top", "wrist"])
        self.assertEqual(episode.cameras["top"].read_bytes(), b"a")
        telemetry = episode.telemetry
        self.assertEqual(telemetry.sample_count, 3)
        self.assertEqual(telemetry.sample_rate_hz, 10.0)
        self.assertIsNone(telemetry.times_s)
        self.assertEqual([c.quantity for c in telemetry.channels], ["position", "position", "velocity"])
        np.testing.assert_array_equal(telemetry.channels[0].values, MEASURED)

    def test_joint_positions_are_in_episode_order_across_limbs(self):
        positions = joint_positions(read_episode(write_episode(self.tmp / "e", joints=ARM, channels=channels())))
        self.assertFalse(positions.commanded)
        np.testing.assert_array_equal(positions.targets, [[0.0, 0.1, 1.0], [0.2, 0.3, 1.1], [0.4, 0.5, 1.2]])
        np.testing.assert_allclose(positions.times, [0.0, 0.1, 0.2])
        self.assertEqual(positions.units, ["rad", "rad", "rad"])

    def test_absolute_commands_are_the_targets_and_delta_commands_are_not(self):
        absolute = joint_positions(read_episode(write_episode(self.tmp / "a", joints=ARM, channels=channels("absolute"))))
        self.assertTrue(absolute.commanded)
        np.testing.assert_allclose(absolute.targets - absolute.measured, 0.01)
        delta = joint_positions(read_episode(write_episode(self.tmp / "d", joints=ARM, channels=channels("delta"))))
        self.assertFalse(delta.commanded)
        np.testing.assert_array_equal(delta.targets, delta.measured)

    def test_a_measured_clock_gives_its_times_and_no_clock_gives_no_positions(self):
        measured = read_episode(write_episode(self.tmp / "m", joints=ARM, channels=channels(), clock="measured"))
        np.testing.assert_allclose(measured.telemetry.times_s, [0.0, 0.101, 0.202])
        self.assertIsNone(measured.telemetry.sample_rate_hz)
        none = read_episode(write_episode(self.tmp / "n", joints=ARM, channels=channels(), clock="none"))
        self.assertIsNone(joint_positions(none))

    def test_a_joint_without_a_position_channel_gives_no_positions(self):
        joints = [*ARM, {"limb": "torso", "id": "lift"}]
        self.assertIsNone(joint_positions(read_episode(write_episode(self.tmp / "e", joints=joints, channels=channels()))))

    def test_an_episode_without_telemetry_reads(self):
        episode = read_episode(write_episode(self.tmp / "e", joints=ARM, cameras={"top": b"v"}))
        self.assertIsNone(episode.telemetry)
        self.assertIsNone(joint_positions(episode))

    def test_other_formats_and_paths_outside_are_refused(self):
        directory = write_episode(self.tmp / "e", joints=ARM, cameras={"top": b"v"})
        manifest = json.loads((directory / "episode.json").read_text())
        (directory / "episode.json").write_text(json.dumps({**manifest, "cameras": {"top": "../x.mp4"}}))
        with self.assertRaisesRegex(EpisodeError, "not a file inside the episode"):
            read_episode(directory)
        (directory / "episode.json").write_text(json.dumps({**manifest, "format": "v2"}))
        with self.assertRaisesRegex(EpisodeError, "not a momentum-real2sim-episode-v1"):
            read_episode(directory)


if __name__ == "__main__":
    unittest.main()
