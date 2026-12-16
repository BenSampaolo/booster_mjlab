"""Run: python -m unittest discover -s tests -p 'test_goalkeeper.py' -v."""

import importlib.util
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "src/booster_mjlab/tasks/goalkeeper"
spec = importlib.util.spec_from_file_location(
    "goalkeeper_geometry", TASK / "geometry.py"
)
geometry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)
try:
    import torch
except ImportError:
    torch = None


class GeometryTests(unittest.TestCase):
    def test_allowed_area(self):
        self.assertFalse(geometry.outside_area(0.0, 0.5))
        self.assertFalse(geometry.outside_area(geometry.HALF_WIDTH, 1.0))
        self.assertFalse(geometry.outside_area(1.5, 1.5))
        self.assertLess(geometry.HALF_WIDTH, geometry.AREA_HALF_WIDTH)
        for x, y in ((0, -0.001), (0, 1.501), (1.501, 0.5)):
            self.assertTrue(geometry.outside_area(x, y))

    def test_actual_goal_opening(self):
        xml = ET.parse(ROOT / "src/booster_mjlab/environment/goal/xmls/goal.xml")
        geoms = xml.findall(".//body/geom")
        post = geoms[2]
        crossbar = geoms[-1]
        self.assertAlmostEqual(
            geometry.HALF_WIDTH,
            float(post.attrib["pos"].split()[0])
            - float(post.attrib["size"].split()[0]),
        )
        self.assertAlmostEqual(
            geometry.HEIGHT,
            float(crossbar.attrib["pos"].split()[2])
            - float(crossbar.attrib["size"].split()[2]),
        )

    def test_discrete_mean_duration(self):
        for dt in (0.005, 0.02, 0.05):
            self.assertAlmostEqual(
                dt / geometry.termination_probability(dt, 0.25), 0.25
            )


@unittest.skipIf(torch is None, "requires torch from the training environment")
class TensorTests(unittest.TestCase):
    def test_goal_crossing_and_tunneling(self):
        before = torch.tensor([[0.0, 0.1, 0.2]]).repeat(5, 1)
        after = torch.tensor(
            [
                [0.0, -1.0, 0.2],
                [1.5, -0.2, 0.2],
                [0.0, -0.2, 2.0],
                [0.0, 1.0, 0.2],
                [0.0, -0.05, 0.2],
            ]
        )
        self.assertEqual(
            geometry.crossed_goal(before, after, 0.1025).tolist(),
            [True, False, False, False, False],
        )

    def test_clearance_requires_contact_and_is_once_only(self):
        false = torch.tensor([False])
        true = ~false
        incoming, outgoing = torch.tensor([-1.0]), torch.tensor([1.0])
        age = torch.tensor([0.0])
        eligible, reward = geometry.clearance_event(
            false, incoming, outgoing, false, false, age
        )
        self.assertFalse(reward.item())
        eligible, reward = geometry.clearance_event(
            true, incoming, outgoing, eligible, false, age
        )
        self.assertTrue(reward.item())
        _, reward = geometry.clearance_event(
            true, incoming, outgoing, eligible, true, age
        )
        self.assertFalse(reward.item())
        _, reward = geometry.clearance_event(
            true, outgoing, outgoing, false, false, age
        )
        self.assertFalse(reward.item())
        _, reward = geometry.clearance_event(
            false, incoming, outgoing, true, false, torch.tensor([0.31])
        )
        self.assertFalse(reward.item())

    def test_clearance_not_scaled_by_speed(self):
        contact = torch.tensor([True, True])
        _, reward = geometry.clearance_event(
            contact,
            torch.tensor([-1.0, -1.0]),
            torch.tensor([0.02, 7.0]),
            ~contact,
            ~contact,
            torch.zeros(2),
        )
        self.assertEqual(reward.tolist(), [True, True])


if __name__ == "__main__":
    unittest.main()
