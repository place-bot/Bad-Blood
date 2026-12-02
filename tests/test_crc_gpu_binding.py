"""Scheduler device ownership must survive NVIDIA index renumbering."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    "gpu_binding", Path(__file__).resolve().parents[1] / "deployment/crc/gpu_binding.py")
binding = importlib.util.module_from_spec(spec)
spec.loader.exec_module(binding)


class GPUBindingTests(unittest.TestCase):
    inventory = """<nvidia_smi_log><gpu id="0000:01:00.0">
        <minor_number>1</minor_number><uuid>GPU-abcd-1234</uuid>
        </gpu></nvidia_smi_log>"""

    def test_allocated_minor_resolves_even_when_only_one_gpu_is_visible(self):
        for allocation in ("gpu1", "1", " gpu1 "):
            self.assertEqual(binding.allocated_uuid(allocation, self.inventory), "GPU-abcd-1234")

    def test_missing_multiple_or_wrong_device_is_rejected(self):
        for allocation in ("", "gpu0", "0", "gpu1 gpu2", "1,2", "gpu1;", "-1"):
            with self.subTest(allocation=allocation), self.assertRaises(ValueError):
                binding.allocated_uuid(allocation, self.inventory)

    def test_ambiguous_or_missing_uuid_is_rejected(self):
        root = binding.ET.fromstring(self.inventory)
        root.append(binding.ET.fromstring(self.inventory).find("gpu"))
        for inventory in (binding.ET.tostring(root), self.inventory.replace("GPU-abcd-1234", "")):
            with self.assertRaises(ValueError):
                binding.allocated_uuid("gpu1", inventory)
