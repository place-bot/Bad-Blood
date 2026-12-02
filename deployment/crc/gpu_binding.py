"""Resolve one Grid Engine GPU device to its UUID, including cgroup remapping."""

import os
import re
import subprocess
import xml.etree.ElementTree as ET


def allocated_uuid(allocation, inventory):
    match = re.fullmatch(r"(?:gpu)?([0-9]+)", allocation.strip())
    if not match:
        raise ValueError("Expected exactly one numeric or gpu-prefixed SGE_HGR_gpu_card")
    minor = int(match[1])
    matches = [gpu.findtext("uuid", "").strip()
               for gpu in ET.fromstring(inventory).findall("gpu")
               if gpu.findtext("minor_number", "").strip() == str(minor)]
    if len(matches) != 1 or not re.fullmatch(r"GPU-[0-9a-fA-F-]+", matches[0]):
        raise ValueError("Allocated GPU device does not match exactly one NVIDIA UUID")
    return matches[0]


if __name__ == "__main__":
    inventory = subprocess.check_output(["nvidia-smi", "-q", "-x"], text=True)
    print(allocated_uuid(os.environ.get("SGE_HGR_gpu_card", ""), inventory))
