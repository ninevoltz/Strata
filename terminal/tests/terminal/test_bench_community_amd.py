"""`bench.sh` (tools/strata_bench.py) has its own GPU probe, so the ROCm 7+ fix in strata_cli/bench_facts.py did not
reach it: with no `rocm-smi` on the box it wrote the server's vendor stub as the card ("AMD Radeon",
`...-community-unknown-...`) and `GPU driver: not read`. The strings below are the real answers of `amd-smi static
--asic --json`, `static --driver --json` and `list --json` on one AI PRO R9700 (gfx1201) plus a Ryzen iGPU, with ROCm
10.1, trimmed to the fields the probe reads."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import strata_bench as sb

ASIC = {"gpu_data": [{"gpu": 0, "asic": {"market_name": "AMD Radeon AI PRO R9700", "target_graphics_version": "gfx1201"}},
                     {"gpu": 1, "asic": {"market_name": "AMD Radeon Graphics", "target_graphics_version": "gfx1036"}}]}
DRIVER = {"gpu_data": [{"gpu": 0, "driver": {"name": "amdgpu", "version": "N/A",
                                             "os_kernel_version": "7.3.0-rc6-2-cachyos-rc"}},
                       {"gpu": 1, "driver": {"name": "amdgpu", "version": "6.16.4"}}]}
LIST = [{"gpu": 0, "bdf": "0000:03:00.0", "node_id": 1}, {"gpu": 1, "bdf": "0000:7c:00.0", "node_id": 2}]
BDF_TO_TOTAL = {"0000:03:00.0": "34208743424", "0000:7c:00.0": "805306368"}


def run_cmd(cmd: list[str], timeout: float = 15) -> str:
    """ROCm 10.1 answers, with `rocm-smi` missing entirely."""
    if cmd[:1] == ["rocm-smi"] or cmd[:1] == ["nvidia-smi"]:
        return ""
    if cmd[:3] == ["amd-smi", "list", "--json"]:
        return json.dumps(LIST)
    if cmd[:2] == ["amd-smi", "static"]:
        return json.dumps(DRIVER if "--driver" in cmd else ASIC)
    return ""


@unittest.skipIf(os.name == "nt", "the probe is the non-Windows branch")
class AmdSmiProbe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # /sys/class/drm/cardN/device is a symlink whose target ends in the PCI address; the fake tree repeats the
        # shape, and the probe matches that address against `amd-smi list`
        root = Path(self.tmp.name)
        drm = root / "drm"
        for card, bdf in (("card1", "0000:03:00.0"), ("card2", "0000:7c:00.0")):
            real = root / "devices" / bdf
            real.mkdir(parents=True)
            (real / "mem_info_vram_total").write_text(BDF_TO_TOTAL[bdf], encoding="utf-8")
            drm.mkdir(parents=True, exist_ok=True)
            (drm / card).mkdir(exist_ok=True)
            os.symlink(real, drm / card / "device")
        self.drm = str(drm)
        real_path = Path

        class DrmPath(real_path):
            def __new__(cls, *a, **kw):
                return real_path(self.drm) if a == ("/sys/class/drm",) else real_path(*a, **kw)

        self.drm_patch = mock.patch.object(sb, "Path", DrmPath)
        self.drm_patch.start()
        self.addCleanup(self.drm_patch.stop)
        self.cmd_patch = mock.patch.object(sb, "run_cmd", run_cmd)
        self.cmd_patch.start()
        self.addCleanup(self.cmd_patch.stop)

    def test_the_probe_names_both_cards(self):
        info = sb.gpu_info_local()
        self.assertEqual([g["name"] for g in info["gpus"]], ["AMD Radeon AI PRO R9700", "AMD Radeon Graphics"])
        self.assertEqual([g["vram_mib"] for g in info["gpus"]], [34208743424 >> 20, 805306368 >> 20])
        self.assertEqual([g["driver"] for g in info["gpus"]], [None, "6.16.4"])
        self.assertEqual(info.get("rocm_driver"), "6.16.4")

    def test_the_folder_names_the_card_it_used(self):
        # the suite reports the card the engine runs on: the words gpu_slug drops are the vendor ones only
        self.assertEqual(sb.gpu_slug({"gpu": ["AMD Radeon AI PRO R9700"]}), "ai-pro-r9700")

    def test_the_vendor_stub_does_not_replace_the_card(self):
        metrics = {"hardware_static": {"gpu_name": "AMD Radeon", "cpu_name": "AMD Ryzen 9 9950X3D",
                                       "cores": 16, "threads": 32}, "engine": {}}
        with mock.patch.object(sb, "try_json", lambda base, path, key="", timeout=20: metrics if path == "/metrics" else {}):
            m = sb.collect_machine("http://127.0.0.1:1", "", None)
        self.assertEqual(m["gpu"], ["AMD Radeon AI PRO R9700"])
        self.assertEqual(m["gpu_vram_mib"], 34208743424 >> 20)
        self.assertEqual(m["gpu_driver"], None)


RTX3060 = "NVIDIA GeForce RTX 3060, 12288, 595.112.07, 170.00, 25.16, 2, 4, P5, 50"
MI100_BDF = ["0000:07:00.0", "0000:0c:00.0", "0000:12:00.0", "0000:15:00.0"]
MI100_BYTES = 34342961152                                   # `rocm-smi --showmeminfo vram`: 32752 MiB
MI100_DRIVER = "6.19.14.31400000"


def mi100_asic():
    return {"gpu_data": [{"gpu": i, "asic": {"market_name": "AMD Instinct MI100",
                                             "target_graphics_version": "gfx908"}} for i in range(4)]}


def mi100_driver():
    return {"gpu_data": [{"gpu": i, "driver": {"name": "amdgpu", "version": MI100_DRIVER}} for i in range(4)]}


@unittest.skipIf(os.name == "nt", "the probe is the non-Windows branch")
class MixedVendorHost(unittest.TestCase):
    """A GeForce beside four Instinct cards: `nvidia-smi` answers for one card and `amd-smi` for the other four, and
    the model runs on the AMD ones (backend `hip`, `gpu: [3,2,1,0]`).  The probe stopped at the first tool that
    answered, so the report named the RTX 3060 - its 12 GiB, its CUDA driver, its power detail - for a run that never
    opened that card, and the card numbers indexed the wrong list.  The answers below are this host's real ones."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        drm = root / "drm"
        for i, bdf in enumerate(MI100_BDF):
            real = root / "devices" / bdf
            real.mkdir(parents=True)
            (real / "mem_info_vram_total").write_text(str(MI100_BYTES), encoding="utf-8")
            (drm / f"card{i + 1}").mkdir(parents=True, exist_ok=True)
            os.symlink(real, drm / f"card{i + 1}" / "device")
        self.drm = str(drm)
        real_path = Path

        class DrmPath(real_path):
            def __new__(cls, *a, **kw):
                return real_path(cls.drm) if a == ("/sys/class/drm",) else real_path(*a, **kw)

        DrmPath.drm = self.drm
        for p in (mock.patch.object(sb, "Path", DrmPath),
                  mock.patch.object(sb, "rocm_version", return_value="7.14.1"),
                  mock.patch.object(sb, "run_cmd", side_effect=self.answer)):
            p.start()
            self.addCleanup(p.stop)

    @staticmethod
    def answer(cmd):
        tool = cmd[:1]
        if tool == ["nvidia-smi"]:
            return RTX3060 if any(str(c).startswith("--query-gpu") for c in cmd) else "\nCUDA UMD Version: 13.2\n"
        if tool == ["rocm-smi"]:
            return ""                                        # ROCm 7 ships `amd-smi`; `rocm-smi` is gone
        if cmd[:3] == ["amd-smi", "list", "--json"]:
            return json.dumps([{"gpu": i, "bdf": b} for i, b in enumerate(MI100_BDF)])
        if cmd[:2] == ["amd-smi", "static"]:
            return json.dumps(mi100_driver() if "--driver" in cmd else mi100_asic())
        return ""

    def metrics(self, gpu_name):
        return {"hardware_static": {"gpu_name": gpu_name, "gpu_vram_total_mib": None, "gpu_count": 4,
                                    "cpu_name": "AMD Ryzen 9 9950X3D 16-Core Processor", "cores": 16, "threads": 32},
                "engine": {"version": "0.1.75.2", "max_context": 262144}}

    def read(self, cfg, gpu_name="AMD Radeon + AMD Radeon + AMD Radeon + AMD Radeon"):
        """collect_machine against a server that only knows the amdgpu driver's vendor stub for these cards."""
        metrics = self.metrics(gpu_name)
        with mock.patch.object(sb, "try_json", lambda base, path, key="", timeout=20: metrics if path == "/metrics" else {}):
            return sb.collect_machine("http://127.0.0.1:1", "", cfg)

    def test_both_vendors_cards_are_read(self):
        info = sb.gpu_info_local()
        self.assertEqual([g["name"] for g in info["gpus"]],
                         ["NVIDIA GeForce RTX 3060"] + ["AMD Instinct MI100"] * 4)
        self.assertEqual([g["vendor"] for g in info["gpus"]], ["nvidia"] + ["amd"] * 4)
        self.assertEqual([g["vram_mib"] for g in info["gpus"]][1:], [MI100_BYTES >> 20] * 4)
        self.assertEqual([g["driver"] for g in info["gpus"]][1:], [MI100_DRIVER] * 4)
        self.assertEqual(info["rocm_driver"], MI100_DRIVER)

    def test_the_hip_run_names_the_amd_cards_and_their_vram(self):
        cfg = {"backend": "hip", "gpu": [3, 2, 1, 0], "args": ["--pack", "unsloth-q8_0"]}
        m = self.read(cfg)
        self.assertEqual(m["gpu"], ["AMD Instinct MI100"] * 4)
        self.assertEqual(m["gpu_vram_mib"], (MI100_BYTES >> 20) * 4)
        self.assertEqual(m["gpu_driver"], MI100_DRIVER)
        self.assertEqual((m["gpu_vendor"], m["cuda"], m["rocm"]), ("amd", None, "7.14.1"))
        self.assertEqual(sb.gpu_slug(m), "4x-instinct-mi100")

    def test_the_cuda_run_still_names_the_geforce(self):
        m = self.read({"backend": "cuda", "gpu": 0}, gpu_name="NVIDIA GeForce RTX 3060")
        self.assertEqual(m["gpu"], ["NVIDIA GeForce RTX 3060"])
        self.assertEqual(m["gpu_vram_mib"], 12288)
        self.assertEqual((m["gpu_vendor"], m["cuda"]), ("nvidia", "13.2"))

    def test_the_engine_s_build_names_the_vendor_when_the_config_does_not(self):
        # an older config with no `backend` key: BUILD.json beside the engine says what it was compiled for
        self.assertEqual(sb.run_vendor({}, {"source": "local-hip", "archs": ["gfx908"]}), "amd")
        self.assertEqual(sb.run_vendor({"backend": "hip"}, {"cuda": "13.0"}), "amd")     # the config wins
        self.assertEqual(sb.run_vendor({}, {"cuda": "12.6", "archs": ["sm_86", "compute_86"]}), "nvidia")
        self.assertEqual(sb.run_vendor({"backend": "sycl"}, None), None)

    def test_the_report_line_says_rocm_and_not_cuda(self):
        m = self.read({"backend": "hip", "gpu": [3, 2, 1, 0]})
        m["engine_build"] = {"version": "0.1.75.2", "source": "local-hip", "archs": ["gfx908"]}
        res = {"machine": m, "date": "2026-12-07", "elapsed_s": 1.0,
               "params": {"runs": 3, "think": False, "clients": 0, "long": False, "started_server": False,
                          "command": "python tools/strata_bench.py"},
               "results": {"chat": None, "prompts": {}, "agent": None, "clients": None, "skipped": {}, "failures": []}}
        readme = sb.render_readme(res)
        self.assertIn("# Community benchmark on AMD Instinct MI100 + AMD Instinct MI100 + "
                      "AMD Instinct MI100 + AMD Instinct MI100", readme)
        self.assertIn(f"GPU driver: {MI100_DRIVER}; ROCm: 7.14.1; engine built for gfx908", readme)
        self.assertNotIn("CUDA", readme)


@unittest.skipIf(os.name == "nt", "the probe is the non-Windows branch")
class OlderRocmWithoutAmdSmi(unittest.TestCase):
    """ROCm 6 hosts answer with `rocm-smi` only: the card's VRAM and the driver version used to be dropped (the report
    said `VRAM not read` and took the driver from the fallback alone)."""

    PRODUCT = "\n".join(f"GPU[{i}]\t\t: Card Series: \t\tAMD Instinct MI100" for i in range(2))
    MEMINFO = "\n".join(f"GPU[{i}]\t\t: VRAM Total Memory (B): {MI100_BYTES}" for i in range(2))
    DRIVER = "Driver version: %s" % MI100_DRIVER

    def answer(self, cmd):
        if cmd[:1] == ["nvidia-smi"] or cmd[:2] == ["amd-smi", "static"]:
            return ""
        if cmd[:3] == ["amd-smi", "list", "--json"]:
            return "[]"
        if cmd[:2] == ["rocm-smi", "--showproductname"]:
            return self.PRODUCT
        if cmd[:2] == ["rocm-smi", "--showmeminfo"]:
            return self.MEMINFO
        if cmd[:2] == ["rocm-smi", "--showdriverversion"]:
            return self.DRIVER
        return ""

    def test_names_vram_and_driver(self):
        with mock.patch.object(sb, "run_cmd", side_effect=self.answer):
            info = sb.gpu_info_local()
        self.assertEqual([g["name"] for g in info["gpus"]], ["AMD Instinct MI100"] * 2)
        self.assertEqual([g["vram_mib"] for g in info["gpus"]], [MI100_BYTES >> 20] * 2)
        self.assertEqual([g["driver"] for g in info["gpus"]], [MI100_DRIVER] * 2)


if __name__ == "__main__":
    unittest.main()
