"""Graphics card roles on the HIP path (choose_amd_roles): the same rule as on NVIDIA - the best card is Main,
the others start as Helper, an APU and a card with 8 GB or less start Off; one question, "Use these roles?";
--gpu / --gpus name the cards and the question is not asked.

    python tools/test_setup_amd_roles.py
"""
from __future__ import annotations

import sys
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
from test_setup_golden import install  # noqa: E402


def amd_card(i, name="AMD Radeon RX 7900 XTX", vram=24.0, arch="gfx1100", **extra):
    return {"index": i, "name": name, "vram_gb": vram, "arch": arch, "driver": "amdgpu", "vendor": "amd", **extra}


def run(amd, answers=None, flags=()):
    """setup.main() with --backend hip on a PC whose AMD cards are `amd` -> (code, text, config, questions).
    answers: None = --yes (a question fails the run), "" = Enter, {words of a question: its answer}."""
    with tempfile.TemporaryDirectory() as tmp:
        eng = Path(tmp) / "engine"
        eng.mkdir()
        (eng / "BUILD.json").write_text(json.dumps({"version": "0.1.75.2", "source": "local"}))
        patches = [mock.patch.object(setup, "WIN", False),
                   mock.patch.object(setup, "amd_gpus", lambda *a, **k: [dict(g) for g in amd]),
                   mock.patch.object(setup, "amd_device_access_problem", lambda: None),
                   mock.patch.object(setup, "get_prebuilt_hip", lambda *a, **k: eng),
                   mock.patch.object(setup, "build_engine_hip", lambda *a, **k: eng)]
        argv = ["--family", "qwen", "--no-start", "--model", "IQ3_XXS", "--context", "32768", "--backend", "hip", *flags]
        return install(63.7, [], argv, answers=answers, extra=patches)


class AmdRoles(unittest.TestCase):
    def test_one_card_has_no_question(self):
        code, out, cfg, asked = run([amd_card(0)])
        self.assertEqual(code, 0, out)
        self.assertFalse(any("Use these roles?" in q for q in asked), asked)
        self.assertNotIn("gpu_roles", cfg)

    def test_two_cards_one_question_the_last_card_is_main(self):
        code, out, cfg, asked = run([amd_card(0), amd_card(1)], answers="")
        self.assertEqual(code, 0, out)
        self.assertTrue(any("Use these roles?" in q and "[y]" in q for q in asked), asked)
        self.assertIn("Strata recommends a role for each graphics card", out)
        self.assertEqual(cfg["gpu"], [0, 1])                              # Main LAST: the engine's stage order
        self.assertEqual(cfg["gpu_order"], "as_given")
        self.assertEqual(cfg["gpu_roles"], {"0": "helper", "1": "main"})  # alike cards: the highest number is Main

    def test_own_roles(self):
        code, out, cfg, asked = run([amd_card(0), amd_card(1)],
                                    answers={"Use these roles?": "n", "Roles, e.g.": "0=main,1=helper"})
        self.assertEqual(code, 0, out)
        self.assertEqual(cfg["gpu"], [1, 0])                              # the card named Main goes last
        self.assertEqual(cfg["gpu_roles"], {"0": "main", "1": "helper"})

    def test_yes_takes_the_recommendation_without_asking(self):
        code, out, cfg, asked = run([amd_card(0), amd_card(1)])          # answers=None -> --yes, a question fails
        self.assertEqual(code, 0, out)
        self.assertEqual(asked, [])
        self.assertEqual(cfg["gpu"], [0, 1])
        self.assertEqual(cfg["gpu_roles"], {"0": "helper", "1": "main"})

    def test_an_apu_beside_the_cards_starts_off(self):
        apu = amd_card(2, "AMD Radeon 8060S", 114.0, "gfx1151", uma=True, dedicated_gb=2.0, shared_gb=112.0)
        code, out, cfg, asked = run([amd_card(0), amd_card(1), apu], answers="")
        self.assertEqual(code, 0, out)
        self.assertTrue(any("Use these roles?" in q for q in asked), asked)
        self.assertEqual(cfg["gpu"], [0, 1])                              # the APU is left out of the split
        self.assertEqual(cfg["gpu_roles"], {"0": "helper", "1": "main", "2": "off"})

    def test_a_card_strata_cannot_run_is_said_and_never_shared(self):
        old = amd_card(1, "AMD Radeon RX Vega 64", 8.0, "gfx906")        # not in AMD_ARCHS
        code, out, cfg, asked = run([amd_card(0), old])
        self.assertEqual(code, 0, out)                                    # one card that can be used: no question
        self.assertFalse(any("Use these roles?" in q for q in asked), asked)
        self.assertEqual(cfg.get("gpu", 0), 0)

    def test_naming_the_cards_still_wins(self):
        for flag, want in ((("--gpus", "0,1"), [0, 1]), (("--gpu", "1"), [1])):
            with self.subTest(flag=flag):
                code, out, cfg, asked = run([amd_card(0), amd_card(1)], flags=flag)   # --yes: a question fails the run
                self.assertEqual(code, 0, out)
                self.assertFalse(any("Use these roles?" in q for q in asked), asked)
                got = cfg["gpu"] if isinstance(cfg["gpu"], list) else [cfg["gpu"]]
                self.assertEqual(sorted(got), want)


if __name__ == "__main__":
    unittest.main()
