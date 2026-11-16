"""Tests for StudioLight v0.2 Krea 2 adaptation on feat/krea2-v0.2."""
import json
import unittest
from collections import defaultdict, deque
from pathlib import Path

from nodes.studio_light import StudioLightRig
from nodes.prompt_synthesizer import synthesize_high_signal_prompt
from nodes.consistent_relighting import (
    StudioLightSceneContract,
    StudioLightPass2Prompt,
    scene_profile,
)
from nodes.semantic_parser import PASS1_KREA2_DARK_PRESERVE_CAPTURE, PASS1_KREA2_OPEN_SHADE_CAPTURE

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS_KREA2 = REPO_ROOT / "workflows_krea2"


class TestKrea2V02(unittest.TestCase):
    def test_v1_flux_parity_preserved(self):
        c_default, p1_default, p2_default = scene_profile("Editorial portrait in a sunlit loft")
        c_explicit, p1_explicit, p2_explicit = scene_profile(
            "Editorial portrait in a sunlit loft", target_engine="Flux.1"
        )
        self.assertEqual(c_default["target_engine"], "Flux.1")
        self.assertEqual(p1_default, p1_explicit)
        self.assertEqual(p2_default, p2_explicit)

        assembler = StudioLightPass2Prompt()
        out_p2, rep = assembler.assemble(
            c_default,
            p2_default,
            detail_style="Portrait (Natural Skin & Film)",
            lighting_prompt="should be ignored for Flux.1",
            telemetry={"target_engine": "Flux.1"},
        )
        self.assertEqual(out_p2, p2_default)
        self.assertEqual(json.loads(rep)["optical_conditioning"], "passthrough_v1")

        # Exact main@v1.0 regex parity on shared FLUX/SDXL prompts (bundled portrait clause must remain verbatim for FLUX)
        legacy_prompt = "Portrait. Soft directional studio lighting casting gentle shadows."
        _c_fx, _p1_fx, p2_fx = scene_profile(legacy_prompt, target_engine="Flux.1")
        _c_sd, _p1_sd, p2_sd = scene_profile(legacy_prompt, target_engine="SDXL")
        _c_kr, _p1_kr, p2_kr = scene_profile(legacy_prompt, target_engine="Krea 2")
        self.assertEqual(p2_fx, "Portrait. Soft directional studio lighting casting gentle shadows")
        self.assertEqual(p2_sd, p2_fx)
        self.assertEqual(p2_kr, "Portrait")

    def test_rig_schema_order_and_telemetry_engine(self):
        inputs = StudioLightRig.INPUT_TYPES()
        opts = list(inputs["optional"].keys())
        self.assertEqual(
            opts,
            [
                "normals_optional",
                "depth_optional",
                "invert_normals_x",
                "target_engine",
                "invert_depth",
                "aim_target",
                "depth_relief_scale",
            ],
        )
        self.assertEqual(inputs["optional"]["target_engine"][0], ["Flux.1", "SDXL", "Krea 2"])

        rig = StudioLightRig()
        _rel, _probe, prompt, _spec, telemetry = rig.execute_rig_with_telemetry(
            preset="Cinematic Film Noir", target_engine="Krea 2"
        )
        self.assertEqual(telemetry.get("target_engine"), "Krea 2")
        self.assertIsInstance(prompt, str)
        self.assertTrue(len(prompt) > 10)

    def test_krea2_optical_prompt_pure_and_non_portrait(self):
        key = {"enabled": True, "azimuth": 75.0, "elevation": 20.0, "intensity": 1.5, "kelvin": 3200, "modifier": "Hard Snoot"}
        fill = {"enabled": False, "azimuth": -45.0, "elevation": 0.0, "intensity": 0.0, "kelvin": 3200, "modifier": "Octabox (Soft)"}
        rim = {"enabled": True, "azimuth": -150.0, "elevation": 35.0, "intensity": 1.4, "kelvin": 6500, "modifier": "Stripbox"}

        out = synthesize_high_signal_prompt(key, fill, rim, target_engine="Krea 2")
        lower = out.lower()
        self.assertIn("3200k", lower)
        self.assertIn("6500k", lower)
        self.assertIn("narrow-beam optical spotlight", lower)
        self.assertNotIn("smooth continuous tonal gradations", lower)
        self.assertNotIn("fill illumination", lower)
        self.assertIn("deep unlit shadow side", lower)
        for forbidden in ("softbox", "c-stand", "umbrella", "skin pores", "35mm", "grain", "freckles"):
            self.assertNotIn(forbidden, lower)

    def test_krea2_zero_lights_preserve_bright_and_practical_scenes(self):
        off_key = {"enabled": False, "azimuth": 45.0, "elevation": 35.0, "intensity": 1.0, "kelvin": 5500, "modifier": "Octabox (Soft)"}
        zero_fill = {"enabled": True, "azimuth": -30.0, "elevation": 10.0, "intensity": 0.0, "kelvin": 5500, "modifier": "Octabox (Soft)"}
        near_zero_rim = {"enabled": True, "azimuth": 150.0, "elevation": 35.0, "intensity": 0.05, "kelvin": 6500, "modifier": "Stripbox"}

        cue = synthesize_high_signal_prompt(off_key, zero_fill, near_zero_rim, target_engine="Krea 2")
        self.assertEqual(cue, "")

        sc = StudioLightSceneContract()
        assembler = StudioLightPass2Prompt()
        for prompt in (
            "Daylight chrome watch in a bright room",
            "Dark alleyway lit by a glowing neon sign at midnight",
        ):
            contract, _p1, p2_scene, _ = sc.build(
                master_prompt=prompt,
                environment="Auto",
                ambient_intent="Auto",
                refinement_mode="Auto",
                target_engine="Krea 2",
            )
            assembled, rep = assembler.assemble(
                contract,
                p2_scene,
                detail_style="None (Neutral / Product)",
                lighting_prompt=cue,
                telemetry={"target_engine": "Krea 2"},
            )
            self.assertNotIn("unlit dark ambient exposure", assembled.lower())
            self.assertEqual(assembled, p2_scene)
            self.assertEqual(json.loads(rep)["optical_conditioning"], "absent")

    def test_krea2_pass1_respects_dark_ambient_intent(self):
        _c_bright, p1_bright, _ = scene_profile(
            "Polished liquid chrome sculpture on marble pedestal", target_engine="Krea 2"
        )
        self.assertIn(PASS1_KREA2_OPEN_SHADE_CAPTURE, p1_bright)

        _c_dark, p1_dark, _ = scene_profile(
            "Underground dark club dancer lit by neon sign at midnight",
            ambient_intent="Dark",
            target_engine="Krea 2",
        )
        self.assertIn(PASS1_KREA2_DARK_PRESERVE_CAPTURE, p1_dark)

    def test_pass2_assembler_guards_style_override_and_mismatch(self):
        sc = StudioLightSceneContract()
        sc_inputs = sc.INPUT_TYPES()["optional"]
        self.assertEqual(list(sc_inputs.keys()), ["refinement_mode", "custom_pass2_prompt", "target_engine"])

        contract, _p1, p2_scene, _ = sc.build(
            master_prompt="Polished chrome watch on black slate",
            environment="Auto",
            ambient_intent="Auto",
            refinement_mode="Auto",
            target_engine="Krea 2",
        )
        assembler = StudioLightPass2Prompt()

        # Non-portrait neutral keeps product completely free of skin/film tokens
        prod_out, prod_rep = assembler.assemble(
            contract,
            p2_scene,
            detail_style="None (Neutral / Product)",
            lighting_prompt="strong 3200K warm tungsten key light from the right side",
            telemetry={"target_engine": "Krea 2"},
        )
        self.assertIn("chrome watch", prod_out.lower())
        self.assertIn("3200k", prod_out.lower())
        self.assertNotIn("skin pores", prod_out.lower())
        self.assertNotIn("35mm", prod_out.lower())
        self.assertEqual(json.loads(prod_rep)["provenance"], "verified")

        # Absent lighting + absent telemetry succeeds honestly as unverified/absent
        absent_out, absent_rep = assembler.assemble(
            contract, p2_scene, detail_style="None (Neutral / Product)"
        )
        self.assertEqual(absent_out, p2_scene)
        rep_json = json.loads(absent_rep)
        self.assertEqual(rep_json["provenance"], "unverified")
        self.assertEqual(rep_json["optical_conditioning"], "absent")

        # Explicit telemetry mismatch must raise ValueError
        with self.assertRaises(ValueError):
            assembler.assemble(
                contract,
                p2_scene,
                detail_style="None (Neutral / Product)",
                lighting_prompt="some cue",
                telemetry={"target_engine": "Flux.1"},
            )

        # Custom Override must remain strictly isolated without additions
        ov_contract, _ov_p1, ov_p2, _ = sc.build(
            master_prompt="Editorial portrait",
            environment="Auto",
            ambient_intent="Auto",
            refinement_mode="Custom Override",
            custom_pass2_prompt="  Custom raw Krea2 prompt only  ",
            target_engine="Krea 2",
        )
        ov_out, _ = assembler.assemble(
            ov_contract,
            ov_p2,
            detail_style="Portrait (Natural Skin & Film)",
            lighting_prompt="extra lighting that must not be appended",
            telemetry={"target_engine": "Krea 2"},
        )
        self.assertEqual(ov_out, "Custom raw Krea2 prompt only")

    def test_krea2_workflows_contract_and_acyclic_dag(self):
        expected = [
            "StudioLight_Create_Krea2.json",
            "StudioLight_Create_Krea2_Turbo.json",
            "StudioLight_Relight_Krea2.json",
            "StudioLight_Relight_Krea2_Turbo.json",
        ]
        actual = sorted(p.name for p in WORKFLOWS_KREA2.glob("*.json"))
        self.assertEqual(actual, expected)

        for name in expected:
            wf = json.loads((WORKFLOWS_KREA2 / name).read_text(encoding="utf-8"))
            self.assertIn("StudioLight v1.5", wf.get("extra", {}).get("workflow_name", ""))
            nodes = {n["id"]: n for n in wf["nodes"]}
            links_by_id = {l[0]: l for l in wf["links"]}
            adj = defaultdict(list)
            indeg = {nid: 0 for nid in nodes}
            for lid, s_n, s_s, d_n, d_s, _t in wf["links"]:
                self.assertIn(s_n, nodes)
                self.assertIn(d_n, nodes)
                self.assertLess(s_s, len(nodes[s_n].get("outputs", [])))
                self.assertLess(d_s, len(nodes[d_n].get("inputs", [])))
                self.assertIn(lid, nodes[s_n]["outputs"][s_s].get("links", []) or [])
                self.assertEqual(nodes[d_n]["inputs"][d_s].get("link"), lid)
                adj[s_n].append(d_n)
                indeg[d_n] += 1
            for n in wf["nodes"]:
                for inp in n.get("inputs", []):
                    lid = inp.get("link")
                    if lid is not None:
                        self.assertIn(lid, links_by_id)
                for out in n.get("outputs", []):
                    for lid in out.get("links", []) or []:
                        self.assertIn(lid, links_by_id)
                if "widgets_values_named" in n and isinstance(n.get("widgets_values"), list):
                    self.assertEqual(
                        list(n["widgets_values"]),
                        list(n["widgets_values_named"].values()),
                        f"{name} node #{n['id']} ({n.get('type')}) widgets_values mismatch",
                    )

            q = deque([nid for nid, deg in indeg.items() if deg == 0])
            seen = 0
            while q:
                u = q.popleft()
                seen += 1
                for v in adj[u]:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        q.append(v)
            self.assertEqual(seen, len(nodes), f"Cycle detected in {name}")

            self.assertIn(110, nodes)
            self.assertEqual(nodes[110]["type"], "StudioLightPass2Prompt")
            self.assertEqual(nodes[15]["widgets_values"][27], "Krea 2")
            self.assertEqual(nodes[8]["widgets_values"][5], "Krea 2")
            p2_neg = nodes[5]["widgets_values"][0].lower()
            self.assertNotIn("blue tint", p2_neg)
            self.assertNotIn("cyan cast", p2_neg)

            lora_nodes = [n for n in wf["nodes"] if n.get("type") == "LoraLoaderModelOnly"]
            p2 = nodes[25]["widgets_values_named"]
            self.assertEqual(p2["sampler_name"], "euler")
            self.assertEqual(p2["scheduler"], "beta")
            self.assertEqual(p2["denoise"], 0.5)
            self.assertEqual(p2["cfg"], 1.0)
            if name.endswith("_Turbo.json"):
                self.assertEqual(nodes[1]["widgets_values"][0], "krea2_turbo_int8_convrot.safetensors")
                self.assertEqual(lora_nodes, [], f"{name} must not stack Turbo LoRA on standalone Turbo checkpoint")
                self.assertEqual(p2["steps"], 10)
            else:
                self.assertEqual(nodes[1]["widgets_values"][0], "krea2_raw_int8_convrot.safetensors")
                expected_loras = 2 if "Create" in name else 1
                self.assertEqual(len(lora_nodes), expected_loras)
                self.assertEqual(p2["steps"], 16 if "Create" in name else 14)
                for ln in lora_nodes:
                    self.assertEqual(ln["widgets_values_named"]["lora_name"], "krea2_turbo_lora_rank_64_bf16.safetensors")

            if "Create" in name:
                self.assertIn(111, nodes)
                self.assertIn("harsh directional shadows", nodes[111]["widgets_values"][0].lower())
                p1 = nodes[11]["widgets_values_named"]
                self.assertEqual(p1["sampler_name"], "euler")
                self.assertEqual(p1["scheduler"], "simple")
                self.assertEqual(p1["cfg"], 1.0)
                self.assertEqual(p1["end_at_step"], 10000)
                self.assertEqual(p1["steps"], 10 if name.endswith("_Turbo.json") else 12)


if __name__ == "__main__":
    unittest.main()
