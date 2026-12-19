"""Tests for StudioLight v0.2 Krea 2 adaptation on feat/krea2-v0.2."""
import json
import unittest
from collections import defaultdict, deque
from pathlib import Path
import torch

from nodes.studio_light import StudioLightRig
from nodes.source_select import StudioLightModeSwitch, StudioLightSourceSelect
from nodes.prompt_synthesizer import synthesize_high_signal_prompt
from nodes.consistent_relighting import (
    StudioLightSceneContract,
    StudioLightPass2Prompt,
    render_consistent,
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

        # Portrait (Natural Skin & Film) adds natural skin texture & subtle film grain, never forced freckles
        port_contract, _pp1, pp2_scene, _ = sc.build(
            master_prompt="Editorial portrait of a woman",
            environment="Auto",
            ambient_intent="Auto",
            refinement_mode="Auto",
            target_engine="Krea 2",
        )
        port_out, _ = assembler.assemble(
            port_contract,
            pp2_scene,
            detail_style="Portrait (Natural Skin & Film)",
            lighting_prompt="5600K key light from the right",
            telemetry={"target_engine": "Krea 2"},
        )
        self.assertIn("natural skin texture", port_out.lower())
        self.assertNotIn("freckle", port_out.lower())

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

    def test_source_select_lazy_contract(self):
        import nodes as pkg_nodes

        self.assertIn("StudioLightModeSwitch", pkg_nodes.NODE_CLASS_MAPPINGS)
        self.assertIn("StudioLightSourceSelect", pkg_nodes.NODE_CLASS_MAPPINGS)
        schema = StudioLightSourceSelect.INPUT_TYPES()
        self.assertEqual(schema["optional"]["created_plate"][1], {"lazy": True})
        self.assertEqual(schema["optional"]["loaded_image"][1], {"lazy": True})

        sw = StudioLightModeSwitch()
        self.assertEqual(sw.get_mode("💡 RELIGHT IMAGE"), ("💡 RELIGHT IMAGE",))
        self.assertEqual(sw.get_mode("✨ CREATE FROM PROMPT"), ("✨ CREATE FROM PROMPT",))

        sel = StudioLightSourceSelect()
        img_create = torch.ones((1, 8, 8, 3))
        img_load = torch.zeros((1, 8, 8, 3))

        # Lazy status requests only the active branch
        self.assertEqual(sel.check_lazy_status("💡 RELIGHT IMAGE"), ["loaded_image"])
        self.assertEqual(sel.check_lazy_status("💡 RELIGHT IMAGE", loaded_image=img_load), [])
        self.assertEqual(sel.check_lazy_status("✨ CREATE FROM PROMPT"), ["created_plate"])
        self.assertEqual(sel.check_lazy_status("✨ CREATE FROM PROMPT", created_plate=img_create), [])

        out_img, out_mode = sel.select("✨ CREATE FROM PROMPT", created_plate=img_create, loaded_image=None)
        self.assertIs(out_img, img_create)
        self.assertEqual(out_mode, "✨ CREATE FROM PROMPT")

        out_img2, out_mode2 = sel.select("💡 RELIGHT IMAGE", created_plate=None, loaded_image=img_load)
        self.assertIs(out_img2, img_load)
        self.assertEqual(out_mode2, "💡 RELIGHT IMAGE")

        # Legacy aliases remain accepted for backward compatibility
        self.assertEqual(sel.select("RELIGHT PHOTO", loaded_image=img_load)[1], "💡 RELIGHT IMAGE")
        self.assertEqual(sel.select("Relight Loaded Image", loaded_image=img_load)[1], "💡 RELIGHT IMAGE")
        self.assertEqual(sel.select("CREATE FROM PROMPT", created_plate=img_create)[1], "✨ CREATE FROM PROMPT")
        self.assertEqual(sel.select("Create Base Plate", created_plate=img_create)[1], "✨ CREATE FROM PROMPT")

        with self.assertRaises(ValueError):
            sel.select("✨ CREATE FROM PROMPT", created_plate=None, loaded_image=img_load)
        with self.assertRaises(ValueError):
            sel.select("Unknown Mode", created_plate=img_create, loaded_image=img_load)

    def test_krea2_workflows_contract_and_acyclic_dag(self):
        expected = [
            "StudioLight_Krea2_Raw.json",
            "StudioLight_Krea2_Turbo.json",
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

            # Assert zero overlapping node boxes
            nlist = wf["nodes"]
            for i in range(len(nlist)):
                ax1, ay1 = nlist[i]["pos"]
                ax2, ay2 = ax1 + nlist[i]["size"][0], ay1 + nlist[i]["size"][1]
                for j in range(i + 1, len(nlist)):
                    bx1, by1 = nlist[j]["pos"]
                    bx2, by2 = bx1 + nlist[j]["size"][0], by1 + nlist[j]["size"][1]
                    self.assertFalse(
                        ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1,
                        f"Overlap between #{nlist[i]['id']} and #{nlist[j]['id']} in {name}",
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
            self.assertIn(120, nodes)
            self.assertIn(122, nodes)
            self.assertEqual(nodes[122]["type"], "StudioLightModeSwitch")
            self.assertEqual(nodes[120]["type"], "StudioLightSourceSelect")
            # Decode Pass 1 (#12) must feed only #120 so RELIGHT PHOTO skips Pass 1 lazily
            p1_dec_targets = [links_by_id[lid][3] for lid in nodes[12]["outputs"][0]["links"]]
            self.assertEqual(p1_dec_targets, [120])

            self.assertEqual(nodes[110]["type"], "StudioLightPass2Prompt")
            self.assertEqual(nodes[110]["widgets_values_named"]["detail_style"], "None (Neutral / Product)")
            self.assertEqual(nodes[15]["widgets_values"][27], "Krea 2")
            self.assertEqual(nodes[8]["widgets_values"][5], "Krea 2")
            comp = nodes[17]["widgets_values_named"]
            self.assertEqual(comp["operation"], "Add studio light")
            self.assertEqual(comp["studio_strength"], 1.3)
            self.assertEqual(comp["source_preservation"], 1.0)
            self.assertFalse(nodes[15]["widgets_values"][28])
            w, h = nodes[4]["widgets_values"][:2]
            self.assertGreaterEqual(w, 512)
            self.assertGreaterEqual(h, 512)
            self.assertEqual(w % 16, 0)
            self.assertEqual(h % 16, 0)

            p2_neg = nodes[5]["widgets_values"][0].lower()
            self.assertNotIn("blue tint", p2_neg)
            self.assertNotIn("cyan cast", p2_neg)

            # Model loader nodes must embed valid download URLs
            for nid in (1, 2, 3, 113):
                models_meta = nodes[nid].get("properties", {}).get("models", [])
                self.assertTrue(models_meta and models_meta[0].get("url", "").startswith("https://"))

            lora_names = [n["widgets_values"][0] for n in wf["nodes"] if n.get("type") == "LoraLoaderModelOnly"]
            self.assertIn("krea2_identity_edit_v1_2_r128.safetensors", lora_names)
            node_types = {n.get("type") for n in wf["nodes"]}
            self.assertIn("Krea2EditModelPatch", node_types)
            self.assertIn("Krea2EditGroundedEncode", node_types)

            p2 = nodes[25]["widgets_values_named"]
            self.assertEqual(p2["seed"], 42)
            self.assertEqual(p2["cfg"], 1.0)
            self.assertEqual(p2["sampler_name"], "euler")
            self.assertEqual(p2["scheduler"], "simple")
            self.assertEqual(nodes[5]["widgets_values"][0], "")

            p1 = nodes[11]["widgets_values_named"]
            self.assertEqual(p1["noise_seed"], 424242)
            self.assertNotEqual(p2["seed"], p1["noise_seed"])
            self.assertEqual(p1["sampler_name"], "euler")
            self.assertEqual(p1["scheduler"], "simple")
            self.assertGreaterEqual(p1["end_at_step"], 10000)
            self.assertEqual(p1["cfg"], 1.0)
            self.assertEqual(p1["steps"], 14)

            self.assertEqual(p2["steps"], 14)
            self.assertEqual(p2["denoise"], 0.65)
            if name.endswith("_Turbo.json"):
                self.assertEqual(nodes[1]["widgets_values"][0], "krea2_turbo_int8_convrot.safetensors")
                self.assertEqual(lora_names, ["krea2_identity_edit_v1_2_r128.safetensors"])
            else:
                self.assertEqual(nodes[1]["widgets_values"][0], "krea2_raw_int8_convrot.safetensors")
                self.assertIn("krea2_turbo_lora_rank_64_bf16.safetensors", lora_names)

    def test_turbo_and_raw_workflows_share_identical_settings(self):
        turbo = json.loads((REPO_ROOT / "workflows_krea2" / "StudioLight_Krea2_Turbo.json").read_text())
        raw = json.loads((REPO_ROOT / "workflows_krea2" / "StudioLight_Krea2_Raw.json").read_text())
        tn = {n["id"]: n for n in turbo["nodes"]}
        rn = {n["id"]: n for n in raw["nodes"]}
        self.assertEqual(set(tn) - set(rn), set())
        self.assertEqual(set(rn) - set(tn), {112, 118})
        variant_nodes = {1, 27, 34, 38, 41, 117}
        for nid in sorted(set(tn) & set(rn)):
            if nid in variant_nodes:
                continue
            self.assertEqual(
                tn[nid].get("widgets_values"),
                rn[nid].get("widgets_values"),
                f"Node #{nid} ({tn[nid].get('type')}) widgets_values drifted between Turbo and Raw",
            )
            self.assertEqual(
                tn[nid].get("widgets_values_named"),
                rn[nid].get("widgets_values_named"),
                f"Node #{nid} ({tn[nid].get('type')}) widgets_values_named drifted between Turbo and Raw",
            )

    def test_replace_subject_light_matches_bright_or_dark_environment_floor(self):
        H, W = 32, 32
        subj = torch.zeros((1, H, W, 1))
        subj[:, 8:24, 8:24] = 1.0
        zero3 = torch.zeros((1, H, W, 3))
        noir_amb = torch.full((1, H, W, 3), 0.02)
        base_white = torch.full((1, H, W, 3), 0.72)  # sRGB white ceramic albedo (~0.48 linear)
        telemetry = {
            "schema_version": 2,
            "depth_convention": "relative_near_one",
            "surface_direct_diffuse": zero3,
            "surface_direct_specular": zero3,
            "surface_ambient_rgb": noir_amb,
        }
        bright_scene = torch.full((1, H, W, 3), 0.75)  # ~0.52 linear sunny travertine room
        bright_contract, _, _, _ = StudioLightSceneContract().build(
            "Matte off-white ceramic vase in a bright travertine studio",
            environment="Enclosed",
            ambient_intent="Auto",
        )
        bright_proxy, _, _, _, bright_passes, bright_rep = render_consistent(
            source=bright_scene,
            diffuse_base=base_white,
            telemetry=telemetry,
            scene_contract=bright_contract,
            operation="Replace subject light",
            studio_strength=0.85,
            source_preservation=0.05,
            subject_mask=subj,
        )
        subj_mean_lum = float(bright_proxy[:, 10:22, 10:22].mean())
        self.assertGreater(subj_mean_lum, 0.35, f"Bright-room subject collapsed too dark: {subj_mean_lum:.3f}")
        self.assertGreater(json.loads(bright_rep)["env_fill_mean"], 0.01)
        self.assertIn("new_env_fill", bright_passes)

        # Dark studio background or explicit Dark ambient_intent must preserve deep Noir contrast
        dark_scene = torch.full((1, H, W, 3), 0.12)
        dark_contract, _, _, _ = StudioLightSceneContract().build(
            "Portrait in a dark studio",
            environment="Enclosed",
            ambient_intent="Dark",
        )
        dark_proxy, _, _, _, _, dark_rep = render_consistent(
            source=dark_scene,
            diffuse_base=base_white,
            telemetry=telemetry,
            scene_contract=dark_contract,
            operation="Replace subject light",
            studio_strength=1.0,
            source_preservation=0.05,
            subject_mask=subj,
        )
        self.assertLess(float(dark_proxy[:, 10:22, 10:22].mean()), 0.25)
        self.assertLess(json.loads(dark_rep)["env_fill_mean"], 0.01)

        # Degenerate 1x1 / no-background frame must remain finite with zero env fill
        tiny = torch.full((1, 1, 1, 3), 0.7)
        tiny_tel = {k: (v[:, :1, :1] if isinstance(v, torch.Tensor) else v) for k, v in telemetry.items()}
        tiny_out, _, _, _, _, tiny_rep = render_consistent(
            source=tiny,
            diffuse_base=tiny,
            telemetry=tiny_tel,
            scene_contract=bright_contract,
            operation="Replace subject light",
            source_preservation=0.05,
        )
        self.assertTrue(torch.isfinite(tiny_out).all())
        self.assertEqual(json.loads(tiny_rep)["env_fill_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
