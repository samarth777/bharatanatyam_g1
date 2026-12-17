#!/usr/bin/env python3
"""Build 73-DoF Unitree G1 + Dual 5-Finger Sharpa Wave MJCF models.

Generates:
  1. assets/g1_5finger/g1_sharpa_hands.xml  (29 body + 44 finger = 73 DoF)
  2. assets/g1_5finger/scene_g1_sharpa.xml  (studio scene for whole-body + PiP rendering)
  3. assets/g1_5finger/scene_sharpa_atlas.xml (standalone right hand with Alta-crimson pads for 28-Hasta Atlas)

All Sharpa Wave meshes are referenced cleanly from assets/mujoco_menagerie/sharpa_wave/assets/{left,right}/
and G1 meshes from assets/mujoco_menagerie/unitree_g1/assets/ with zero duplication.
"""

from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

WORK_DIR = Path("/u/samarth0710/bharatanatyam_g1")
G1_DIR = WORK_DIR / "assets/mujoco_menagerie/unitree_g1"
SHARPA_DIR = WORK_DIR / "assets/mujoco_menagerie/sharpa_wave"
OUT_DIR = WORK_DIR / "assets/g1_5finger"

HAND_SCALE = 0.82       # Scales 20.3 cm human hand -> 16.6 cm matching Unitree G1 proportions
MASS_SCALE = 0.50       # Scales 1.31 kg -> 0.65 kg matching Inspire/Dex3-1 wrist payload spec
ALTA_CRIMSON = "0.78 0.11 0.15 1"   # Traditional Bharatanatyam Alta / Marudhani fingertip color
SHARPA_SILVER = "0.84 0.86 0.90 1"  # Harmonized with Unitree G1 metallic chassis


def scale_vec_str(s: str, factor: float) -> str:
    vals = [float(x) * factor for x in s.split()]
    return " ".join(f"{v:.6g}" for v in vals)


def prefix_name(name: str, side: str) -> str:
    if name.startswith(f"{side}_"):
        return name
    return f"{side}_{name}"


def transform_sharpa_tree(hand_xml: Path, side: str, scale: float, mass_scale: float):
    """Parse Sharpa Wave XML, namespace meshes/classes/sites/exclusions, and scale geometry cleanly."""
    tree = ET.parse(hand_xml)
    root = tree.getroot()
    mesh_subdir = f"../mujoco_menagerie/sharpa_wave/assets/{side}/"

    # 1. Collect meshes (namespaced per side to avoid left/right collisions like DP_Visual_HB1_TH, palm000)
    mesh_rename = {}
    meshes = []
    asset_el = root.find("asset")
    for m in asset_el.findall("mesh"):
        old_name = m.attrib.get("name") or Path(m.attrib["file"]).stem
        new_name = f"sw_{side}_{old_name}"
        mesh_rename[old_name] = new_name
        nm = ET.Element("mesh")
        nm.attrib["name"] = new_name
        nm.attrib["file"] = mesh_subdir + m.attrib["file"]
        if "content_type" in m.attrib:
            nm.attrib["content_type"] = m.attrib["content_type"]
        nm.attrib["scale"] = f"{scale:.6g} {scale:.6g} {scale:.6g}"
        meshes.append(nm)

    # 2. Extract root hand body and recursively scale positions, sizes, inertias, and rename meshes/sites
    wb = root.find("worldbody")
    hand_body = wb.find(f"body[@name='{side}_hand_C_MC']")
    assert hand_body is not None, f"Could not find {side}_hand_C_MC in {hand_xml}"

    def rewrite_body(el: ET.Element, is_root: bool = False):
        if el.tag == "body":
            if "childclass" in el.attrib:
                el.attrib["childclass"] = "sharpa"
            if not is_root and "pos" in el.attrib:
                el.attrib["pos"] = scale_vec_str(el.attrib["pos"], scale)
        elif el.tag == "inertial":
            if "pos" in el.attrib:
                el.attrib["pos"] = scale_vec_str(el.attrib["pos"], scale)
            if "mass" in el.attrib:
                el.attrib["mass"] = f"{float(el.attrib['mass']) * mass_scale:.6g}"
            if "diaginertia" in el.attrib:
                el.attrib["diaginertia"] = scale_vec_str(el.attrib["diaginertia"], mass_scale * scale * scale)
        elif el.tag == "geom":
            if "name" in el.attrib and not el.attrib["name"].startswith(f"{side}_"):
                el.attrib["name"] = f"{side}_{el.attrib['name']}"
            if "mesh" in el.attrib and el.attrib["mesh"] in mesh_rename:
                el.attrib["mesh"] = mesh_rename[el.attrib["mesh"]]
            if "pos" in el.attrib:
                el.attrib["pos"] = scale_vec_str(el.attrib["pos"], scale)
            if "fromto" in el.attrib:
                el.attrib["fromto"] = scale_vec_str(el.attrib["fromto"], scale)
            if "size" in el.attrib:
                el.attrib["size"] = scale_vec_str(el.attrib["size"], scale)
            if "class" in el.attrib:
                el.attrib["class"] = "sw_" + el.attrib["class"]
            if "material" in el.attrib:
                el.attrib["material"] = "sw_" + el.attrib["material"]
        elif el.tag == "site":
            if "name" in el.attrib and el.attrib["name"] == "wrist_site":
                el.attrib["name"] = f"{side}_sw_wrist_site"
            if "pos" in el.attrib:
                el.attrib["pos"] = scale_vec_str(el.attrib["pos"], scale)
            if "size" in el.attrib:
                el.attrib["size"] = scale_vec_str(el.attrib["size"], scale)
        elif el.tag == "joint":
            if "class" in el.attrib:
                el.attrib["class"] = "sw_" + el.attrib["class"]
            if "pos" in el.attrib:
                el.attrib["pos"] = scale_vec_str(el.attrib["pos"], scale)

        for child in list(el):
            rewrite_body(child, is_root=False)

    rewrite_body(hand_body, is_root=True)

    # 3. Contact exclusions
    exclusions = []
    contact_el = root.find("contact")
    if contact_el is not None:
        for ex in contact_el.findall("exclude"):
            exclusions.append(ex)

    # 4. Actuators (left_hand uses <position>, right_hand uses <general>)
    actuators = []
    act_el = root.find("actuator")
    if act_el is not None:
        for act in list(act_el):
            if "class" in act.attrib and act.attrib["class"] != "sharpa":
                act.attrib["class"] = "sw_" + act.attrib["class"]
            actuators.append(act)

    return meshes, hand_body, exclusions, actuators


def build_g1_sharpa():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Parse clean 29-DoF G1 base XML (no Dex3-1 hands)
    g1_tree = ET.parse(G1_DIR / "g1.xml")
    g1_root = g1_tree.getroot()
    g1_root.attrib["model"] = "g1_29dof_with_sharpa_5finger"

    # Update compiler meshdir to point to unitree_g1/assets/
    compiler = g1_root.find("compiler")
    compiler.attrib["meshdir"] = "../mujoco_menagerie/unitree_g1/assets"

    # Add Sharpa Wave defaults cleanly under a separate <default class="sharpa"> block
    default_root = g1_root.find("default")
    sw_default = ET.fromstring(f"""
    <default class="sharpa">
      <site size="0.002 0.004 0.004" group="5" rgba="1 0 0 1"/>
      <default class="sw_visual">
        <geom type="mesh" contype="0" conaffinity="0" group="2" material="sw_silver"/>
      </default>
      <default class="sw_collision">
        <geom type="capsule" group="3" rgba="0.8 0.2 0.2 0.3" condim="4" friction="0.6 0.005 0.0001"/>
      </default>
      <default class="sw_elastomer_visual">
        <geom type="mesh" contype="0" conaffinity="0" group="2" material="sw_alta"/>
      </default>
      <default class="sw_elastomer_collision">
        <geom type="capsule" group="3" rgba="0.8 0.1 0.15 0.4" condim="4" friction="1.0 0.005 0.0001" solref="0.06 0.9"/>
      </default>
      <default class="sw_CMC_joint">
        <joint actuatorfrcrange="-3.3 3.3" armature="0.00451" damping="0.02" frictionloss="0.01"/>
        <position kp="12" dampratio="1" inheritrange="1.0"/>
      </default>
      <default class="sw_PCMC_joint">
        <joint actuatorfrcrange="-0.5285 0.5285" armature="0.000136" damping="0.01" frictionloss="0.005"/>
        <position kp="6" dampratio="1" inheritrange="1.0"/>
      </default>
      <default class="sw_MCP_joint">
        <joint actuatorfrcrange="-1.864 1.864" armature="0.00129" damping="0.015" frictionloss="0.01"/>
        <position kp="10" dampratio="1" inheritrange="1.0"/>
      </default>
      <default class="sw_PIP_joint">
        <joint actuatorfrcrange="-0.638 0.638" armature="0.000415" damping="0.008" frictionloss="0.005"/>
        <position kp="8" dampratio="1" inheritrange="1.0"/>
      </default>
      <default class="sw_DIP_joint">
        <joint actuatorfrcrange="-0.189369 0.189369" armature="2.42e-05" damping="0.004" frictionloss="0.002"/>
        <position kp="5" dampratio="1" inheritrange="1.0"/>
      </default>
    </default>
    """)
    default_root.append(sw_default)

    # Add materials & meshes to <asset>
    asset_el = g1_root.find("asset")
    asset_el.append(ET.Element("material", {"name": "sw_silver", "rgba": SHARPA_SILVER, "specular": "0.35", "shininess": "0.4"}))
    asset_el.append(ET.Element("material", {"name": "sw_alta", "rgba": ALTA_CRIMSON, "specular": "0.25", "shininess": "0.3"}))
    asset_el.append(ET.Element("material", {"name": "sw_green", "rgba": ALTA_CRIMSON, "specular": "0.25", "shininess": "0.3"}))

    # Transform both left and right hands
    l_meshes, l_body, l_ex, l_act = transform_sharpa_tree(SHARPA_DIR / "left_hand.xml", "left", HAND_SCALE, MASS_SCALE)
    r_meshes, r_body, r_ex, r_act = transform_sharpa_tree(SHARPA_DIR / "right_hand.xml", "right", HAND_SCALE, MASS_SCALE)

    for m in l_meshes + r_meshes:
        asset_el.append(m)

    # Mount left & right hands onto left_wrist_yaw_link and right_wrist_yaw_link
    # Verified right-handed axes:
    #   Right: Sharpa (+X palmar, +Y radial, +Z distal) -> G1 (+Y palmar, +Z radial, +X distal) => quat="0.5 0.5 0.5 0.5"
    #   Left:  Sharpa (+X palmar, -Y radial, +Z distal) -> G1 (-Y palmar, +Z radial, +X distal) => quat="0.5 -0.5 0.5 -0.5"
    l_body.attrib["pos"] = "0.038 0.002 0.0"
    l_body.attrib["quat"] = "0.5 -0.5 0.5 -0.5"
    r_body.attrib["pos"] = "0.038 -0.002 0.0"
    r_body.attrib["quat"] = "0.5 0.5 0.5 0.5"

    # Find wrist yaw links in G1 tree, remove G1 rubber-hand stub geoms if present, and attach Sharpa palms
    for side, body_el in [("left", l_body), ("right", r_body)]:
        wrist_body = g1_root.find(f".//body[@name='{side}_wrist_yaw_link']")
        assert wrist_body is not None, f"Missing {side}_wrist_yaw_link in g1.xml"
        # Remove rubber hand stub geom if g1.xml has one
        for geom in list(wrist_body.findall("geom")):
            if "rubber_hand" in geom.attrib.get("mesh", ""):
                wrist_body.remove(geom)
        wrist_body.append(body_el)

    # Add contact exclusions
    contact_el = g1_root.find("contact")
    if contact_el is None:
        contact_el = ET.SubElement(g1_root, "contact")
    for ex in l_ex + r_ex:
        contact_el.append(ex)
    # Exclude wrist_yaw_link <-> palm contact
    contact_el.append(ET.Element("exclude", {"body1": "left_wrist_yaw_link", "body2": "left_hand_C_MC"}))
    contact_el.append(ET.Element("exclude", {"body1": "right_wrist_yaw_link", "body2": "right_hand_C_MC"}))

    # Add finger position actuators
    act_el = g1_root.find("actuator")
    for a in l_act + r_act:
        act_el.append(a)

    # Remove stale keyframe from g1.xml (whose qpos length is 36, not 80)
    kf = g1_root.find("keyframe")
    if kf is not None:
        g1_root.remove(kf)

    # Write g1_sharpa_hands.xml
    g1_out = OUT_DIR / "g1_sharpa_hands.xml"
    ET.indent(g1_tree, space="  ")
    g1_tree.write(g1_out, encoding="unicode")

    # Write studio scene_g1_sharpa.xml
    scene_xml = """<mujoco model="g1_sharpa_bharatanatyam_scene">
  <include file="g1_sharpa_hands.xml"/>
  <statistic center="0 0 0.7" extent="1.5"/>
  <visual>
    <headlight diffuse="0.7 0.7 0.72" ambient="0.35 0.35 0.38" specular="0.1 0.1 0.1"/>
    <rgba haze="0.12 0.16 0.24 1"/>
    <global azimuth="160" elevation="-15" offwidth="1920" offheight="1080"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.18 0.24 0.36" rgb2="0.05 0.07 0.12" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.14 0.18 0.26" rgb2="0.10 0.13 0.20"
      markrgb="0.45 0.50 0.62" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.18"/>
  </asset>
  <worldbody>
    <light pos="1.5 -1.5 3.5" dir="-0.4 0.4 -1" directional="true" diffuse="0.85 0.82 0.78"/>
    <light pos="-1.5 1.5 2.5" dir="0.4 -0.4 -1" directional="true" diffuse="0.40 0.45 0.55"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
  </worldbody>
</mujoco>
"""
    (OUT_DIR / "scene_g1_sharpa.xml").write_text(scene_xml)

    # Write standalone right-hand atlas scene (Alta-crimson fingertip pads on dark studio backdrop)
    atlas_tree = ET.parse(SHARPA_DIR / "right_hand.xml")
    atlas_root = atlas_tree.getroot()
    atlas_root.find("compiler").attrib["meshdir"] = "../mujoco_menagerie/sharpa_wave/assets/right/"
    for mat in atlas_root.findall("./asset/material"):
        if mat.attrib.get("name") == "green":
            mat.attrib["rgba"] = ALTA_CRIMSON
            mat.attrib["specular"] = "0.25"
            mat.attrib["shininess"] = "0.35"
        elif mat.attrib.get("name") == "silver":
            mat.attrib["rgba"] = SHARPA_SILVER
            mat.attrib["specular"] = "0.35"
            mat.attrib["shininess"] = "0.45"
    # Add visual offscreen resolution and warm studio lighting
    vis = ET.SubElement(atlas_root, "visual")
    ET.SubElement(vis, "headlight", {"diffuse": "0.75 0.73 0.70", "ambient": "0.38 0.36 0.38", "specular": "0.15 0.15 0.15"})
    ET.SubElement(vis, "global", {"offwidth": "1200", "offheight": "1200"})
    asset_a = atlas_root.find("asset")
    ET.SubElement(asset_a, "texture", {
        "type": "skybox", "builtin": "gradient",
        "rgb1": "0.11 0.13 0.19", "rgb2": "0.05 0.06 0.09",
        "width": "512", "height": "512"
    })
    wb_a = atlas_root.find("worldbody")
    ET.SubElement(wb_a, "light", {"pos": "0.4 0.3 0.5", "dir": "-0.6 -0.4 -0.6", "directional": "true", "diffuse": "0.90 0.86 0.80"})
    ET.SubElement(wb_a, "light", {"pos": "-0.3 -0.4 0.3", "dir": "0.5 0.6 -0.4", "directional": "true", "diffuse": "0.45 0.50 0.62"})
    atlas_out = OUT_DIR / "scene_sharpa_atlas.xml"
    ET.indent(atlas_tree, space="  ")
    atlas_tree.write(atlas_out, encoding="unicode")

    # Quick MuJoCo load + kinematic verification
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(OUT_DIR / "scene_g1_sharpa.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print(f"SUCCESS: Loaded scene_g1_sharpa.xml | nq={m.nq}, nv={m.nv}, nu={m.nu} (29 body + {m.nu - 29} finger)")
    for side in ["left", "right"]:
        w = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_yaw_link")]
        t = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_thumb_fingertip")]
        idx = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_index_fingertip")]
        pky = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_pinky_fingertip")]
        print(f"  {side:5s} wrist={np.round(w,3)} thumb={np.round(t,3)} index={np.round(idx,3)} pinky={np.round(pky,3)}")
        # Check radial = +Z (index Z > pinky Z) and distal = +X (index X > wrist X)
        assert idx[0] > w[0] + 0.12, f"{side} fingers not extending along +X!"
        assert idx[2] > pky[2] + 0.03, f"{side} index not above pinky (+Z radial)!"
    # Also verify atlas scene loads
    ma = mujoco.MjModel.from_xml_path(str(atlas_out))
    print(f"SUCCESS: Loaded scene_sharpa_atlas.xml | nq={ma.nq}, nv={ma.nv}, nu={ma.nu}")


if __name__ == "__main__":
    build_g1_sharpa()
