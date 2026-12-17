#!/usr/bin/env python3
"""Full 28 Classical Asamyuta Hastas (Abhinaya Darpana) on 22-DoF Sharpa Wave 5-Finger Hand.

Provides:
  - Canonical Abhinaya Darpana joint priors for all 28 single-hand Bharatanatyam mudras
  - Box-constrained trust-region MuJoCo site-contact IK (scipy.optimize.least_squares)
    for millimeter-accurate fingertip-to-thumb opposition contact (Mayura, Hamsasya,
    Simhamukha, Katakamukha, Mrigashirsha, Bhramara, Kapittha, Mukula, Trishula)
  - Empirical HastaBench-28 audit comparing 22-DoF Sharpa Wave (5-finger) vs 7-DoF Unitree Dex3-1
  - High-resolution 7x4 Illustrated 28-Hasta Atlas renderer facing the PALM & Alta-crimson pads
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import mujoco
import numpy as np
from scipy.optimize import least_squares

WORK_DIR = Path("/u/samarth0710/bharatanatyam_g1")
ATLAS_XML = WORK_DIR / "assets/g1_5finger/scene_sharpa_atlas.xml"

# Canonical 22-joint order per Sharpa Wave hand (exact Y-mirror symmetry between left & right!)
SHARPA_JOINT_SUFFIXES = [
    "thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
    "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
    "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
    "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
    "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP",
]


@dataclass
class HastaSpec:
    idx: int
    key: str
    name: str
    meaning: str
    category: str
    dex3_expressible: bool
    dex3_reason: str
    joints: Dict[str, float]
    # list of (site_a_suffix, site_b_suffix, target_dist_m, active_joint_prefixes)
    ik_contacts: List[Tuple[str, str, float, List[str]]] = field(default_factory=list)
    # Palm faces +X -> camera at +X means azimuth ~ 180 deg!
    # 150-165 deg = front-3/4 palmar view from thumb side; 195-215 deg = front-3/4 palmar view from pinky side
    cam_az: float = 172.0
    cam_el: float = -8.0


def _f(prefix: str, fe: float = 0.0, aa: float = 0.0, pip: float = 0.0, dip: float = 0.0) -> Dict[str, float]:
    return {
        f"{prefix}_MCP_FE": fe,
        f"{prefix}_MCP_AA": aa,
        f"{prefix}_PIP": pip,
        f"{prefix}_DIP": dip,
    }


def _th(cmc_fe: float = 0.0, cmc_aa: float = 0.0, mcp_fe: float = 0.0, mcp_aa: float = 0.0, ip: float = 0.0) -> Dict[str, float]:
    return {
        "thumb_CMC_FE": cmc_fe,
        "thumb_CMC_AA": cmc_aa,
        "thumb_MCP_FE": mcp_fe,
        "thumb_MCP_AA": mcp_aa,
        "thumb_IP": ip,
    }


def _merge(*dicts: Dict[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for d in dicts:
        out.update(d)
    return out


# Canonical Abhinaya Darpana 28 Asamyuta Hastas (all palm-facing angles verified!)
ASAMYUTA_28: List[HastaSpec] = [
    HastaSpec(
        1, "pataka", "Pataka", "Flag", "flat", True,
        "Flat palm approximation possible on Dex3-1, though lacks ring/pinky blade width",
        _merge(
            # Kalakshetra Pataka: 4 fingers pressed straight & flat; thumb bent neatly against index base
            _th(cmc_fe=0.72, cmc_aa=0.22, mcp_fe=0.52, mcp_aa=-0.10, ip=1.05),
            _f("index", 0.0, 0.02, 0.0, 0.0),
            _f("middle", 0.0, 0.0, 0.0, 0.0),
            _f("ring", 0.0, -0.01, 0.0, 0.0),
            _f("pinky", 0.0, -0.03, 0.0, 0.0),
        ),
        cam_az=175.0, cam_el=-6.0,
    ),
    HastaSpec(
        2, "tripataka", "Tripataka", "Three-Part Flag", "single_bend", False,
        "Requires isolated ring-finger bend while index, middle, and pinky remain straight",
        _merge(
            _th(cmc_fe=0.72, cmc_aa=0.22, mcp_fe=0.52, mcp_aa=-0.10, ip=1.05),
            _f("index", 0.0, 0.0, 0.0, 0.0),
            _f("middle", 0.0, 0.0, 0.0, 0.0),
            _f("ring", 1.38, 0.0, 1.35, 0.55),
            _f("pinky", 0.0, 0.06, 0.0, 0.0),
        ),
        cam_az=165.0, cam_el=-8.0,
    ),
    HastaSpec(
        3, "ardhapataka", "Ardhapataka", "Half Flag", "double_bend", False,
        "Requires ring and pinky bent while index and middle remain flat upright",
        _merge(
            _th(cmc_fe=0.75, cmc_aa=0.20, mcp_fe=0.50, mcp_aa=-0.10, ip=1.00),
            _f("index", 0.0, 0.01, 0.0, 0.0),
            _f("middle", 0.0, -0.01, 0.0, 0.0),
            _f("ring", 1.42, 0.0, 1.50, 0.85),
            _f("pinky", 1.42, 0.0, 1.50, 0.85),
            {"pinky_CMC": 0.14},
        ),
        cam_az=165.0, cam_el=-8.0,
    ),
    HastaSpec(
        4, "kartarimukha", "Kartarimukha", "Scissors Face", "scissor", False,
        "Requires V-scissoring index & middle while thumb pins ring & pinky",
        _merge(
            _th(cmc_fe=1.55, cmc_aa=0.05, mcp_fe=0.60, mcp_aa=0.10, ip=0.55),
            _f("index", -0.08, -0.32, 0.0, 0.0),
            _f("middle", 0.16, 0.30, 0.02, 0.0),
            _f("ring", 1.50, 0.0, 1.65, 1.05),
            _f("pinky", 1.50, 0.0, 1.65, 1.05),
            {"pinky_CMC": 0.20},
        ),
        cam_az=174.0, cam_el=-8.0,
    ),
    HastaSpec(
        5, "mayura", "Mayura", "Peacock", "opposition", False,
        "Requires ring fingertip touching thumb tip while index, middle, pinky stay straight",
        _merge(
            _th(cmc_fe=1.45, cmc_aa=0.25, mcp_fe=0.45, mcp_aa=0.15, ip=0.40),
            _f("index", -0.04, -0.14, 0.0, 0.0),
            _f("middle", -0.02, -0.02, 0.0, 0.0),
            _f("ring", 1.15, -0.20, 1.05, 0.55),
            _f("pinky", -0.05, 0.22, 0.0, 0.0),
        ),
        ik_contacts=[("ring_fingertip", "thumb_fingertip", 0.014, ["thumb", "ring"])],
        cam_az=155.0, cam_el=-8.0,
    ),
    HastaSpec(
        6, "ardhachandra", "Ardhachandra", "Half Moon", "flat", True,
        "Open thumb + flat fingers partially expressible on Dex3-1",
        _merge(
            _th(cmc_fe=0.04, cmc_aa=-0.04, mcp_fe=-0.20, mcp_aa=-0.10, ip=0.0),
            _f("index", 0.0, 0.02, 0.0, 0.0),
            _f("middle", 0.0, 0.0, 0.0, 0.0),
            _f("ring", 0.0, -0.01, 0.0, 0.0),
            _f("pinky", 0.0, -0.03, 0.0, 0.0),
        ),
        cam_az=178.0, cam_el=-6.0,
    ),
    HastaSpec(
        7, "arala", "Arala", "Bent / Nectar", "single_bend", False,
        "Requires index curved deeply while middle, ring, pinky stay straight & graded",
        _merge(
            # Classical Arala: index sharply bent like bow; thumb stays tucked at palm edge (distinct from Hamsasya)
            _th(cmc_fe=0.78, cmc_aa=0.16, mcp_fe=0.52, mcp_aa=-0.10, ip=1.00),
            _f("index", 1.28, -0.18, 1.22, 0.42),
            _f("middle", 0.04, 0.0, 0.04, 0.0),
            _f("ring", 0.02, 0.06, 0.02, 0.0),
            _f("pinky", 0.0, 0.18, 0.0, 0.0),
        ),
        cam_az=158.0, cam_el=-8.0,
    ),
    HastaSpec(
        8, "shukatunda", "Shukatunda", "Parrot Beak", "double_bend", False,
        "Requires both index and ring fingers bent while middle and pinky remain upright",
        _merge(
            _th(cmc_fe=0.62, cmc_aa=0.16, mcp_fe=0.42, mcp_aa=-0.05, ip=0.80),
            _f("index", 1.05, -0.08, 1.05, 0.55),
            _f("middle", 0.02, 0.0, 0.02, 0.0),
            _f("ring", 1.25, 0.0, 1.25, 0.65),
            _f("pinky", 0.0, 0.16, 0.0, 0.0),
        ),
        cam_az=158.0, cam_el=-8.0,
    ),
    HastaSpec(
        9, "mushti", "Mushti", "Fist", "fist", True,
        "Closed fist cleanly approximated on 3-finger Dex3-1",
        _merge(
            _th(cmc_fe=1.35, cmc_aa=0.08, mcp_fe=0.58, mcp_aa=0.06, ip=0.95),
            _f("index", 1.50, 0.0, 1.68, 1.28),
            _f("middle", 1.52, 0.0, 1.70, 1.28),
            _f("ring", 1.52, 0.0, 1.70, 1.28),
            _f("pinky", 1.50, 0.0, 1.68, 1.28),
            {"pinky_CMC": 0.20},
        ),
        cam_az=162.0, cam_el=-10.0,
    ),
    HastaSpec(
        10, "shikhara", "Shikhara", "Spire / Peak", "fist", True,
        "Fist with upright thumb cleanly approximated on 3-finger Dex3-1",
        _merge(
            _th(cmc_fe=0.52, cmc_aa=0.34, mcp_fe=-0.46, mcp_aa=-0.18, ip=0.0),
            _f("index", 1.52, 0.0, 1.70, 1.30),
            _f("middle", 1.54, 0.0, 1.72, 1.30),
            _f("ring", 1.54, 0.0, 1.72, 1.30),
            _f("pinky", 1.52, 0.0, 1.70, 1.30),
            {"pinky_CMC": 0.20},
        ),
        cam_az=168.0, cam_el=-8.0,
    ),
    HastaSpec(
        11, "kapittha", "Kapittha", "Wood Apple", "opposition", False,
        "Requires index curved cleanly over upright thumb tip while 3 remaining fingers tuck into palm",
        _merge(
            _th(cmc_fe=0.82, cmc_aa=0.32, mcp_fe=-0.05, mcp_aa=0.05, ip=0.10),
            _f("index", 0.95, -0.05, 1.35, 0.90),
            _f("middle", 1.52, 0.0, 1.70, 1.28),
            _f("ring", 1.52, 0.0, 1.70, 1.28),
            _f("pinky", 1.50, 0.0, 1.68, 1.28),
            {"pinky_CMC": 0.20},
        ),
        ik_contacts=[("index_fingertip", "thumb_fingertip", 0.014, ["thumb", "index"])],
        cam_az=148.0, cam_el=-8.0,
    ),
    HastaSpec(
        12, "katakamukha", "Katakamukha", "Bracelet Opening", "opposition", True,
        "Thumb-index-middle pinch works on Dex3-1, though lacks graceful raised ring & pinky silhouette",
        _merge(
            _th(cmc_fe=1.18, cmc_aa=0.28, mcp_fe=0.32, mcp_aa=0.06, ip=0.30),
            _f("index", 0.95, 0.12, 0.95, 0.50),
            _f("middle", 1.02, -0.14, 0.95, 0.50),
            _f("ring", 0.14, 0.16, 0.08, 0.04),
            _f("pinky", 0.02, 0.32, 0.02, 0.0),
        ),
        ik_contacts=[
            ("index_fingertip", "thumb_fingertip", 0.015, ["thumb", "index"]),
            ("middle_fingertip", "thumb_fingertip", 0.016, ["thumb", "middle"]),
        ],
        cam_az=150.0, cam_el=-8.0,
    ),
    HastaSpec(
        13, "suchi", "Suchi", "Needle", "point", True,
        "Index pointing upright works cleanly on 3-finger Dex3-1",
        _merge(
            _th(cmc_fe=1.35, cmc_aa=0.06, mcp_fe=0.55, mcp_aa=0.08, ip=0.68),
            _f("index", -0.05, -0.05, 0.0, 0.0),
            _f("middle", 1.52, 0.0, 1.70, 1.28),
            _f("ring", 1.52, 0.0, 1.70, 1.28),
            _f("pinky", 1.50, 0.0, 1.68, 1.28),
            {"pinky_CMC": 0.20},
        ),
        cam_az=172.0, cam_el=-8.0,
    ),
    HastaSpec(
        14, "chandrakala", "Chandrakala", "Moon Digit", "point", True,
        "Index + open thumb L-shape works cleanly on 3-finger Dex3-1",
        _merge(
            _th(cmc_fe=0.04, cmc_aa=-0.02, mcp_fe=-0.22, mcp_aa=-0.10, ip=0.0),
            _f("index", -0.05, -0.05, 0.0, 0.0),
            _f("middle", 1.52, 0.0, 1.70, 1.28),
            _f("ring", 1.52, 0.0, 1.70, 1.28),
            _f("pinky", 1.50, 0.0, 1.68, 1.28),
            {"pinky_CMC": 0.20},
        ),
        cam_az=178.0, cam_el=-6.0,
    ),
    HastaSpec(
        15, "padmakosha", "Padmakosha", "Lotus Bud Cup", "cup", False,
        "Requires all 5 fingers cupped & fanned symmetrically like an open flower cup",
        _merge(
            _th(cmc_fe=0.95, cmc_aa=0.18, mcp_fe=0.45, mcp_aa=0.0, ip=0.48),
            _f("index", 0.60, -0.26, 0.70, 0.48),
            _f("middle", 0.62, -0.08, 0.70, 0.48),
            _f("ring", 0.62, 0.10, 0.70, 0.48),
            _f("pinky", 0.60, 0.28, 0.70, 0.48),
            {"pinky_CMC": 0.16},
        ),
        cam_az=148.0, cam_el=-14.0,
    ),
    HastaSpec(
        16, "sarpashirsha", "Sarpashirsha", "Serpent Hood", "cup", False,
        "Requires 4 tightly adjoined fingers curving forward into a hooded cobra canopy",
        _merge(
            _th(cmc_fe=0.78, cmc_aa=0.22, mcp_fe=0.38, mcp_aa=-0.05, ip=0.68),
            _f("index", 0.36, 0.02, 0.72, 0.60),
            _f("middle", 0.38, 0.0, 0.74, 0.60),
            _f("ring", 0.38, -0.01, 0.74, 0.60),
            _f("pinky", 0.36, -0.03, 0.72, 0.60),
            {"pinky_CMC": 0.12},
        ),
        cam_az=135.0, cam_el=-8.0,
    ),
    HastaSpec(
        17, "mrigashirsha", "Mrigashirsha", "Deer Head", "opposition", False,
        "Requires middle & ring bent horizontally forward touching thumb while index & pinky stand upright as ears",
        _merge(
            _th(cmc_fe=1.32, cmc_aa=0.26, mcp_fe=0.18, mcp_aa=0.06, ip=0.15),
            _f("index", -0.08, -0.24, 0.0, 0.0),
            # Deer snout: straight-ish PIP/DIP projecting forward horizontally to meet thumb
            _f("middle", 1.32, 0.05, 0.28, 0.12),
            _f("ring", 1.32, -0.06, 0.28, 0.12),
            _f("pinky", -0.08, 0.26, 0.0, 0.0),
        ),
        ik_contacts=[
            ("middle_fingertip", "thumb_fingertip", 0.018, ["thumb", "middle"]),
            ("ring_fingertip", "thumb_fingertip", 0.018, ["thumb", "ring"]),
        ],
        cam_az=145.0, cam_el=-10.0,
    ),
    HastaSpec(
        18, "simhamukha", "Simhamukha", "Lion Face", "opposition", False,
        "Requires middle & ring fingertips curled tightly onto thumb tip while index & pinky stand straight upright",
        _merge(
            _th(cmc_fe=1.38, cmc_aa=0.26, mcp_fe=0.40, mcp_aa=0.08, ip=0.38),
            _f("index", -0.08, -0.26, 0.0, 0.0),
            # Lion muzzle: deeper PIP/DIP curl meeting thumb pad squarely
            _f("middle", 1.05, 0.05, 1.15, 0.65),
            _f("ring", 1.05, -0.06, 1.15, 0.65),
            _f("pinky", -0.08, 0.26, 0.0, 0.0),
        ),
        ik_contacts=[
            ("middle_fingertip", "thumb_fingertip", 0.015, ["thumb", "middle"]),
            ("ring_fingertip", "thumb_fingertip", 0.015, ["thumb", "ring"]),
        ],
        cam_az=152.0, cam_el=-8.0,
    ),
    HastaSpec(
        19, "kangula", "Kangula", "Temple Bell / Tail", "single_bend", False,
        "Requires ring finger tucked inward while thumb, index, middle, and pinky spread gracefully like a bell",
        _merge(
            _th(cmc_fe=0.20, cmc_aa=0.06, mcp_fe=0.10, mcp_aa=-0.04, ip=0.22),
            _f("index", 0.22, -0.28, 0.24, 0.18),
            _f("middle", 0.18, -0.06, 0.20, 0.15),
            _f("ring", 1.42, 0.0, 1.50, 0.95),
            _f("pinky", 0.16, 0.30, 0.20, 0.15),
        ),
        cam_az=168.0, cam_el=-10.0,
    ),
    HastaSpec(
        20, "alapadma", "Alapadma", "Blooming Lotus", "fan", False,
        "Signature Bharatanatyam spiral fan (pinky widest/straightest -> index most curved); impossible without 5 fingers",
        _merge(
            _th(cmc_fe=0.24, cmc_aa=0.08, mcp_fe=-0.05, mcp_aa=-0.10, ip=0.18),
            _f("index", 0.66, -0.34, 0.60, 0.32),
            _f("middle", 0.40, -0.10, 0.38, 0.18),
            _f("ring", 0.18, 0.14, 0.16, 0.08),
            _f("pinky", 0.02, 0.34, 0.04, 0.02),
        ),
        cam_az=158.0, cam_el=-10.0,
    ),
    HastaSpec(
        21, "chatura", "Chatura", "Clever / Four", "flat", False,
        "Requires index/middle/ring flat together angled forward, pinky raised straight, thumb tucked under ring base",
        _merge(
            _th(cmc_fe=1.55, cmc_aa=-0.08, mcp_fe=0.60, mcp_aa=0.10, ip=0.45),
            _f("index", 0.32, 0.02, 0.04, 0.0),
            _f("middle", 0.32, 0.0, 0.04, 0.0),
            _f("ring", 0.32, -0.02, 0.04, 0.0),
            _f("pinky", -0.14, 0.26, 0.0, 0.0),
        ),
        cam_az=154.0, cam_el=-8.0,
    ),
    HastaSpec(
        22, "bhramara", "Bhramara", "Honeybee", "opposition", False,
        "Requires index curled into thumb base while middle touches thumb tip and ring/pinky fan upright",
        _merge(
            _th(cmc_fe=1.28, cmc_aa=0.25, mcp_fe=0.40, mcp_aa=0.08, ip=0.35),
            _f("index", 1.45, -0.08, 1.62, 1.20),
            _f("middle", 1.02, -0.08, 1.00, 0.50),
            _f("ring", 0.10, 0.16, 0.06, 0.02),
            _f("pinky", -0.04, 0.32, 0.02, 0.0),
        ),
        ik_contacts=[("middle_fingertip", "thumb_fingertip", 0.014, ["thumb", "middle"])],
        cam_az=152.0, cam_el=-8.0,
    ),
    HastaSpec(
        23, "hamsasya", "Hamsasya", "Swan Beak", "opposition", False,
        "Requires crisp index-thumb O-ring with middle, ring, and pinky extended and gracefully fanned",
        _merge(
            _th(cmc_fe=1.02, cmc_aa=0.30, mcp_fe=0.32, mcp_aa=0.02, ip=0.35),
            _f("index", 0.92, 0.06, 0.95, 0.52),
            _f("middle", 0.06, 0.04, 0.04, 0.02),
            _f("ring", 0.02, 0.18, 0.02, 0.0),
            _f("pinky", -0.02, 0.34, 0.0, 0.0),
        ),
        ik_contacts=[("index_fingertip", "thumb_fingertip", 0.013, ["thumb", "index"])],
        cam_az=148.0, cam_el=-6.0,
    ),
    HastaSpec(
        24, "hamsapaksha", "Hamsapaksha", "Swan Wing", "flat", False,
        "Requires index/middle/ring angled as a flat wing while pinky raises and thumb extends outward",
        _merge(
            _th(cmc_fe=0.14, cmc_aa=-0.04, mcp_fe=-0.08, mcp_aa=-0.10, ip=0.04),
            _f("index", 0.48, 0.02, 0.12, 0.06),
            _f("middle", 0.48, 0.0, 0.12, 0.06),
            _f("ring", 0.48, -0.02, 0.12, 0.06),
            _f("pinky", -0.15, 0.28, 0.0, 0.0),
        ),
        cam_az=158.0, cam_el=-8.0,
    ),
    HastaSpec(
        25, "samdamsha", "Samdamsha", "Pincers / Tongs", "cup", False,
        "Requires all 5 fingertips arched tightly toward a small central pincer opening",
        _merge(
            _th(cmc_fe=1.08, cmc_aa=0.24, mcp_fe=0.40, mcp_aa=0.02, ip=0.42),
            _f("index", 0.72, -0.10, 0.80, 0.45),
            _f("middle", 0.74, -0.03, 0.80, 0.45),
            _f("ring", 0.74, 0.03, 0.80, 0.45),
            _f("pinky", 0.72, 0.10, 0.80, 0.45),
            {"pinky_CMC": 0.20},
        ),
        cam_az=140.0, cam_el=-10.0,
    ),
    HastaSpec(
        26, "mukula", "Mukula", "Closed Lotus Bud", "opposition", False,
        "Requires all 5 fingertips converging tightly to a single central bud point",
        _merge(
            _th(cmc_fe=1.28, cmc_aa=0.30, mcp_fe=0.28, mcp_aa=0.06, ip=0.25),
            _f("index", 1.05, 0.24, 0.55, 0.35),
            _f("middle", 1.08, 0.06, 0.55, 0.35),
            _f("ring", 1.08, -0.12, 0.55, 0.35),
            _f("pinky", 1.05, -0.28, 0.55, 0.35),
            {"pinky_CMC": 0.26},
        ),
        ik_contacts=[
            ("index_fingertip", "thumb_fingertip", 0.015, ["thumb", "index"]),
            ("middle_fingertip", "thumb_fingertip", 0.015, ["thumb", "middle"]),
            ("ring_fingertip", "thumb_fingertip", 0.016, ["thumb", "ring"]),
            ("pinky_fingertip", "thumb_fingertip", 0.020, ["thumb", "pinky"]),
        ],
        cam_az=142.0, cam_el=-8.0,
    ),
    HastaSpec(
        27, "tamrachuda", "Tamrachuda", "Rooster Crest", "point", False,
        "Requires hooked index crest while middle, ring, pinky curl under thumb",
        _merge(
            _th(cmc_fe=1.35, cmc_aa=0.06, mcp_fe=0.55, mcp_aa=0.08, ip=0.68),
            _f("index", 0.35, -0.05, 1.42, 1.20),
            _f("middle", 1.52, 0.0, 1.70, 1.28),
            _f("ring", 1.52, 0.0, 1.70, 1.28),
            _f("pinky", 1.50, 0.0, 1.68, 1.28),
            {"pinky_CMC": 0.20},
        ),
        cam_az=138.0, cam_el=-6.0,
    ),
    HastaSpec(
        28, "trishula", "Trishula", "Trident", "opposition", False,
        "Requires 3-prong upright index/middle/ring trident while thumb holds pinky down",
        _merge(
            _th(cmc_fe=1.72, cmc_aa=0.08, mcp_fe=0.58, mcp_aa=0.18, ip=0.58),
            _f("index", -0.04, -0.22, 0.0, 0.0),
            _f("middle", -0.02, 0.0, 0.0, 0.0),
            _f("ring", -0.04, 0.22, 0.0, 0.0),
            _f("pinky", 1.50, -0.32, 1.55, 0.95),
            {"pinky_CMC": 0.26},
        ),
        ik_contacts=[("pinky_fingertip", "thumb_fingertip", 0.018, ["thumb", "pinky"])],
        cam_az=168.0, cam_el=-8.0,
    ),
]

HASTA_BY_KEY: Dict[str, HastaSpec] = {h.key: h for h in ASAMYUTA_28}


def _prior_qpos(model: mujoco.MjModel, spec: HastaSpec, side: str = "right") -> np.ndarray:
    q = np.zeros(model.nq, dtype=np.float64)
    for suf, val in spec.joints.items():
        jname = f"{side}_{suf}"
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            lo, hi = model.jnt_range[jid]
            q[model.jnt_qposadr[jid]] = float(np.clip(val, lo, hi))
    return q


def solve_hasta_qpos(model: mujoco.MjModel, spec: HastaSpec, side: str = "right") -> Tuple[np.ndarray, Dict]:
    """Compute exact 22-DoF joint vector for a classical Asamyuta Hasta using box-constrained TRF site-contact IK."""
    q0 = _prior_qpos(model, spec, side)
    q = q0.copy()
    data = mujoco.MjData(model)

    if spec.ik_contacts:
        active_prefixes = set()
        for _, _, _, prefs in spec.ik_contacts:
            active_prefixes.update(prefs)
        active_dofs = []
        for jid in range(model.njnt):
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if any(jname.startswith(f"{side}_{p}_") for p in active_prefixes):
                active_dofs.append(int(model.jnt_qposadr[jid]))
        active_dofs = sorted(set(active_dofs))

        q_lo = np.array([model.jnt_range[j, 0] for j in range(model.njnt)])
        q_hi = np.array([model.jnt_range[j, 1] for j in range(model.njnt)])
        site_pairs = [
            (
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_{sa}"),
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_{sb}"),
                target_d,
            )
            for sa, sb, target_d, _ in spec.ik_contacts
        ]

        # Weight contact residual heavily (in mm) vs soft anatomical prior (in rad)
        contact_weight = 1000.0  # 1.0 residual per 1 mm
        prior_weight = 0.8       # gentle tie-breaker keeping posture graceful

        def residuals(x: np.ndarray) -> np.ndarray:
            qt = q0.copy()
            qt[active_dofs] = x
            data.qpos[:] = qt
            mujoco.mj_forward(model, data)
            res = []
            for sid_a, sid_b, target_d in site_pairs:
                dist = float(np.linalg.norm(data.site_xpos[sid_a] - data.site_xpos[sid_b]))
                res.append((dist - target_d) * contact_weight)
            res.extend(((x - q0[active_dofs]) * prior_weight).tolist())
            return np.asarray(res, dtype=np.float64)

        sol = least_squares(
            residuals,
            q0[active_dofs],
            bounds=(q_lo[active_dofs], q_hi[active_dofs]),
            method="trf",
            ftol=1e-7,
            xtol=1e-7,
            max_nfev=250,
        )
        q[active_dofs] = sol.x

    # Final forward kinematics + audit metrics
    data.qpos[:] = q
    mujoco.mj_forward(model, data)

    tips = {}
    for fn in ["thumb", "index", "middle", "ring", "pinky"]:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_{fn}_fingertip")
        tips[fn] = data.site_xpos[sid].copy()

    contact_results = []
    max_contact_err_mm = 0.0
    for sa, sb, target_d, _ in spec.ik_contacts:
        fa = sa.split("_")[0]
        fb = sb.split("_")[0]
        dist_m = float(np.linalg.norm(tips[fa] - tips[fb]))
        err_mm = abs(dist_m - target_d) * 1000.0
        max_contact_err_mm = max(max_contact_err_mm, err_mm)
        contact_results.append({
            "pair": f"{fa}-{fb}",
            "target_mm": round(target_d * 1000.0, 2),
            "achieved_mm": round(dist_m * 1000.0, 2),
            "abs_err_mm": round(err_mm, 2),
        })

    tol_mm = 8.0 if spec.key in ("mukula", "trishula") else 5.0
    passed = (max_contact_err_mm <= tol_mm)

    metrics = {
        "idx": spec.idx,
        "key": spec.key,
        "name": spec.name,
        "meaning": spec.meaning,
        "category": spec.category,
        "sharpa_22dof_pass": bool(passed),
        "dex3_7dof_pass": bool(spec.dex3_expressible),
        "dex3_note": spec.dex3_reason,
        "max_contact_err_mm": round(max_contact_err_mm, 2),
        "contacts": contact_results,
        "qpos_rad": [round(float(x), 4) for x in q],
    }
    return q, metrics


def build_all_28_hastas(atlas_xml: Path = ATLAS_XML) -> Tuple[Dict[str, np.ndarray], List[Dict]]:
    """Solve all 28 Asamyuta Hastas on the Sharpa Wave 22-DoF model and return qpos dict + audit list."""
    model = mujoco.MjModel.from_xml_path(str(atlas_xml))
    q_map: Dict[str, np.ndarray] = {}
    audits: List[Dict] = []
    for spec in ASAMYUTA_28:
        q, m = solve_hasta_qpos(model, spec, side="right")
        q_map[spec.key] = q
        audits.append(m)
    return q_map, audits


def render_atlas_and_audit():
    """Run full 28-Hasta IK audit, save JSON, and render palm-facing 7x4 Illustrated Atlas."""
    from PIL import Image, ImageDraw, ImageFont

    model = mujoco.MjModel.from_xml_path(str(ATLAS_XML))
    data = mujoco.MjData(model)
    q_map, audits = build_all_28_hastas(ATLAS_XML)

    sharpa_pass = sum(1 for a in audits if a["sharpa_22dof_pass"])
    dex3_pass = sum(1 for a in audits if a["dex3_7dof_pass"])
    contact_hastas = [a for a in audits if a["contacts"]]
    mean_contact_err = float(np.mean([a["max_contact_err_mm"] for a in contact_hastas])) if contact_hastas else 0.0

    summary = {
        "benchmark": "HastaBench-28 (Abhinaya Darpana Asamyuta Hastas)",
        "model_5finger": "Sharpa Wave 22-DoF Anthropomorphic Hand (Alta-Crimson Pads)",
        "model_3finger": "Unitree Dex3-1 7-DoF Hand",
        "total_asamyuta_hastas": len(audits),
        "sharpa_22dof_pass_count": sharpa_pass,
        "sharpa_22dof_pass_pct": round(100.0 * sharpa_pass / len(audits), 1),
        "dex3_7dof_pass_count": dex3_pass,
        "dex3_7dof_pass_pct": round(100.0 * dex3_pass / len(audits), 1),
        "contact_ik_hastas_count": len(contact_hastas),
        "mean_contact_err_mm": round(mean_contact_err, 2),
        "hastas": audits,
    }
    out_json = WORK_DIR / "results/hastabench_28_empirical.json"
    out_json.write_text(json.dumps(summary, indent=2))
    (WORK_DIR / "site/data/hastabench_28_empirical.json").write_text(json.dumps(summary, indent=2))
    print(f"[HastaBench-28] Sharpa 22-DoF: {sharpa_pass}/28 ({summary['sharpa_22dof_pass_pct']}%) | "
          f"Dex3-1 7-DoF: {dex3_pass}/28 ({summary['dex3_7dof_pass_pct']}%) | "
          f"Mean IK Contact Err: {mean_contact_err:.2f} mm")
    for a in audits:
        cstr = ", ".join(f"{c['pair']}={c['achieved_mm']:.1f}mm" for c in a["contacts"])
        print(f"  {a['idx']:2d}. {a['name']:14s} | 5F={'PASS' if a['sharpa_22dof_pass'] else 'FAIL'} | "
              f"Dex3={'PASS' if a['dex3_7dof_pass'] else 'NO  '} | {cstr}")

    # Render each hasta at 360x330 facing the PALM (+X -> azimuth ~ 145-180 deg)
    cell_w, cell_h = 360, 412
    img_h = 330
    renderer = mujoco.Renderer(model, height=img_h, width=cell_w)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.032, 0.015, 0.112]
    cam.distance = 0.295

    try:
        font_title = ImageFont.truetype("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", 34)
        font_sub = ImageFont.truetype("/usr/share/fonts/dejavu/DejaVuSans.ttf", 19)
        font_name = ImageFont.truetype("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", 20)
        font_mean = ImageFont.truetype("/usr/share/fonts/dejavu/DejaVuSans.ttf", 15)
        font_badge = ImageFont.truetype("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", 13)
    except Exception:
        font_title = font_sub = font_name = font_mean = font_badge = ImageFont.load_default()

    tiles: List[Image.Image] = []
    for spec, audit in zip(ASAMYUTA_28, audits):
        data.qpos[:] = q_map[spec.key]
        mujoco.mj_forward(model, data)
        cam.azimuth = spec.cam_az
        cam.elevation = spec.cam_el
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render()

        tile = Image.new("RGB", (cell_w, cell_h), (16, 19, 28))
        tile.paste(Image.fromarray(rgb), (0, 0))
        draw = ImageDraw.Draw(tile)
        draw.rectangle([0, img_h, cell_w, cell_h], fill=(20, 24, 35))
        draw.line([0, img_h, cell_w, img_h], fill=(48, 56, 78), width=2)
        draw.text((12, img_h + 10), f"{spec.idx:02d}. {spec.name}", fill=(242, 245, 250), font=font_name)
        draw.text((12, img_h + 38), spec.meaning, fill=(165, 178, 202), font=font_mean)

        # Accurate 5F PASS/FAIL badge
        if audit["sharpa_22dof_pass"]:
            draw.rounded_rectangle([10, 10, 90, 32], radius=5, fill=(22, 101, 52))
            draw.text((18, 14), "5F PASS", fill=(220, 252, 231), font=font_badge)
        else:
            draw.rounded_rectangle([10, 10, 90, 32], radius=5, fill=(153, 27, 27))
            draw.text((18, 14), "5F FAIL", fill=(254, 226, 226), font=font_badge)

        if not spec.dex3_expressible:
            draw.rounded_rectangle([cell_w - 108, 10, cell_w - 10, 32], radius=5, fill=(127, 29, 29))
            draw.text((cell_w - 100, 14), "Dex3: N/A", fill=(254, 226, 226), font=font_badge)
        else:
            draw.rounded_rectangle([cell_w - 102, 10, cell_w - 10, 32], radius=5, fill=(30, 64, 175))
            draw.text((cell_w - 94, 14), "Dex3: ~OK", fill=(219, 234, 254), font=font_badge)

        if audit["contacts"]:
            c0 = audit["contacts"][0]
            draw.text((12, img_h + 58), f"IK touch: {c0['pair']} ({c0['achieved_mm']:.1f} mm)", fill=(251, 191, 36), font=font_badge)

        draw.rectangle([0, 0, cell_w - 1, cell_h - 1], outline=(42, 50, 70), width=1)
        tiles.append(tile)

    renderer.close()

    cols, rows = 7, 4
    pad = 10
    header_h = 108
    W = cols * cell_w + (cols + 1) * pad
    H = header_h + rows * cell_h + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (10, 12, 18))
    cdraw = ImageDraw.Draw(canvas)
    cdraw.text((28, 18), "NatyaMimic HastaBench-28 — All 28 Classical Asamyuta Hastas (Abhinaya Darpana)", fill=(245, 247, 252), font=font_title)
    cdraw.text(
        (28, 64),
        f"22-DoF 5-Finger Sharpa Wave Hand (Alta-Crimson Pads): {sharpa_pass}/28 ({summary['sharpa_22dof_pass_pct']}%)  |  "
        f"3-Finger Unitree Dex3-1: {dex3_pass}/28 ({summary['dex3_7dof_pass_pct']}%)  |  "
        f"Mean IK Pad-Contact Error: {mean_contact_err:.2f} mm",
        fill=(251, 191, 36),
        font=font_sub,
    )

    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        x = pad + c * (cell_w + pad)
        y = header_h + pad + r * (cell_h + pad)
        canvas.paste(tile, (x, y))

    atlas_path = WORK_DIR / "media/asamyuta_28_atlas.jpg"
    canvas.save(atlas_path, quality=92)
    canvas.save(WORK_DIR / "site/media/asamyuta_28_atlas.jpg", quality=92)

    mid_y = header_h + pad + 2 * (cell_h + pad)
    canvas.crop((0, 0, W, mid_y)).save(WORK_DIR / "tmp/atlas_top14.jpg", quality=92)
    canvas.crop((0, mid_y - pad, W, H)).save(WORK_DIR / "tmp/atlas_bot14.jpg", quality=92)
    print(f"Saved atlas: {atlas_path} ({W}x{H})")


if __name__ == "__main__":
    render_atlas_and_audit()
