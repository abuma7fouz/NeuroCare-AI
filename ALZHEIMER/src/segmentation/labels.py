"""
Verified UNesT 133-label mapping for wholeBrainSeg_Large_UNEST_segmentation.

SOURCE: Official MONAI bundle metadata.json, channel_def section.
PROTOCOL: BrainCOLOR (Neuromorphometrics)

DO NOT MODIFY label IDs without re-verifying against the official model metadata.
"""

# ============================================================
# COMPLETE VERIFIED LABEL MAP — 133 classes (0 = background)
# Source: weights/wholeBrainSeg_Large_UNEST_segmentation/configs/metadata.json
# ============================================================

LABEL_MAP = {
    0: "background",
    1: "3rd-Ventricle",
    2: "4th-Ventricle",
    3: "Right-Accumbens-Area",
    4: "Left-Accumbens-Area",
    5: "Right-Amygdala",
    6: "Left-Amygdala",
    7: "Brain-Stem",
    8: "Right-Caudate",
    9: "Left-Caudate",
    10: "Right-Cerebellum-Exterior",
    11: "Left-Cerebellum-Exterior",
    12: "Right-Cerebellum-White-Matter",
    13: "Left-Cerebellum-White-Matter",
    14: "Right-Cerebral-White-Matter",
    15: "Left-Cerebral-White-Matter",
    16: "Right-Hippocampus",
    17: "Left-Hippocampus",
    18: "Right-Inf-Lat-Vent",
    19: "Left-Inf-Lat-Vent",
    20: "Right-Lateral-Ventricle",
    21: "Left-Lateral-Ventricle",
    22: "Right-Pallidum",
    23: "Left-Pallidum",
    24: "Right-Putamen",
    25: "Left-Putamen",
    26: "Right-Thalamus-Proper",
    27: "Left-Thalamus-Proper",
    28: "Right-Ventral-DC",
    29: "Left-Ventral-DC",
    30: "Cerebellar-Vermal-Lobules-I-V",
    31: "Cerebellar-Vermal-Lobules-VI-VII",
    32: "Cerebellar-Vermal-Lobules-VIII-X",
    33: "Left-Basal-Forebrain",
    34: "Right-Basal-Forebrain",
    35: "Right-ACgG--anterior-cingulate-gyrus",
    36: "Left-ACgG--anterior-cingulate-gyrus",
    37: "Right-AIns--anterior-insula",
    38: "Left-AIns--anterior-insula",
    39: "Right-AOrG--anterior-orbital-gyrus",
    40: "Left-AOrG--anterior-orbital-gyrus",
    41: "Right-AnG---angular-gyrus",
    42: "Left-AnG---angular-gyrus",
    43: "Right-Calc--calcarine-cortex",
    44: "Left-Calc--calcarine-cortex",
    45: "Right-CO----central-operculum",
    46: "Left-CO----central-operculum",
    47: "Right-Cun---cuneus",
    48: "Left-Cun---cuneus",
    49: "Right-Ent---entorhinal-area",
    50: "Left-Ent---entorhinal-area",
    51: "Right-FO----frontal-operculum",
    52: "Left-FO----frontal-operculum",
    53: "Right-FRP---frontal-pole",
    54: "Left-FRP---frontal-pole",
    55: "Right-FuG---fusiform-gyrus",
    56: "Left-FuG---fusiform-gyrus",
    57: "Right-GRe---gyrus-rectus",
    58: "Left-GRe---gyrus-rectus",
    59: "Right-IOG---inferior-occipital-gyrus",
    60: "Left-IOG---inferior-occipital-gyrus",
    61: "Right-ITG---inferior-temporal-gyrus",
    62: "Left-ITG---inferior-temporal-gyrus",
    63: "Right-LiG---lingual-gyrus",
    64: "Left-LiG---lingual-gyrus",
    65: "Right-LOrG--lateral-orbital-gyrus",
    66: "Left-LOrG--lateral-orbital-gyrus",
    67: "Right-MCgG--middle-cingulate-gyrus",
    68: "Left-MCgG--middle-cingulate-gyrus",
    69: "Right-MFC---medial-frontal-cortex",
    70: "Left-MFC---medial-frontal-cortex",
    71: "Right-MFG---middle-frontal-gyrus",
    72: "Left-MFG---middle-frontal-gyrus",
    73: "Right-MOG---middle-occipital-gyrus",
    74: "Left-MOG---middle-occipital-gyrus",
    75: "Right-MOrG--medial-orbital-gyrus",
    76: "Left-MOrG--medial-orbital-gyrus",
    77: "Right-MPoG--postcentral-gyrus",
    78: "Left-MPoG--postcentral-gyrus",
    79: "Right-MPrG--precentral-gyrus",
    80: "Left-MPrG--precentral-gyrus",
    81: "Right-MSFG--superior-frontal-gyrus",
    82: "Left-MSFG--superior-frontal-gyrus",
    83: "Right-MTG---middle-temporal-gyrus",
    84: "Left-MTG---middle-temporal-gyrus",
    85: "Right-OCP---occipital-pole",
    86: "Left-OCP---occipital-pole",
    87: "Right-OFuG--occipital-fusiform-gyrus",
    88: "Left-OFuG--occipital-fusiform-gyrus",
    89: "Right-OpIFG-opercular-part-of-the-IFG",
    90: "Left-OpIFG-opercular-part-of-the-IFG",
    91: "Right-OrIFG-orbital-part-of-the-IFG",
    92: "Left-OrIFG-orbital-part-of-the-IFG",
    93: "Right-PCgG--posterior-cingulate-gyrus",
    94: "Left-PCgG--posterior-cingulate-gyrus",
    95: "Right-PCu---precuneus",
    96: "Left-PCu---precuneus",
    97: "Right-PHG---parahippocampal-gyrus",
    98: "Left-PHG---parahippocampal-gyrus",
    99: "Right-PIns--posterior-insula",
    100: "Left-PIns--posterior-insula",
    101: "Right-PO----parietal-operculum",
    102: "Left-PO----parietal-operculum",
    103: "Right-PoG---postcentral-gyrus",
    104: "Left-PoG---postcentral-gyrus",
    105: "Right-POrG--posterior-orbital-gyrus",
    106: "Left-POrG--posterior-orbital-gyrus",
    107: "Right-PP----planum-polare",
    108: "Left-PP----planum-polare",
    109: "Right-PrG---precentral-gyrus",
    110: "Left-PrG---precentral-gyrus",
    111: "Right-PT----planum-temporale",
    112: "Left-PT----planum-temporale",
    113: "Right-SCA---subcallosal-area",
    114: "Left-SCA---subcallosal-area",
    115: "Right-SFG---superior-frontal-gyrus",
    116: "Left-SFG---superior-frontal-gyrus",
    117: "Right-SMC---supplementary-motor-cortex",
    118: "Left-SMC---supplementary-motor-cortex",
    119: "Right-SMG---supramarginal-gyrus",
    120: "Left-SMG---supramarginal-gyrus",
    121: "Right-SOG---superior-occipital-gyrus",
    122: "Left-SOG---superior-occipital-gyrus",
    123: "Right-SPL---superior-parietal-lobule",
    124: "Left-SPL---superior-parietal-lobule",
    125: "Right-STG---superior-temporal-gyrus",
    126: "Left-STG---superior-temporal-gyrus",
    127: "Right-TMP---temporal-pole",
    128: "Left-TMP---temporal-pole",
    129: "Right-TrIFG-triangular-part-of-the-IFG",
    130: "Left-TrIFG-triangular-part-of-the-IFG",
    131: "Right-TTG---transverse-temporal-gyrus",
    132: "Left-TTG---transverse-temporal-gyrus",
}

NUM_LABELS = 133  # Including background

# Reverse lookup: name → ID
LABEL_NAME_TO_ID = {v: k for k, v in LABEL_MAP.items()}

# ============================================================
# ALZHEIMER-RELEVANT ROI DEFINITIONS
# All IDs verified from LABEL_MAP above
# ============================================================

# --- PRIMARY ROIs ---

HIPPOCAMPUS_LABELS = {
    "right": 16,  # Right-Hippocampus
    "left": 17,   # Left-Hippocampus
}

# Ventricular system — explicit composition
# Includes: 3rd ventricle, 4th ventricle, lateral ventricles, inferior lateral ventricles
VENTRICLE_LABELS = {
    "3rd_ventricle": 1,
    "4th_ventricle": 2,
    "right_inf_lat_vent": 18,
    "left_inf_lat_vent": 19,
    "right_lateral_ventricle": 20,
    "left_lateral_ventricle": 21,
}

# Whole-brain volume definition:
# All labeled brain tissue EXCLUDING background (0) and ventricular CSF.
# This is a documented composite — every label is explicitly listed.
# Rationale: we want brain parenchyma, not CSF-filled spaces.
VENTRICLE_LABEL_IDS = set(VENTRICLE_LABELS.values())  # {1, 2, 18, 19, 20, 21}
BACKGROUND_LABEL_ID = 0

WHOLE_BRAIN_LABEL_IDS = sorted([
    lid for lid in LABEL_MAP.keys()
    if lid != BACKGROUND_LABEL_ID and lid not in VENTRICLE_LABEL_IDS
])
# This includes all subcortical, cortical, white matter, cerebellum, brainstem
# structures (labels 3-17, 22-132) — i.e., brain tissue.

# --- SECONDARY ROIs ---

ENTORHINAL_LABELS = {
    "right": 49,  # Right-Ent---entorhinal-area
    "left": 50,   # Left-Ent---entorhinal-area
}

PARAHIPPOCAMPAL_LABELS = {
    "right": 97,  # Right-PHG---parahippocampal-gyrus
    "left": 98,   # Left-PHG---parahippocampal-gyrus
}

PRECUNEUS_LABELS = {
    "right": 95,  # Right-PCu---precuneus
    "left": 96,   # Left-PCu---precuneus
}

AMYGDALA_LABELS = {
    "right": 5,   # Right-Amygdala
    "left": 6,    # Left-Amygdala
}

# Temporal lobe structures
SUPERIOR_TEMPORAL_LABELS = {
    "right": 125,  # Right-STG---superior-temporal-gyrus
    "left": 126,   # Left-STG---superior-temporal-gyrus
}

MIDDLE_TEMPORAL_LABELS = {
    "right": 83,   # Right-MTG---middle-temporal-gyrus
    "left": 84,    # Left-MTG---middle-temporal-gyrus
}

INFERIOR_TEMPORAL_LABELS = {
    "right": 61,   # Right-ITG---inferior-temporal-gyrus
    "left": 62,    # Left-ITG---inferior-temporal-gyrus
}

TEMPORAL_POLE_LABELS = {
    "right": 127,  # Right-TMP---temporal-pole
    "left": 128,   # Left-TMP---temporal-pole
}

# ============================================================
# Grouped ROI definitions for iteration
# ============================================================

PRIMARY_ROIS = {
    "Hippocampus": HIPPOCAMPUS_LABELS,
    "Ventricles": VENTRICLE_LABELS,
}

SECONDARY_ROIS = {
    "Entorhinal Cortex": ENTORHINAL_LABELS,
    "Parahippocampal Gyrus": PARAHIPPOCAMPAL_LABELS,
    "Precuneus": PRECUNEUS_LABELS,
    "Amygdala": AMYGDALA_LABELS,
    "Superior Temporal Gyrus": SUPERIOR_TEMPORAL_LABELS,
    "Middle Temporal Gyrus": MIDDLE_TEMPORAL_LABELS,
    "Inferior Temporal Gyrus": INFERIOR_TEMPORAL_LABELS,
    "Temporal Pole": TEMPORAL_POLE_LABELS,
}

ALL_ROIS = {**PRIMARY_ROIS, **SECONDARY_ROIS}

# ============================================================
# Color map for segmentation visualization (subset for key ROIs)
# ============================================================

ROI_COLORS = {
    16: (255, 0, 0),      # Right-Hippocampus — red
    17: (255, 80, 80),    # Left-Hippocampus — light red
    20: (0, 0, 255),      # Right-Lateral-Ventricle — blue
    21: (80, 80, 255),    # Left-Lateral-Ventricle — light blue
    1: (0, 100, 255),     # 3rd-Ventricle — medium blue
    2: (0, 60, 200),      # 4th-Ventricle — dark blue
    49: (255, 165, 0),    # Right-Ent — orange
    50: (255, 200, 80),   # Left-Ent — light orange
    97: (0, 200, 0),      # Right-PHG — green
    98: (80, 255, 80),    # Left-PHG — light green
    95: (200, 0, 200),    # Right-PCu — purple
    96: (230, 80, 230),   # Left-PCu — light purple
}


def get_label_name(label_id: int) -> str:
    """Return the verified anatomical name for a label ID."""
    return LABEL_MAP.get(label_id, f"Unknown-{label_id}")


def get_bilateral_ids(roi_dict: dict) -> list:
    """Return all label IDs from a bilateral ROI definition."""
    return list(roi_dict.values())


def validate_label_map():
    """Verify internal consistency of the label map."""
    assert len(LABEL_MAP) == NUM_LABELS, (
        f"Label map has {len(LABEL_MAP)} entries, expected {NUM_LABELS}"
    )
    assert LABEL_MAP[0] == "background"
    assert LABEL_MAP[16] == "Right-Hippocampus"
    assert LABEL_MAP[17] == "Left-Hippocampus"
    assert LABEL_MAP[20] == "Right-Lateral-Ventricle"
    assert LABEL_MAP[21] == "Left-Lateral-Ventricle"
    assert LABEL_MAP[49] == "Right-Ent---entorhinal-area"
    assert LABEL_MAP[132] == "Left-TTG---transverse-temporal-gyrus"
    return True
