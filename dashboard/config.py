import os

# PATH MODEL
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PERSON_MODEL_WEIGHTS = os.path.join(BASE_DIR, "models", "yolov8s.pt")
PPE_MODEL_WEIGHTS = os.path.join(BASE_DIR, "models", "best.pt")

# THRESHOLD DETEKSI
PERSON_CONF_THRESHOLD = 0.2
COCO_PERSON_CLASS_ID = 0

# THRESHOLD PPE
PPE_CONF_THRESHOLD_PER_CLASS = {
    "Hardhat": 0.2,
    "Goggles": 0.3,
    "Gloves": 0.3,
    "Mask": 0.05,
    "Safety Vest": 0.01,
}
DEFAULT_PPE_CONF_THRESHOLD = 0.25

MIN_PREDICT_CONF = min(PPE_CONF_THRESHOLD_PER_CLASS.values())

# LOGIC MATCHING PPE -> PERSON
HEAD_REGION_CLASSES = {"Hardhat", "Goggles", "Mask"}
HEAD_EXPAND_RATIO = 0.25

REQUIRED_PPE_ITEMS = ["Hardhat", "Goggles", "Gloves", "Mask", "Safety Vest"]

TEMP_DIR = os.path.join(BASE_DIR, "dashboard", "temp")
os.makedirs(TEMP_DIR, exist_ok=True)

VIDEO_FRAME_SKIP = 3