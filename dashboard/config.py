import os

# PATH MODEL
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "..", "models")

PERSON_MODEL_PATH = os.path.join(MODELS_DIR, "yolov8s.pt")
PPE_MODEL_PATH = os.path.join(MODELS_DIR, "best.pt")

# KELAS & THRESHOLD
COCO_PERSON_CLASS_ID = 0
PERSON_CONF_THRESHOLD = 0.2

PPE_CONF_THRESHOLD = {
    "Hardhat": 0.2,
    "Goggles": 0.3,
    "Gloves": 0.3,
    "Mask": 0.05,
    "Safety Vest": 0.01,
}

HEAD_REGION_CLASSES = {"Hardhat", "Goggles", "Mask"}
HEAD_EXPAND_RATIO = 0.25

REQUIRED_PPE_ITEMS = ["Hardhat", "Goggles", "Gloves", "Mask", "Safety Vest"]

COLOR_PERSON_OK = (255, 0, 0)
COLOR_PERSON_VIOLATION = (0, 0, 255)
COLOR_PPE_ITEM = (0, 200, 0)
COLOR_UNASSIGNED = (0, 255, 255)

UI_COLOR_WORN = "#1e7e34"
UI_COLOR_WORN_BG = "#d4edda"
UI_COLOR_MISSING = "#a71d2a"
UI_COLOR_MISSING_BG = "#f8d7da"

SHOW_MISSING_LABEL_ON_IMAGE = False

# VIDEO PROCESSING
VIDEO_FRAME_SKIP = 3
VIDEO_OUTPUT_CODEC = "mp4v"
MAX_VIDEO_FRAMES_FOR_STATS = 300

# OUTPUT
TMP_DIR = os.path.join(BASE_DIR, "tmp")
os.makedirs(TMP_DIR, exist_ok=True)