from dataclasses import dataclass, field
import cv2
import config

# DATA STRUCTURES
@dataclass
class Detection:
    cls_name: str
    conf: float
    box: tuple

@dataclass
class Person:
    person_id: int
    box: tuple
    ppe_items: list = field(default_factory=list)
    missing_items: list = field(default_factory=list)

    @property
    def is_compliant(self):
        return len(self.missing_items) == 0

    @property
    def detected_classes(self):
        return {det.cls_name for det in self.ppe_items}

# GEOMETRY HELPERS
def expand_box_up(box, ratio):
    x1, y1, x2, y2 = box
    h = y2 - y1
    return (x1, max(0, y1 - h * ratio), x2, y2)


def box_center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def point_in_box(px, py, box):
    x1, y1, x2, y2 = box
    return x1 <= px <= x2 and y1 <= py <= y2

# MATCHING PPE -> PERSON
def match_ppe_to_persons(persons, ppe_detections):
    unassigned = []

    for det in ppe_detections:
        cx, cy = box_center(det.box)
        candidates = []

        for person in persons:
            ref_box = person.box
            if det.cls_name in config.HEAD_REGION_CLASSES:
                ref_box = expand_box_up(ref_box, config.HEAD_EXPAND_RATIO)

            if point_in_box(cx, cy, ref_box):
                area = (ref_box[2] - ref_box[0]) * (ref_box[3] - ref_box[1])
                candidates.append((area, person))

        if candidates:
            candidates.sort(key=lambda c: c[0])
            best_person = candidates[0][1]
            best_person.ppe_items.append(det)
        else:
            unassigned.append(det)

    return persons, unassigned


def infer_missing_ppe(persons, required_items=None):
    required_items = required_items or config.REQUIRED_PPE_ITEMS
    for person in persons:
        detected_classes = person.detected_classes
        person.missing_items = [item for item in required_items if item not in detected_classes]
    return persons

# DETECTION RUNNERS
def run_person_detection(model, image):
    results = model.predict(image, conf=config.PERSON_CONF_THRESHOLD,
                             classes=[config.COCO_PERSON_CLASS_ID], verbose=False)
    persons = []
    for i, box in enumerate(results[0].boxes):
        xyxy = tuple(box.xyxy[0].tolist())
        persons.append(Person(person_id=i, box=xyxy))
    return persons


def run_ppe_detection(model, image):
    min_conf = min(config.PPE_CONF_THRESHOLD.values())
    results = model.predict(image, conf=min_conf, verbose=False)
    names = results[0].names
    detections = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        cls_name = names[cls_id]
        conf = float(box.conf[0])

        threshold = config.PPE_CONF_THRESHOLD.get(cls_name, 0.25)
        if conf < threshold:
            continue

        xyxy = tuple(box.xyxy[0].tolist())
        detections.append(Detection(cls_name=cls_name, conf=conf, box=xyxy))
    return detections


def summarize_global_counts(ppe_detections):
    counts = {}
    for det in ppe_detections:
        counts[det.cls_name] = counts.get(det.cls_name, 0) + 1
    return counts

# VISUALIZATION
def draw_visualization_on_frame(img, persons, unassigned_ppe):
    for person in persons:
        x1, y1, x2, y2 = map(int, person.box)
        box_color = config.COLOR_PERSON_VIOLATION if not person.is_compliant else config.COLOR_PERSON_OK
        cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 2)

        label = f"Person {person.person_id}"
        cv2.putText(img, label, (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

        for det in person.ppe_items:
            color = config.COLOR_PPE_ITEM
            dx1, dy1, dx2, dy2 = map(int, det.box)
            cv2.rectangle(img, (dx1, dy1), (dx2, dy2), color, 2)
            cv2.putText(img, f"{det.cls_name} {det.conf:.2f}", (dx1, max(dy1 - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        if person.missing_items and config.SHOW_MISSING_LABEL_ON_IMAGE:
            missing_text = "Missing: " + ", ".join(person.missing_items)
            cv2.putText(img, missing_text, (x1, min(y2 + 20, img.shape[0] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, config.COLOR_PERSON_VIOLATION, 2)

    for det in unassigned_ppe:
        dx1, dy1, dx2, dy2 = map(int, det.box)
        cv2.rectangle(img, (dx1, dy1), (dx2, dy2), config.COLOR_UNASSIGNED, 2)
        cv2.putText(img, f"{det.cls_name} (unassigned)", (dx1, max(dy1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.COLOR_UNASSIGNED, 1)

    return img

# ANALYTICS
def build_person_table_rows(persons, required_items=None):
    required_items = required_items or config.REQUIRED_PPE_ITEMS
    rows = []
    for person in persons:
        detected = person.detected_classes
        row = {"Person_ID": f"P{person.person_id + 1}"}
        worn_count = 0
        for item in required_items:
            present = item in detected
            row[item] = 1 if present else 0
            worn_count += int(present)
        row["Total_APD"] = worn_count
        row["Compliance"] = round(worn_count / len(required_items) * 100, 1)
        rows.append(row)
    return rows


def compute_summary(persons, required_items=None):
    required_items = required_items or config.REQUIRED_PPE_ITEMS
    total_persons = len(persons)
    fully_compliant = sum(1 for p in persons if p.is_compliant)
    violations = total_persons - fully_compliant

    if total_persons == 0:
        compliance_per_worker = 0.0
        compliance_per_item = 0.0
    else:
        compliance_per_worker = fully_compliant / total_persons * 100
        total_items_required = len(required_items) * total_persons
        total_items_worn = sum(len(p.detected_classes & set(required_items)) for p in persons)
        compliance_per_item = (total_items_worn / total_items_required * 100) if total_items_required else 0.0

    return {
        "total_persons": total_persons,
        "fully_compliant": fully_compliant,
        "violations": violations,
        "compliance_per_worker": round(compliance_per_worker, 1),
        "compliance_per_item": round(compliance_per_item, 1),
    }

# GAMBAR
def process_image(img, person_model, ppe_model, required_items=None):
    persons = run_person_detection(person_model, img)
    ppe_detections = run_ppe_detection(ppe_model, img)
    persons, unassigned = match_ppe_to_persons(persons, ppe_detections)
    persons = infer_missing_ppe(persons, required_items)

    annotated = draw_visualization_on_frame(img.copy(), persons, unassigned)
    summary = compute_summary(persons, required_items)
    table_rows = build_person_table_rows(persons, required_items)

    return annotated, persons, unassigned, summary, table_rows


def process_image_path(image_path, person_model, ppe_model, required_items=None):
    img = cv2.imread(image_path)
    return process_image(img, person_model, ppe_model, required_items)


# VIDEO
def process_video(video_path, person_model, ppe_model, output_path,
                   frame_skip=None, max_frames=None, progress_callback=None):
    """
    Memproses video: inference dijalankan tiap `frame_skip` frame (untuk performa),
    frame di antaranya memakai anotasi terakhir yang diketahui supaya video tetap mulus.

    Return: dict berisi:
      - output_path
      - frame_stats: list of {frame_idx, timestamp_sec, summary, table_rows}
    """
    frame_skip = frame_skip or config.VIDEO_FRAME_SKIP
    max_frames = max_frames or config.MAX_VIDEO_FRAMES_FOR_STATS

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    fourcc = cv2.VideoWriter_fourcc(*config.VIDEO_OUTPUT_CODEC)
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_stats = []
    last_persons, last_unassigned = [], []
    frame_idx = 0
    processed_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        should_process = (frame_idx % frame_skip == 0) and (processed_count < max_frames)

        if should_process:
            persons = run_person_detection(person_model, frame)
            ppe_detections = run_ppe_detection(ppe_model, frame)
            persons, unassigned = match_ppe_to_persons(persons, ppe_detections)
            persons = infer_missing_ppe(persons)

            last_persons, last_unassigned = persons, unassigned
            summary = compute_summary(persons)
            table_rows = build_person_table_rows(persons)
            frame_stats.append({
                "frame_idx": frame_idx,
                "timestamp_sec": round(frame_idx / fps, 2),
                "summary": summary,
                "table_rows": table_rows,
            })
            processed_count += 1

        annotated = draw_visualization_on_frame(frame.copy(), last_persons, last_unassigned)
        writer.write(annotated)

        if progress_callback and total_frames:
            progress_callback(min(frame_idx / total_frames, 1.0))

        frame_idx += 1

    cap.release()
    writer.release()

    return {"output_path": output_path, "frame_stats": frame_stats, "total_frames": frame_idx, "fps": fps}