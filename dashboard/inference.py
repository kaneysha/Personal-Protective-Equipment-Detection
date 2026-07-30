from dataclasses import dataclass, field

import cv2

from config import (
    COCO_PERSON_CLASS_ID,
    HEAD_EXPAND_RATIO,
    HEAD_REGION_CLASSES,
    MIN_PREDICT_CONF,
    PERSON_CONF_THRESHOLD,
    PPE_CONF_THRESHOLD_PER_CLASS,
    DEFAULT_PPE_CONF_THRESHOLD,
    REQUIRED_PPE_ITEMS,
)

# DATA CLASSES
@dataclass
class Detection:
    cls_name: str
    conf: float
    box: tuple  # (x1, y1, x2, y2)


@dataclass
class Person:
    person_id: int
    box: tuple
    ppe_items: list = field(default_factory=list)
    missing_items: list = field(default_factory=list)

    @property
    def is_compliant(self):
        return len(self.missing_items) == 0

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

# DETEKSI
def run_person_detection(model, image_path):
    results = model.predict(
        image_path,
        conf=PERSON_CONF_THRESHOLD,
        classes=[COCO_PERSON_CLASS_ID],
        verbose=False,
    )
    persons = []
    for i, box in enumerate(results[0].boxes):
        xyxy = tuple(box.xyxy[0].tolist())
        persons.append(Person(person_id=i, box=xyxy))
    return persons


def run_ppe_detection(model, image_path):
    results = model.predict(image_path, conf=MIN_PREDICT_CONF, verbose=False)
    names = results[0].names
    detections = []

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        cls_name = names[cls_id]
        conf = float(box.conf[0])

        threshold = PPE_CONF_THRESHOLD_PER_CLASS.get(cls_name, DEFAULT_PPE_CONF_THRESHOLD)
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

# MATCHING PPE -> PERSON
def match_ppe_to_persons(persons, ppe_detections):
    unassigned = []

    for det in ppe_detections:
        cx, cy = box_center(det.box)
        candidates = []

        for person in persons:
            ref_box = person.box
            if det.cls_name in HEAD_REGION_CLASSES:
                ref_box = expand_box_up(ref_box, HEAD_EXPAND_RATIO)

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


def infer_missing_ppe(persons, required_items=REQUIRED_PPE_ITEMS):
    for person in persons:
        detected_classes = {det.cls_name for det in person.ppe_items}
        person.missing_items = [item for item in required_items if item not in detected_classes]
    return persons

# COMPLIANCE SUMMARY (buat dashboard)
def summarize_dashboard_metrics(persons):
    total_workers = len(persons)
    compliant = sum(1 for p in persons if p.is_compliant)
    violations = total_workers - compliant

    missing_counter = {}
    for p in persons:
        for item in p.missing_items:
            missing_counter[item] = missing_counter.get(item, 0) + 1

    compliance_rate = (compliant / total_workers * 100) if total_workers > 0 else 0

    return {
        "total_workers": total_workers,
        "compliant_workers": compliant,
        "violations": violations,
        "missing_items_breakdown": missing_counter,
        "compliance_rate_pct": round(compliance_rate, 1),
    }

# VISUALISASI
def draw_visualization(image_path, persons, unassigned_ppe, output_path):
    img = cv2.imread(image_path)

    for person in persons:
        x1, y1, x2, y2 = map(int, person.box)
        box_color = (0, 0, 255) if not person.is_compliant else (255, 0, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 2)

        label = f"Person {person.person_id}"
        if not person.is_compliant:
            label += " - VIOLATION"
        cv2.putText(
            img, label, (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2,
        )

        for det in person.ppe_items:
            color = (0, 200, 0)
            dx1, dy1, dx2, dy2 = map(int, det.box)
            cv2.rectangle(img, (dx1, dy1), (dx2, dy2), color, 2)
            cv2.putText(
                img, f"{det.cls_name} {det.conf:.2f}", (dx1, max(dy1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
            )

        if person.missing_items:
            missing_text = "Missing: " + ", ".join(person.missing_items)
            cv2.putText(
                img, missing_text, (x1, min(y2 + 20, img.shape[0] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2,
            )

    for det in unassigned_ppe:
        dx1, dy1, dx2, dy2 = map(int, det.box)
        cv2.rectangle(img, (dx1, dy1), (dx2, dy2), (0, 255, 255), 2)
        cv2.putText(
            img, f"{det.cls_name} (unassigned)", (dx1, max(dy1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
        )

    cv2.imwrite(output_path, img)
    return img

# PIPELINE UTAMA
def process_image(image_path, person_model, ppe_model, output_path=None):
    persons = run_person_detection(person_model, image_path)
    ppe_detections = run_ppe_detection(ppe_model, image_path)
    persons, unassigned = match_ppe_to_persons(persons, ppe_detections)
    persons = infer_missing_ppe(persons)

    global_counts = summarize_global_counts(ppe_detections)
    metrics = summarize_dashboard_metrics(persons)

    if output_path:
        draw_visualization(image_path, persons, unassigned, output_path)

    return {
        "persons": persons,
        "unassigned": unassigned,
        "global_counts": global_counts,
        "metrics": metrics,
    }