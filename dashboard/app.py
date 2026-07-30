import os
import time

import cv2
import streamlit as st
from ultralytics import YOLO

from config import (
    PERSON_MODEL_WEIGHTS,
    PPE_MODEL_WEIGHTS,
    TEMP_DIR,
    VIDEO_FRAME_SKIP,
)
from inference import (
    process_image,
    run_person_detection,
    run_ppe_detection,
    match_ppe_to_persons,
    infer_missing_ppe,
    summarize_dashboard_metrics,
    draw_visualization,
)

st.set_page_config(page_title="PPE Compliance Dashboard", layout="wide")
st.markdown("""
<style>
[data-testid="stImage"] img {
    max-height: 65vh;
    width: auto;
    object-fit: contain;
    display: block;
    margin: 0 auto;
}
</style>
""", unsafe_allow_html=True)

# LOAD MODEL
@st.cache_resource
def load_models():
    person_model = YOLO(PERSON_MODEL_WEIGHTS)
    ppe_model = YOLO(PPE_MODEL_WEIGHTS)
    return person_model, ppe_model

person_model, ppe_model = load_models()

# HELPER
def show_stats_panel(metrics, persons=None, unassigned=None):
    st.metric("Compliance Rate", f"{metrics.get('compliance_rate_pct', 0):.1f}%")

    c1, c2, c3 = st.columns(3)
    c1.metric("Pekerja Terdeteksi", metrics.get("total_workers", 0))
    c2.metric("APD Lengkap", metrics.get("compliant_workers", 0))
    c3.metric("Pelanggaran", metrics.get("violations", 0))

    if persons:
        st.markdown("**Detail per Pekerja**")

        for person in persons:
            if person.is_compliant:
                status = "Lengkap"
            else:
                status = "Kurang: " + ", ".join(person.missing_items)
            st.write(f"Person {person.person_id}: {status}")

    if unassigned:
        st.caption(
            f"Catatan: {len(unassigned)} deteksi PPE tidak berhasil dicocokkan ke person mana pun."
        )

# UI
st.title("PPE Compliance Dashboard")
mode = st.radio("Pilih jenis input", ["Gambar", "Video"], horizontal=True)
left_col, right_col = st.columns([2, 1])

# MODE: GAMBAR
if mode == "Gambar":
    uploaded_file = st.file_uploader("Upload gambar", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        input_path = os.path.join(TEMP_DIR, "input_image.jpg")
        with open(input_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        output_path = os.path.join(TEMP_DIR, "output_image.jpg")

        with st.spinner("Memproses gambar..."):
            result = process_image(input_path, person_model, ppe_model, output_path=output_path)

        with left_col:
            st.image(output_path, caption="Hasil Deteksi", use_container_width=True)

        with right_col:
            show_stats_panel(result["metrics"], persons=result["persons"], unassigned=result["unassigned"])
    else:
        with left_col:
            st.info("Upload gambar untuk mulai deteksi.")

# MODE: VIDEO
else:
    uploaded_video = st.file_uploader("Upload video", type=["mp4", "avi", "mov"])

    if uploaded_video:
        input_path = os.path.join(TEMP_DIR, "input_video.mp4")
        with open(input_path, "wb") as f:
            f.write(uploaded_video.getbuffer())

        output_path = os.path.join(TEMP_DIR, "output_video.mp4")
        process_clicked = st.button("Proses Video")

        if process_clicked:
            cap = cv2.VideoCapture(input_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

            with left_col:
                progress_bar = st.progress(0)
                status_text = st.empty()
                frame_placeholder = st.empty()

            frame_idx = 0
            last_annotated = None
            all_frame_metrics = []
            temp_frame_path = os.path.join(TEMP_DIR, "temp_frame.jpg")
            temp_frame_out_path = os.path.join(TEMP_DIR, "temp_frame_out.jpg")

            start_time = time.time()

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % VIDEO_FRAME_SKIP == 0:
                    cv2.imwrite(temp_frame_path, frame)

                    persons = run_person_detection(person_model, temp_frame_path)
                    ppe_detections = run_ppe_detection(ppe_model, temp_frame_path)
                    persons, unassigned = match_ppe_to_persons(persons, ppe_detections)
                    persons = infer_missing_ppe(persons)
                    metrics = summarize_dashboard_metrics(persons)
                    metrics["frame"] = frame_idx
                    all_frame_metrics.append(metrics)

                    draw_visualization(temp_frame_path, persons, unassigned, temp_frame_out_path)
                    last_annotated = cv2.imread(temp_frame_out_path)

                    frame_placeholder.image(
                        cv2.cvtColor(last_annotated, cv2.COLOR_BGR2RGB),
                        caption=f"Preview frame {frame_idx}",
                        use_container_width=True,
                    )

                out.write(last_annotated if last_annotated is not None else frame)

                frame_idx += 1
                if total_frames > 0:
                    progress_bar.progress(min(frame_idx / total_frames, 1.0))
                status_text.text(f"Memproses frame {frame_idx}/{total_frames}")

            cap.release()
            out.release()

            elapsed = time.time() - start_time

            with left_col:
                st.success(f"Selesai memproses video ({elapsed:.1f} detik)")
                st.video(output_path)

            with right_col:
                if all_frame_metrics:
                    avg_compliance_rate = sum(m["compliance_rate_pct"] for m in all_frame_metrics) / len(all_frame_metrics)
                    avg_workers = sum(m["total_workers"] for m in all_frame_metrics) / len(all_frame_metrics)
                    total_violations = sum(m["violations"] for m in all_frame_metrics)

                    agg_metrics = {
                        "total_workers": round(avg_workers, 1),
                        "compliant_workers": all_frame_metrics[-1]["compliant_workers"],
                        "violations": all_frame_metrics[-1]["violations"],
                        "missing_items_breakdown": all_frame_metrics[-1]["missing_items_breakdown"],
                        "compliance_rate_pct": round(avg_compliance_rate, 1),
                    }
                    st.markdown("**Ringkasan Rata-rata Sepanjang Video**")
                    show_stats_panel(agg_metrics, extra_metrics={"total_violations": total_violations})
        else:
            with left_col:
                st.info("Klik 'Proses Video' untuk mulai deteksi.")
    else:
        with left_col:
            st.info("Upload video untuk mulai deteksi.")