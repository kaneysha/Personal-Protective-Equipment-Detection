import os
import tempfile
import time

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

import config
import inference

# PAGE CONFIG & STYLE
st.set_page_config(page_title="PPE Compliance Dashboard", layout="wide")

st.markdown("""
<style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    .metric-card {
        background: #12161c; border: 1px solid #262b33; border-radius: 10px;
        padding: 14px 16px; text-align: center;
    }
    .metric-value {font-size: 1.6rem; font-weight: 700; color: #fafafa;}
    .metric-label {font-size: 0.8rem; color: #9aa4b2; text-transform: uppercase; letter-spacing: .03em;}
    .legend-box {display: inline-block; width: 14px; height: 14px; border-radius: 3px; margin-right: 6px; vertical-align: middle;}
    .left-panel-frame {
        border: 1px solid #262b33; border-radius: 10px; padding: 10px;
        background: #0d1117; overflow: hidden;
        display: flex; align-items: center; justify-content: center;
    }
    .left-panel-frame img, .left-panel-frame video {
        max-height: 480px; max-width: 100%; width: auto; height: auto;
        object-fit: contain; display: block; margin: 0 auto; border-radius: 6px;
    }
    section[data-testid="stSidebar"] {display: none;}
</style>
""", unsafe_allow_html=True)

st.title("PPE Compliance Dashboard")

# MODEL LOADING
@st.cache_resource(show_spinner="Memuat model YOLO...")
def load_models():
    if not os.path.exists(config.PERSON_MODEL_PATH):
        raise FileNotFoundError(f"Model person tidak ditemukan di: {config.PERSON_MODEL_PATH}")
    if not os.path.exists(config.PPE_MODEL_PATH):
        raise FileNotFoundError(f"Model PPE tidak ditemukan di: {config.PPE_MODEL_PATH}")
    person_model = YOLO(config.PERSON_MODEL_PATH)
    ppe_model = YOLO(config.PPE_MODEL_PATH)
    return person_model, ppe_model

try:
    person_model, ppe_model = load_models()
except Exception as e:
    st.error(
        f"Gagal memuat model: {e}\n\n"
        f"Pastikan `models/yolov8s.pt` dan `models/best.pt` ada satu level di atas folder `dashboard/`."
    )
    st.stop()

# BAGIAN ATAS: PILIH INPUT
top_left, top_right = st.columns([1, 3])
with top_left:
    input_type = st.radio("Jenis input", ["Gambar", "Video"], horizontal=True)
with top_right:
    if input_type == "Gambar":
        uploaded_file = st.file_uploader(
            "Upload gambar", type=["jpg", "jpeg", "png", "bmp"], key="img_uploader"
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload video", type=["mp4", "mov", "avi", "mkv"], key="vid_uploader"
        )

st.divider()

# HELPER
def render_worker_table(table_rows):
    if not table_rows:
        st.info("Tidak ada pekerja terdeteksi.")
        return

    df = pd.DataFrame(table_rows)
    item_cols = [c for c in config.REQUIRED_PPE_ITEMS if c in df.columns]

    def color_cell(val):
        if val == 1:
            return f"background-color: {config.UI_COLOR_WORN_BG}; color: {config.UI_COLOR_WORN}; font-weight: 600; text-align:center;"
        elif val == 0:
            return f"background-color: {config.UI_COLOR_MISSING_BG}; color: {config.UI_COLOR_MISSING}; font-weight: 600; text-align:center;"
        return ""

    def fmt_val(v):
        if v == 1:
            return "✓"
        if v == 0:
            return "✗"
        return v

    styled = (
        df.style
        .applymap(color_cell, subset=item_cols)
        .format({c: fmt_val for c in item_cols})
        .format({"Compliance": "{:.0f}%"})
        .background_gradient(subset=["Compliance"], cmap="RdYlGn", vmin=0, vmax=100)
    )

    st.dataframe(styled, use_container_width=True, hide_index=True)

    # Legend
    st.markdown(
        f"""
        <div style="margin-top:6px; font-size:0.85rem; color:#9aa4b2;">
            <span class="legend-box" style="background:{config.UI_COLOR_WORN_BG}; border:1px solid {config.UI_COLOR_WORN};"></span> Dipakai (✓)
            &nbsp;&nbsp;&nbsp;
            <span class="legend-box" style="background:{config.UI_COLOR_MISSING_BG}; border:1px solid {config.UI_COLOR_MISSING};"></span> Tidak dipakai (✗)
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_summary_metrics(summary):
    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        (c1, "Pekerja Terdeteksi", summary["total_persons"]),
        (c2, "APD Lengkap", summary["fully_compliant"]),
        (c3, "Pelanggaran", summary["violations"]),
        (c4, "Compliance / Worker", f'{summary["compliance_per_worker"]:.0f}%'),
        (c5, "Compliance / Item", f'{summary["compliance_per_item"]:.0f}%'),
    ]
    for col, label, value in cards:
        with col:
            st.markdown(
                f"""<div class="metric-card">
                        <div class="metric-value">{value}</div>
                        <div class="metric-label">{label}</div>
                    </div>""",
                unsafe_allow_html=True,
            )

# LAYOUT UTAMA
left_col, right_col = st.columns([1, 1])

if uploaded_file is None:
    with left_col:
        st.markdown(
            '<div class="left-panel-frame" style="height:480px; display:flex; align-items:center; '
            'justify-content:center; color:#6b7280;">Upload gambar atau video di atas untuk memulai deteksi</div>',
            unsafe_allow_html=True,
        )
    with right_col:
        st.info("Analisis akan muncul di sini setelah media diproses.")

else:
    # MODE GAMBAR
    if input_type == "Gambar":
        file_bytes = uploaded_file.read()
        tmp_path = os.path.join(config.TMP_DIR, f"upload_{int(time.time())}_{uploaded_file.name}")
        with open(tmp_path, "wb") as f:
            f.write(file_bytes)

        with st.spinner("Menjalankan deteksi..."):
            annotated, persons, unassigned, summary, table_rows = inference.process_image_path(
                tmp_path, person_model, ppe_model
            )

        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        with left_col:
            st.markdown('<div class="left-panel-frame">', unsafe_allow_html=True)
            st.image(annotated_rgb, use_container_width=False, caption="Hasil Deteksi")
            st.markdown('</div>', unsafe_allow_html=True)

        with right_col:
            with st.container(border=True):
                st.subheader("Analisis Kepatuhan APD")
                render_summary_metrics(summary)
                st.markdown("#### Detail per Pekerja")
                render_worker_table(table_rows)
                if unassigned:
                    st.warning(f"{len(unassigned)} deteksi APD tidak berhasil dicocokkan ke pekerja manapun.")

    # MODE VIDEO
    else:
        in_tmp = os.path.join(config.TMP_DIR, f"upload_{int(time.time())}_{uploaded_file.name}")
        with open(in_tmp, "wb") as f:
            f.write(uploaded_file.read())

        out_tmp = os.path.join(config.TMP_DIR, f"output_{int(time.time())}.mp4")

        progress_bar = st.progress(0.0, text="Memproses video...")

        def _progress(p):
            progress_bar.progress(p, text=f"Memproses video... {int(p * 100)}%")

        with st.spinner("Menjalankan deteksi pada video (bisa memakan waktu)..."):
            result = inference.process_video(
                in_tmp, person_model, ppe_model, out_tmp, progress_callback=_progress
            )
        progress_bar.empty()

        frame_stats = result["frame_stats"]

        with left_col:
            st.markdown('<div class="left-panel-frame">', unsafe_allow_html=True)
            st.video(out_tmp)
            st.markdown('</div>', unsafe_allow_html=True)

        with right_col:
            with st.container(border=True):
                st.subheader("📊 Analisis Kepatuhan APD")

                if not frame_stats:
                    st.info("Tidak ada frame yang berhasil dianalisis.")
                else:
                    # Rata-rata metrik di seluruh frame yang dianalisis
                    avg_summary = {
                        "total_persons": round(sum(fs["summary"]["total_persons"] for fs in frame_stats) / len(frame_stats)),
                        "fully_compliant": round(sum(fs["summary"]["fully_compliant"] for fs in frame_stats) / len(frame_stats)),
                        "violations": round(sum(fs["summary"]["violations"] for fs in frame_stats) / len(frame_stats)),
                        "compliance_per_worker": sum(fs["summary"]["compliance_per_worker"] for fs in frame_stats) / len(frame_stats),
                        "compliance_per_item": sum(fs["summary"]["compliance_per_item"] for fs in frame_stats) / len(frame_stats),
                    }
                    st.caption(f"Rata-rata dari {len(frame_stats)} frame yang dianalisis (1 dari setiap {config.VIDEO_FRAME_SKIP} frame)")
                    render_summary_metrics(avg_summary)

                    st.markdown("#### Detail per Pekerja (pilih frame)")
                    frame_options = {f'{fs["timestamp_sec"]}s (frame {fs["frame_idx"]})': i for i, fs in enumerate(frame_stats)}
                    selected_label = st.selectbox("Frame", list(frame_options.keys()), index=len(frame_options) - 1)
                    selected_fs = frame_stats[frame_options[selected_label]]
                    render_worker_table(selected_fs["table_rows"])

        os.remove(in_tmp)