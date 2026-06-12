"""
app.py
Smart Campus Watch — Streamlit Dashboard

Run with:
    streamlit run dashboard/app.py
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import time

from src.detection import Detector
from src.tracker import CentroidTracker
from src.heatmap import CrowdHeatmap
from src.ppe_checker import PPEChecker
from src.alerts import AlertLogger
from src.utils import resize_frame, draw_text_panel


st.set_page_config(page_title="Smart Campus Watch", page_icon="🎥", layout="wide")

st.title("🎥 Smart Campus Watch")
st.caption("Real-Time Multi-Object Safety & Activity Monitoring System")

# ---------------- Sidebar Controls ----------------
st.sidebar.header("⚙️ Configuration")

source_type = st.sidebar.radio("Video Source", ["Webcam", "Upload Video"])
weights_path = st.sidebar.text_input("Model Weights Path", value="models/best.pt")
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 0.9, 0.4, 0.05)

enable_heatmap = st.sidebar.checkbox("🔥 Crowd Heatmap", value=True)
enable_ppe = st.sidebar.checkbox("🦺 PPE Compliance Check", value=True)
enable_unattended = st.sidebar.checkbox("📦 Unattended Object Alert", value=True)
unattended_threshold = st.sidebar.slider("Unattended Threshold (sec)", 5, 60, 15)

run_button = st.sidebar.button("▶️ Start Monitoring")
stop_button = st.sidebar.button("⏹️ Stop")

uploaded_file = None
if source_type == "Upload Video":
    uploaded_file = st.sidebar.file_uploader("Upload a video file", type=["mp4", "avi", "mov"])

# ---------------- Layout ----------------
col1, col2 = st.columns([2, 1])
video_placeholder = col1.empty()
heatmap_placeholder = col1.empty()

with col2:
    st.subheader("📊 Live Stats")
    stats_placeholder = st.empty()
    st.subheader("🚨 Recent Alerts")
    alerts_placeholder = st.empty()

# ---------------- Session State ----------------
if "running" not in st.session_state:
    st.session_state.running = False

if run_button:
    st.session_state.running = True
if stop_button:
    st.session_state.running = False


def load_model(path):
    try:
        return Detector(weights_path=path, conf=conf_threshold)
    except Exception as e:
        st.error(f"Failed to load model: {e}\n\nUsing placeholder — train a model first with scripts/train.py")
        return None


def get_video_capture():
    if source_type == "Webcam":
        return cv2.VideoCapture(0)
    elif uploaded_file is not None:
        tfile_path = os.path.join("outputs", "temp_upload.mp4")
        with open(tfile_path, "wb") as f:
            f.write(uploaded_file.read())
        return cv2.VideoCapture(tfile_path)
    return None


# ---------------- Main Loop ----------------
if st.session_state.running:
    detector = load_model(weights_path)
    alert_logger = AlertLogger()
    cap = get_video_capture()

    if cap is None or not cap.isOpened():
        st.warning("⚠️ No video source available. Connect a webcam or upload a video file.")
        st.session_state.running = False
    else:
        ret, first_frame = cap.read()
        if ret:
            first_frame = resize_frame(first_frame)
            tracker = CentroidTracker(stationary_time_threshold=unattended_threshold)
            heatmap = CrowdHeatmap(first_frame.shape)
            ppe_checker = PPEChecker()

            frame_count = 0
            while cap.isOpened() and st.session_state.running:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = resize_frame(frame)
                detections = detector.predict(frame) if detector else []

                annotated = detector.annotate(frame, detections) if detector else frame.copy()

                # --- PPE Compliance ---
                ppe_summary = {"total_people": 0, "compliant": 0, "non_compliant": 0, "compliance_rate": 100.0}
                if enable_ppe and detector:
                    ppe_results = ppe_checker.check(detections)
                    ppe_summary = ppe_checker.summary(ppe_results)
                    for r in ppe_results:
                        if not r["compliant"]:
                            x1, y1, x2, y2 = r["person_box"]
                            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
                            cv2.putText(annotated, "NON-COMPLIANT", (x1, y1 - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                            if frame_count % 30 == 0:
                                alert_logger.log("PPE_VIOLATION", "Person missing helmet/ID", annotated)

                # --- Unattended Object Detection ---
                if enable_unattended and detector:
                    tracked = tracker.update(detections, target_cls="bag")
                    for obj_id, centroid, stat_secs, is_alert in tracked:
                        color = (0, 0, 255) if is_alert else (0, 255, 255)
                        cv2.circle(annotated, centroid, 8, color, -1)
                        cv2.putText(annotated, f"Bag#{obj_id} {stat_secs:.0f}s", centroid,
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        if is_alert and frame_count % 30 == 0:
                            alert_logger.log("UNATTENDED_OBJECT", f"Bag #{obj_id} stationary {stat_secs:.0f}s", annotated)

                # --- Crowd Heatmap ---
                density_score = 0.0
                if enable_heatmap and detector:
                    heatmap.update(detections, target_cls="person")
                    density_score = heatmap.density_score()
                    if density_score > 70 and frame_count % 30 == 0:
                        alert_logger.log("OVERCROWDING", f"Density score {density_score:.1f}", annotated)

                # --- Info Panel ---
                panel_lines = [
                    f"People: {ppe_summary['total_people']}",
                    f"Compliance: {ppe_summary['compliance_rate']}%",
                    f"Density: {density_score:.1f}",
                ]
                annotated = draw_text_panel(annotated, panel_lines)

                # --- Display ---
                video_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB")

                if enable_heatmap and detector:
                    heat_view = heatmap.render(frame)
                    heatmap_placeholder.image(cv2.cvtColor(heat_view, cv2.COLOR_BGR2RGB),
                                               channels="RGB", caption="Crowd Density Heatmap")

                stats_placeholder.dataframe(pd.DataFrame([{
                    "People Detected": ppe_summary["total_people"],
                    "Compliant": ppe_summary["compliant"],
                    "Non-Compliant": ppe_summary["non_compliant"],
                    "Compliance Rate (%)": ppe_summary["compliance_rate"],
                    "Crowd Density": round(density_score, 1),
                }]), use_container_width=True, hide_index=True)

                recent = alert_logger.recent_alerts(limit=10)
                if recent:
                    alerts_placeholder.dataframe(
                        pd.DataFrame(recent, columns=["Timestamp", "Type", "Details", "Frame"]),
                        use_container_width=True, hide_index=True
                    )

                frame_count += 1
                time.sleep(0.01)

            cap.release()
else:
    st.info("👈 Configure settings in the sidebar and click **Start Monitoring** to begin.")
    st.markdown("""
    ### How it works
    1. **Detection** — YOLOv8 detects people, helmets, ID cards, bags, and vehicles.
    2. **PPE Check** — Flags people without helmets/ID badges.
    3. **Heatmap** — Visualizes crowd density across the scene.
    4. **Unattended Objects** — Tracks bags left stationary too long.
    5. **Alerts** — All violations are logged to `outputs/logs/alerts.csv` with snapshot frames.
    """)
