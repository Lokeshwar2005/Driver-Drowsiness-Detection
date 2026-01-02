"""
drowsy_streamlit_with_download.py
Driver Drowsiness Detection (Final) — cleaned version

Features:
- MediaPipe Face Mesh EAR-based drowsiness detection
- Streamlit GUI with download buttons for logs/outputs
- Saves snapshot + short clip when alert triggers
- Voice alert support
- Uses st.rerun() (no experimental API)
"""

import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import time
import os
import platform
from pathlib import Path
import shutil
from collections import deque

# -----------------------------
# Configuration & constants
# -----------------------------
LOG_FILE = Path("drowsy_log.txt")
OUTPUT_DIR = Path("drowsy_outputs")
EAR_THRESHOLD_DEFAULT = 0.25
CONSEC_FRAMES_DEFAULT = 15
CLIP_LENGTH_SECONDS_DEFAULT = 3
CLIP_FPS = 20
CLIP_CODEC = "mp4v"

# -----------------------------
# Helper functions
# -----------------------------
def ensure_dirs():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def play_alert_sound():
    """Play sound cross-platform (best-effort)."""
    try:
        if platform.system() == "Windows":
            import winsound
            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        elif platform.system() == "Darwin":
            os.system('say "Wake up"')
        else:
            os.system('paplay /usr/share/sounds/freedesktop/stereo/complete.oga 2>/dev/null || printf "\\a"')
    except Exception:
        pass

def log_alert_line(img_path=None, clip_path=None):
    ensure_dirs()
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a") as f:
        line = f"{now} - DROWSINESS ALERT"
        if img_path:
            line += f" | image: {img_path.name}"
        if clip_path:
            line += f" | clip: {clip_path.name}"
        f.write(line + "\n")

def get_log_bytes():
    if not LOG_FILE.exists():
        return None
    return LOG_FILE.read_bytes()

def make_outputs_zip():
    if not OUTPUT_DIR.exists() or not any(OUTPUT_DIR.iterdir()):
        return None
    base = "drowsy_outputs"
    archive_name = base + "_archive"
    if Path(archive_name + ".zip").exists():
        Path(archive_name + ".zip").unlink()
    shutil.make_archive(archive_name, 'zip', root_dir=OUTPUT_DIR)
    data = Path(archive_name + ".zip").read_bytes()
    Path(archive_name + ".zip").unlink(missing_ok=True)
    return data

def save_image(frame):
    ensure_dirs()
    fname = OUTPUT_DIR / f"alert_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
    cv2.imwrite(str(fname), frame)
    return fname

def save_clip_from_buffer(buffer_frames, fps=CLIP_FPS, codec=CLIP_CODEC):
    ensure_dirs()
    if not buffer_frames:
        return None
    h, w = buffer_frames[0].shape[:2]
    fname = OUTPUT_DIR / f"clip_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(str(fname), fourcc, float(fps), (w, h))
    for f in buffer_frames:
        out.write(f)
    out.release()
    return fname

def eye_aspect_ratio(landmarks, eye_indices, w, h):
    """Calculate EAR for one eye from mediapipe normalized landmarks."""
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
    # convert to numpy arrays
    p = [np.array([float(x), float(y)]) for (x, y) in pts]
    A = np.linalg.norm(p[1] - p[5])
    B = np.linalg.norm(p[2] - p[4])
    C = np.linalg.norm(p[0] - p[3])
    if C < 1e-6:
        return 0.0
    ear = (A + B) / (2.0 * C)
    return ear

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Driver Drowsiness Detection", layout="centered")
st.title("🚗 Driver Drowsiness Detection (Final)")

st.markdown("""
**Overview:** Uses MediaPipe Face Mesh to compute Eye Aspect Ratio (EAR) per frame.
If EAR stays below threshold for N consecutive frames → Drowsiness alert (sound, log, snapshot, optional clip).
""")

# Controls
start = st.checkbox("Start Webcam")
ear_thresh = st.slider("EAR Threshold", 0.15, 0.35, EAR_THRESHOLD_DEFAULT, 0.01)
frame_thresh = st.slider("Consecutive Frames for Drowsiness", 5, 30, CONSEC_FRAMES_DEFAULT)
save_img = st.checkbox("Save image on alert", True)
save_clip = st.checkbox("Save short clip on alert", True)
clip_seconds = st.number_input("Clip length (sec)", min_value=1, max_value=10, value=CLIP_LENGTH_SECONDS_DEFAULT)
voice_alert = st.checkbox("Enable voice alert", True)
night_mode = st.checkbox("Night Mode (Grayscale View)", False)

# Sidebar
st.sidebar.header("Session Stats")
if "alert_count" not in st.session_state:
    st.session_state.alert_count = 0
if "last_alert_time" not in st.session_state:
    st.session_state.last_alert_time = "—"
if "frame_total" not in st.session_state:
    st.session_state.frame_total = 0

st.sidebar.metric("Alerts", st.session_state.alert_count)
st.sidebar.text(f"Last alert: {st.session_state.last_alert_time}")
st.sidebar.text(f"Frames processed: {st.session_state.frame_total}")

st.sidebar.markdown("---")
log_bytes = get_log_bytes()
if log_bytes:
    st.sidebar.download_button("Download Log", log_bytes, "drowsy_log.txt")
zip_bytes = make_outputs_zip()
if zip_bytes:
    st.sidebar.download_button("Download Outputs (zip)", zip_bytes, "drowsy_outputs.zip", mime="application/zip")
st.sidebar.markdown("---")

# Display placeholders
img_holder = st.empty()
status_text = st.empty()

# Mediapipe & landmark indices
mp_face_mesh = mp.solutions.face_mesh
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Main loop
if start:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Cannot access webcam. Ensure camera permissions are allowed and run the app on the machine with a webcam.")
        st.stop()

    buffer_size = int(max(1, clip_seconds) * CLIP_FPS)
    frame_buffer = deque(maxlen=buffer_size)
    counter = 0

    with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                               min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh:
        try:
            while cap.isOpened() and start:
                ret, frame = cap.read()
                if not ret:
                    st.warning("Frame capture failed.")
                    break

                frame_buffer.append(frame.copy())
                st.session_state.frame_total += 1

                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb)

                ear = None
                if results.multi_face_landmarks:
                    lm = results.multi_face_landmarks[0].landmark
                    left_ear = eye_aspect_ratio(lm, LEFT_EYE, w, h)
                    right_ear = eye_aspect_ratio(lm, RIGHT_EYE, w, h)
                    ear = (left_ear + right_ear) / 2.0

                    # draw landmarks (small)
                    for idx in LEFT_EYE + RIGHT_EYE:
                        x, y = int(lm[idx].x * w), int(lm[idx].y * h)
                        cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

                if ear is not None:
                    if ear < ear_thresh:
                        counter += 1
                    else:
                        counter = 0

                    if counter >= frame_thresh:
                        cv2.putText(frame, "DROWSY!", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
                        status_text.markdown(f"**Status:** :red_circle: Drowsy (EAR={ear:.2f})")
                        if counter == frame_thresh:
                            img_path = save_image(frame) if save_img else None
                            clip_path = save_clip_from_buffer(list(frame_buffer)) if save_clip else None
                            log_alert_line(img_path, clip_path)
                            st.session_state.alert_count += 1
                            st.session_state.last_alert_time = time.strftime("%Y-%m-%d %H:%M:%S")
                            if voice_alert:
                                import threading
                                threading.Thread(target=play_alert_sound, daemon=True).start()
                            # use st.rerun() to refresh sidebar/downloads
                            st.rerun()
                    else:
                        cv2.putText(frame, f"Alert (EAR={ear:.2f})", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                        status_text.markdown(f"**Status:** :green_circle: Alert (EAR={ear:.2f})")
                else:
                    # no face / landmarks found
                    status_text.markdown("**Status:** :orange_circle: No face detected")

                # visualization & display
                frame_show = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if night_mode:
                    frame_show = cv2.cvtColor(frame_show, cv2.COLOR_RGB2GRAY)
                img_holder.image(frame_show, use_container_width=True)

                time.sleep(1.0 / CLIP_FPS)
        finally:
            if 'cap' in locals() and cap.isOpened():
                cap.release()
            status_text.markdown("**Status:** :black_circle: Stopped")
            img_holder.empty()
else:
    # Not started
    img_holder.image(np.zeros((480, 640, 3), dtype=np.uint8), use_container_width=True)
    status_text.markdown("**Status:** :black_circle: Stopped")
