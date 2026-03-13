import streamlit as st
import cv2
import numpy as np
import time
from datetime import datetime
import pandas as pd

# =========================
# Configuration
# =========================
SCENARIO_CONFIG = {
    "High Risk Environment": {"high": 14000, "medium": 13000, "low": 12000, "inactivity_limit": 10},
    "Elderly Care Mode": {"high": 12000, "medium": 11000, "low": 10000, "inactivity_limit": 20},
    "Workplace Security": {"high": 15000, "medium": 13500, "low": 12500, "inactivity_limit": 15}
}

# Initialize session states
if "last_motion_time" not in st.session_state:
    st.session_state.last_motion_time = time.time()
if "incidents" not in st.session_state:
    st.session_state.incidents = []

# =========================
# Motion Detection Function
# =========================
def detect_motion(mode):
    cap = cv2.VideoCapture(0)
    # Capture stable background (average of 20 frames)
    background_frames = []
    for _ in range(20):
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        background_frames.append(gray)
    background = np.mean(background_frames, axis=0).astype("uint8")

    max_area = 0
    for _ in range(20):
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        diff = cv2.absdiff(background, gray)
        _, thresh = cv2.threshold(diff, 60, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > max_area:
                max_area = area

    cap.release()

    config = SCENARIO_CONFIG[mode]
    if max_area > config["high"]:
        return "High"
    elif max_area > config["medium"]:
        return "Medium"
    elif max_area > config["low"]:
        return "Low"
    else:
        return None

# =========================
# Streamlit UI
# =========================
st.title("SilentSignal - Real Time Monitoring System")

# -------------------------
# Dropdown for mode
# -------------------------
st.markdown("<h4>Select Monitoring Mode:</h4>", unsafe_allow_html=True)
mode = st.selectbox(
    "",
    ["Select","High Risk Environment", "Elderly Care Mode", "Workplace Security"],
    key="mode_select"
)

# -------------------------
# Buttons in same row
# -------------------------
col1, col2 = st.columns([1,1])
with col1:
    start = st.button("Start Monitoring", key="start_btn")
with col2:
    clear = st.button("Clear Incidents", key="clear_btn")
    if clear:
        st.session_state.incidents = []
        st.success("All incidents cleared.")

# -------------------------
# Display total incidents and status
# -------------------------
col3, col4 = st.columns(2)
with col3:
    st.metric("Total Incidents", len(st.session_state.incidents))
with col4:
    st.write("System Status: Monitoring Ready")

# -------------------------
# Start Monitoring Logic
# -------------------------
if start and mode != "Select":
    status_placeholder = st.empty()
    severity = detect_motion(mode)
    current_time = datetime.now().strftime("%H:%M:%S")

    if severity:
        incident_type = "Motion Detected"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state.incidents.append({
            "timestamp": timestamp,
            "severity": severity,
            "mode": mode,
            "type": incident_type,
            "status": "Active"
        })

        if severity == "High":
            status_placeholder.markdown(f"<h5 style='color:red'>HIGH ALERT at {current_time}</h5>", unsafe_allow_html=True)
        elif severity == "Medium":
            status_placeholder.markdown(f"<h5 style='color:orange'>MEDIUM ALERT at {current_time}</h5>", unsafe_allow_html=True)
        else:
            status_placeholder.markdown(f"<h5 style='color:yellow'>LOW ALERT at {current_time}</h5>", unsafe_allow_html=True)
    else:
        status_placeholder.markdown(f"<h4>No Movement at {current_time}</h4>", unsafe_allow_html=True)
    
    time.sleep(1)
    st.rerun()

# =========================
# Incident History
# =========================
st.subheader("Incident History")
if st.session_state.incidents:
    for incident in st.session_state.incidents:
        st.write(incident)

    df = pd.DataFrame(st.session_state.incidents)
    st.download_button(
        label="Download Incident Report",
        data=df.to_csv(index=False),
        file_name="incident_report.csv",
        mime="text/csv"
    )
else:
    st.write("No incidents recorded yet.")