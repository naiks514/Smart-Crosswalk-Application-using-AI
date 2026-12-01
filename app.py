import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw
import pandas as pd
import numpy as np
import plotly.express as px
import time
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

# ---------------- Page Configuration ----------------
st.set_page_config(page_title="Smart Crosswalk AI System", page_icon="🚦", layout="wide")

try:
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass

# ---------------- Session State ----------------
defaults = {"page": "home", "timer_val": 10, "scan_completed": False,
            "last_file": None, "result": None, "analytics_df": None}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ---------------- Models ----------------
@st.cache_resource
def load_yolo_model():
    return YOLO("yolov8m.pt")

@st.cache_resource
def load_road_model():
    name = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
    processor = SegformerImageProcessor.from_pretrained(name)
    model = SegformerForSemanticSegmentation.from_pretrained(name).eval()
    return processor, model

model = load_yolo_model()
seg_processor, seg_model = load_road_model()

PERSON_CLASS = 0
VEHICLE_CLASSES = [1, 2, 3, 5, 7]  # bicycle, car, motorcycle, bus, truck
ROAD_ID = 0                        # Cityscapes: 0 = road
BAD_IDS = [1, 8, 9]                # sidewalk, vegetation, terrain (grass)
OBJECT_IDS = [11, 12, 13, 14, 15, 16, 17, 18]  # person, rider, car, truck, bus, train, motorcycle, bicycle

PERSON_CONF = 0.25
VEHICLE_CONF = 0.20

# ---------------- Road Segmentation ----------------
def get_seg_map(image: Image.Image) -> np.ndarray:
    """Return (H, W) array: pratek pixel cha Cityscapes class id."""
    w, h = image.size
    inputs = seg_processor(images=image, return_tensors="pt")
    with torch.no_grad():
        logits = seg_model(**inputs).logits
    logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
    pred = logits.argmax(dim=1)[0].cpu().numpy()

    # Fallback: road sapadla nahi tar bottom-center trapezoid
    if (pred == ROAD_ID).mean() < 0.02:
        fb = Image.new("L", (w, h), 0)
        ImageDraw.Draw(fb).polygon(
            [(w * 0.30, h * 0.45), (w * 0.70, h * 0.45), (w * 0.98, h), (w * 0.02, h)], fill=1)
        pred[np.array(fb).astype(bool)] = ROAD_ID
    return pred

def foot_score(box, pred, is_person):
    """Object cha paay road var ahe ka? (ok, road_ratio) return karto.
    Object che swatahche pixels (car/person) ignore karto."""
    H, W = pred.shape
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1

    if is_person:
        shrink, up, down = 0.20, max(4, bh * 0.08), max(8, bh * 0.15)
    else:
        # vehicle: motha area, purna width, jast khali paryant
        shrink, up, down = 0.0, max(6, bh * 0.15), max(12, bh * 0.30)

    fx1 = int(max(0, x1 + bw * shrink))
    fx2 = int(min(W, x2 - bw * shrink))
    fy1 = int(max(0, y2 - up))
    fy2 = int(min(H, y2 + down))
    if fx2 <= fx1 or fy2 <= fy1:
        return False, 0.0

    region = pred[fy1:fy2, fx1:fx2]
    region = region[~np.isin(region, OBJECT_IDS)]
    if region.size < 10:
        return False, 0.0

    road = float((region == ROAD_ID).mean())
    bad = float(np.isin(region, BAD_IDS).mean())

    if is_person:
        ok = road >= 0.45 and road > bad
    else:
        ok = road >= 0.25 and road >= bad
    return ok, road

# ---------------- Smart Detection ----------------
def run_smart_detection(image: Image.Image, show_road=False):
    original = image.copy()
    pred = get_seg_map(original)

    canvas = original.copy()
    if show_road:  # debug: green = road, red = footpath/grass
        road_mask = pred == ROAD_ID
        overlay = np.array(canvas).astype(np.float32)
        overlay[road_mask] = overlay[road_mask] * 0.6 + np.array([0, 255, 0]) * 0.4
        bad = np.isin(pred, BAD_IDS)
        overlay[bad] = overlay[bad] * 0.6 + np.array([255, 0, 0]) * 0.4
        canvas = Image.fromarray(overlay.astype(np.uint8))

    draw = ImageDraw.Draw(canvas)
    results = model(original, conf=min(PERSON_CONF, VEHICLE_CONF), iou=0.5, imgsz=1280, verbose=False)[0]

    p_count, v_count = 0, 0
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        is_person = cls_id == PERSON_CLASS
        if not is_person and cls_id not in VEHICLE_CLASSES:
            continue
        if is_person and conf < PERSON_CONF:
            continue
        if (not is_person) and conf < VEHICLE_CONF:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        ok, ratio = foot_score((x1, y1, x2, y2), pred, is_person)
        if not ok:
            if show_road:  # debug: reject zalele object lal rangat + road ratio
                draw.rectangle([x1, y1, x2, y2], outline="#ef4444", width=1)
                draw.text((x1, max(0, y1 - 15)), f"X {ratio:.2f}", fill="#ef4444")
            continue

        if is_person:
            p_count += 1
            color, label = "#10b981", f"Pedestrian {p_count}"
        else:
            v_count += 1
            color, label = "#3b82f6", f"Vehicle {v_count}"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1, max(0, y1 - 15)), label, fill=color)

    return canvas, p_count, v_count

# ---------------- HOME ----------------
if st.session_state.page == "home":
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            components.html(f.read(), height=350, scrolling=False)
    except FileNotFoundError:
        st.title("🚦 Smart Crosswalk AI Monitoring System")

    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        if st.button("🚀 Enter Dashboard", type="primary", use_container_width=True):
            st.session_state.page = "dashboard"
            st.rerun()

# ---------------- DASHBOARD ----------------
elif st.session_state.page == "dashboard":
    if st.button("⬅️ Back to Home"):
        st.session_state.page = "home"
        st.rerun()

    st.title("📊 Smart Crosswalk Monitoring Dashboard")
    show_road = st.checkbox("Show detected road area (debug)", value=False)

    tab1, tab2, tab3 = st.tabs(["🔴 Live Camera", "🖼️ Upload Image (Gallery)", "🎥 Upload Video"])

    # TAB 2: Image Upload
    with tab2:
        st.subheader("Upload Image from Gallery")
        uploaded_file = st.file_uploader("Choose a traffic image...", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            file_key = f"{uploaded_file.name}_{uploaded_file.size}_{show_road}"

            if st.session_state.last_file != file_key:
                st.session_state.last_file = file_key
                st.session_state.timer_val = 10
                st.session_state.scan_completed = False
                raw = Image.open(uploaded_file).convert("RGB")
                with st.spinner("Analyzing road..."):
                    st.session_state.result = run_smart_detection(raw, show_road)

            processed_img, p_count, v_count = st.session_state.result

            left_col, right_col = st.columns([2, 1])
            with left_col:
                st.image(processed_img, use_container_width=True)

            with right_col:
                st.subheader("⏱️ AI Scan & Traffic Signal")
                st.markdown("""
                <div style="display:flex;gap:12px;justify-content:center;align-items:center;background:#1e293b;padding:12px;border-radius:10px;margin-bottom:15px;border:1px solid #334155;">
                    <div style="width:28px;height:28px;border-radius:50%;background:#ef4444;box-shadow:0 0 10px #ef4444;"></div>
                    <div style="width:28px;height:28px;border-radius:50%;background:#334155;"></div>
                    <div style="width:28px;height:28px;border-radius:50%;background:#334155;"></div>
                </div>""", unsafe_allow_html=True)

                timer_placeholder = st.empty()
                metrics_placeholder = st.empty()

                if not st.session_state.scan_completed:
                    if st.session_state.timer_val > 0:
                        timer_placeholder.markdown(f"""
                        <div style="background-color:#1e293b;padding:10px;border-radius:8px;text-align:center;margin-bottom:15px;">
                            <span style="font-size:14px;color:#94a3b8;">Scanning Road Area...</span>
                            <h2 style="color:#38bdf8;margin:5px 0;">00:{st.session_state.timer_val:02d}</h2>
                        </div>""", unsafe_allow_html=True)
                        with metrics_placeholder.container():
                            st.metric("🚶 Road Pedestrians", "Scanning...")
                            st.metric("🚗 Road Vehicles", "Scanning...")
                        time.sleep(1)
                        st.session_state.timer_val -= 1
                        st.rerun()
                    else:
                        st.session_state.scan_completed = True
                        st.rerun()
                else:
                    timer_placeholder.markdown("""
                    <div style="background-color:#064e3b;padding:10px;border-radius:8px;text-align:center;margin-bottom:15px;">
                        <span style="color:#34d399;font-weight:bold;">✅ Scan Completed</span>
                    </div>""", unsafe_allow_html=True)
                    with metrics_placeholder.container():
                        st.metric("🚶 Road Pedestrians", p_count)
                        st.metric("🚗 Road Vehicles", v_count)
                    if st.button("🔄 Restart Scan"):
                        st.session_state.timer_val = 10
                        st.session_state.scan_completed = False
                        st.rerun()
        else:
            st.info("👆 Please upload a photo to start analysis.")

    # TAB 1: Live Camera
    with tab1:
        st.subheader("Live Camera Feed Detection")
        camera_image = st.camera_input("Take a picture from live camera")
        if camera_image is not None:
            image = Image.open(camera_image).convert("RGB")
            processed_img, p_count, v_count = run_smart_detection(image, show_road)
            st.image(processed_img, use_container_width=True)
            st.success(f"Detected -> Pedestrians: {p_count} | Vehicles: {v_count}")

    # TAB 3: Video
    with tab3:
        st.subheader("Upload Video File")
        uploaded_video = st.file_uploader("Choose a video...", type=["mp4", "avi", "mov"])
        if uploaded_video is not None:
            st.video(uploaded_video)
            st.success("Video uploaded successfully. Ready for processing.")

    # Daily Traffic Graph
    st.divider()
    st.subheader("📊 Daily Traffic Flow & Historical Data")
    if st.session_state.analytics_df is None:
        st.session_state.analytics_df = pd.DataFrame({
            "Time (Hours)": [f"{i:02d}:00" for i in range(24)],
            "Pedestrians": np.random.randint(5, 40, size=24),
            "Vehicles": np.random.randint(10, 100, size=24),
        })
    fig = px.line(st.session_state.analytics_df, x="Time (Hours)", y=["Pedestrians", "Vehicles"],
                  title="24-Hour Traffic Flow Chart", markers=True,
                  color_discrete_sequence=["#10b981", "#3b82f6"])
    fig.update_layout(template="plotly_dark", height=400)
    st.plotly_chart(fig, use_container_width=True)