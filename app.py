import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image

st.set_page_config(page_title="Blood Cell Analyzer", layout="wide")


@st.cache_resource
def load_model():
    return YOLO("weights/best.pt")


model = load_model()


def get_sensitivity_label(value: float) -> str:
    if value < 0.40:
        return "🟡 Lenient  — catches more cells, may include false positives"
    elif value <= 0.60:
        return "🟢 Balanced — best overall accuracy (recommended)"
    else:
        return "🔴 Strict   — fewest false positives, may miss some real cells"


st.title("🩸 Blood Cell Detection Interface")
st.markdown("Upload a microscopic blood smear to automatically identify and localize cells.")

st.sidebar.header("⚙️ Detection Settings")

conf_threshold = st.sidebar.slider(
    label="AI Certainty Level",
    min_value=0.10,
    max_value=1.00,
    value=0.50,
    step=0.05,
    help="Controls how confident the AI must be before marking a cell as detected.",
)

st.sidebar.caption(get_sensitivity_label(conf_threshold))

st.sidebar.markdown(
    """
    **Quick reference:**
    | Range | Mode |
    |-------|------|
    | 0.10 – 0.39 | 🟡 Lenient |
    | 0.40 – 0.60 | 🟢 Balanced ✓ |
    | 0.61 – 1.00 | 🔴 Strict |
    """
)

with st.sidebar.expander("❓ What does this setting do?", expanded=False):
    st.markdown(
        """
        The **AI Certainty Level** controls how sure the AI needs to be before
        it decides that something in the image is actually a blood cell.

        - **Lower (Lenient):** catches more cells but may flag dust or artefacts.
        - **Middle (Balanced ✓):** best trade-off — start here.
        - **Higher (Strict):** very few false alarms but may miss blurry cells.

        **Recommended value: 0.50** (already set as the default).
        """
    )

uploaded_file = st.file_uploader("Choose an image file", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    img_array = np.array(image)

    if img_array.ndim == 3 and img_array.shape[-1] == 4:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(img_array, use_container_width=True)

    with st.spinner("🔬 Analyzing blood smear…"):
        results = model.predict(source=img_array, conf=conf_threshold)
        annotated_frame = results[0].plot()

    with col2:
        st.subheader("Detection Results")
        st.image(annotated_frame, use_container_width=True)

    st.write("### 📊 Detection Summary")
    st.info(
        f"Results generated with **AI Certainty Level = {conf_threshold:.2f}**  "
        f"({get_sensitivity_label(conf_threshold).split('—')[0].strip()})"
    )

    names = model.names
    counts = {}
    for box in results[0].boxes:
        class_id = int(box.cls)
        class_name = names[class_id]
        counts[class_name] = counts.get(class_name, 0) + 1

    if counts:
        metric_cols = st.columns(len(counts))
        for col, (name, count) in zip(metric_cols, counts.items()):
            col.metric(label=name, value=count)
    else:
        st.warning(
            "No cells detected at this certainty level. "
            "Try lowering the AI Certainty Level slider."
        )
