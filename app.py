import io
import json
import logging
from datetime import datetime

import pandas as pd
import streamlit as st

from config import RESULTS, GALLERY, MODEL_PATH, CLASSES_PATH
from utils.prediction import (
    load_model_and_classes, predict, split_label,
    MOBILENET_PATH, MOBILENET_CLASSES_PATH
)
from utils.disease_info import get_info
from utils.preprocessing import assess_leaf_image

st.set_page_config(page_title="Plant Leaf Disease Detection", page_icon="🌿", layout="wide")

logger = logging.getLogger(__name__)
UNKNOWN_IMAGE_MESSAGE = (
    "Unknown / Unsupported Image. This image may not belong to the 38 trained plant disease classes."
)


@st.cache_resource
def get_model(model_choice, model_mtime, classes_mtime):
    return load_model_and_classes(model_choice)


def confidence_level(score):
    if score >= 0.85:
        return "High", "success", "The model is confident in this prediction, but it is not a confirmed diagnosis."
    if score >= 0.60:
        return "Moderate", "warning", "Treat this as a possible match. A clearer image or expert review may help."
    return "Low", "error", "The prediction is uncertain. Try a clear, close-up photo of one leaf and seek expert advice."


def create_pdf_report(image_bytes, model_choice, label, confidence, results, about, care):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
    output = io.BytesIO()
    doc = SimpleDocTemplate(output, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
                            topMargin=16*mm, bottomMargin=16*mm)
    styles = getSampleStyleSheet()
    story = [Paragraph("Plant Leaf Disease Detection - Prediction Report", styles["Title"]),
             Paragraph(f"Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}", styles["Normal"]),
             Spacer(1, 8)]
    try:
        image_stream = io.BytesIO(image_bytes)
        photo = Image(image_stream, width=65*mm, height=55*mm, kind="proportional")
        story.extend([photo, Spacer(1, 8)])
    except Exception:
        pass
    plant, disease = split_label(label)
    level, _, explanation = confidence_level(confidence)
    rows = [["Selected model", model_choice], ["Prediction", f"{plant}: {disease}"],
            ["Confidence", f"{confidence:.2%}"], ["Confidence level", level],
            ["About", about], ["Treatment and prevention", care]]
    table = Table(rows, colWidths=[48*mm, 115*mm])
    table.setStyle(TableStyle([("BACKGROUND", (0,0), (0,-1), colors.HexColor('#EAF3EA')),
                               ("GRID", (0,0), (-1,-1), 0.4, colors.grey),
                               ("VALIGN", (0,0), (-1,-1), "TOP"),
                               ("PADDING", (0,0), (-1,-1), 7)]))
    story.extend([table, Spacer(1, 10), Paragraph("Top 3 matches", styles["Heading2"])])
    match_rows = [["Class", "Confidence"]]
    for name, score in results:
        p, d = split_label(name)
        match_rows.append([f"{p}: {d}", f"{score:.2%}"])
    matches = Table(match_rows, colWidths=[120*mm, 43*mm])
    matches.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor('#DDEBDD')),
                                 ("GRID", (0,0), (-1,-1), 0.4, colors.grey),
                                 ("PADDING", (0,0), (-1,-1), 6)]))
    story.extend([matches, Spacer(1, 10), Paragraph(explanation, styles["Normal"]), Spacer(1, 6),
                  Paragraph("Educational prediction only. Heuristic screening may miss unsupported plants or diseases. PlantVillage test performance may not reflect field photographs. Confirm diagnosis and treatment with an agricultural expert.", styles["Italic"])])
    doc.build(story)
    return output.getvalue()


def home():
    st.title("🌿 Plant Leaf Disease Detection")
    st.subheader("AI-assisted plant leaf classification using CNN and MobileNetV2")
    st.markdown("""
**Problem statement:** Plant diseases can reduce crop health and yield. This project explores image-based classification to help identify possible leaf diseases early.

**Objectives:** classify leaf images, show prediction confidence and top matches, provide general educational information, and compare two deep-learning architectures.

**Workflow:** dataset collection → image preprocessing → model training → evaluation → image prediction.

**Technologies:** Python, TensorFlow/Keras, OpenCV, Pillow, scikit-learn and Streamlit.
""")
    c1, c2, c3 = st.columns(3)
    c1.metric("Supported classes", "38")
    c2.metric("Primary model", "MobileNetV2")
    c3.metric("MobileNetV2 test accuracy", "95.43%")
    st.info("Use a clear photograph containing one leaf. Predictions are educational and should be checked by an agricultural expert.")


def detect():
    st.header("🔍 Disease detection")
    model_choice = st.selectbox("Choose prediction model", ["MobileNetV2", "Original CNN"])
    if model_choice == "MobileNetV2":
        model_path, classes_path = MOBILENET_PATH, MOBILENET_CLASSES_PATH
    else:
        model_path, classes_path = MODEL_PATH, CLASSES_PATH
    upload = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])
    if upload is None:
        st.info("Upload a JPG or PNG leaf image to begin.")
        return
    image_bytes = upload.getvalue()
    try:
        image_check = assess_leaf_image(io.BytesIO(image_bytes))
        if image_check:
            st.warning(UNKNOWN_IMAGE_MESSAGE)
            if image_check == "unclear":
                st.caption("The image appears blurry or unclear. Try a sharper, well-lit close-up of one leaf.")
            else:
                st.caption("The image does not show enough clear leaf-like color regions for a reliable prediction.")
            return
        if not model_path.is_file() or not classes_path.is_file():
            st.error(
                f"{model_choice} model assets are missing. Check that the expected "
                "files are included in the `models/` folder."
            )
            return
        model, names = get_model(model_choice, model_path.stat().st_mtime_ns, classes_path.stat().st_mtime_ns)
        results = predict(io.BytesIO(image_bytes), model, names, top=3)
    except Exception as exc:
        logger.exception("Could not analyse uploaded image")
        st.error(
            f"Could not analyse the image ({type(exc).__name__}). "
            "Check the server logs for details."
        )
        return
    label, confidence = results[0]
    if confidence < 0.60 or (len(results) > 1 and confidence - results[1][1] < 0.10):
        st.warning(UNKNOWN_IMAGE_MESSAGE)
        st.caption(
            "The selected model was uncertain. These visual and confidence checks are safeguards, "
            "not proof that an image belongs to a supported class."
        )
        return
    plant, disease = split_label(label)
    healthy = disease.lower() == "healthy"
    about, care = get_info(label)
    left, right = st.columns(2)
    left.image(image_bytes, caption="Uploaded leaf")
    with right:
        (st.success if healthy else st.warning)("Healthy leaf prediction" if healthy else "Possible disease detected")
        st.subheader(f"{plant}: {disease}")
        st.metric("Prediction confidence", f"{confidence:.2%}")
        level, status, explanation = confidence_level(confidence)
        if status == "success": st.success(f"{level} confidence — {explanation}")
        elif status == "warning": st.warning(f"{level} confidence — {explanation}")
        else: st.error(f"{level} confidence — {explanation}")
        st.write(f"**About:** {about}")
        st.write(f"**Treatment and prevention:** {care}")
    st.write("**Top 3 matches**")
    for predicted_label, probability in results:
        p, d = split_label(predicted_label)
        st.progress(max(0.0, min(1.0, probability)), text=f"{p} - {d}: {probability:.1%}")
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []
    # Keep only one history entry per upload interaction in this session.
    fingerprint = (upload.name, model_choice, label, round(confidence, 6))
    if not st.session_state.prediction_history or st.session_state.prediction_history[-1].get("fingerprint") != fingerprint:
        st.session_state.prediction_history.append({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "filename": upload.name,
            "model": model_choice, "label": label, "confidence": confidence,
            "matches": results, "image": image_bytes, "fingerprint": fingerprint
        })
    pdf = create_pdf_report(image_bytes, model_choice, label, confidence, results, about, care)
    st.download_button("📄 Download prediction report (PDF)", data=pdf,
                       file_name="plant_disease_prediction_report.pdf", mime="application/pdf")
    st.caption(
        "Educational prediction only. Heuristic screening may miss unsupported plants or diseases, "
        "and PlantVillage test accuracy may not reflect field photographs. Confirm results with an "
        "agricultural expert before treatment."
    )


def comparison():
    st.header("📊 Model comparison dashboard")
    # Fallback values are the project's previously measured held-out test results.
    defaults = {
        "Original CNN": {"accuracy": .780629, "precision": .763261, "recall": .777924, "f1": .739099},
        "MobileNetV2": {"accuracy": .954333, "precision": .936224, "recall": .947753, "f1": .941354}
    }
    paths = {"Original CNN": RESULTS / "metrics.json", "MobileNetV2": RESULTS / "mobilenet_metrics.json"}
    data = {}
    for model_name, fallback in defaults.items():
        data[model_name] = fallback.copy()
        if paths[model_name].exists():
            try:
                saved = json.loads(paths[model_name].read_text(encoding="utf-8"))
                for key in fallback:
                    if key in saved: data[model_name][key] = float(saved[key])
            except Exception:
                pass
    rows = []
    for metric in ["accuracy", "precision", "recall", "f1"]:
        rows.append({"Metric": metric.title(), "Original CNN": data["Original CNN"][metric], "MobileNetV2": data["MobileNetV2"][metric]})
    frame = pd.DataFrame(rows).set_index("Metric")
    st.caption("Held-out PlantVillage test results. Saved evaluation JSON files are used when available; otherwise the recorded project results are shown.")
    st.dataframe(frame.style.format("{:.2%}"), use_container_width=True)
    st.subheader("Metric comparison")
    st.bar_chart(frame)
    cols = st.columns(2)
    cols[0].metric("Original CNN accuracy", f"{data['Original CNN']['accuracy']:.2%}")
    cols[1].metric("MobileNetV2 accuracy", f"{data['MobileNetV2']['accuracy']:.2%}", delta=f"+{(data['MobileNetV2']['accuracy']-data['Original CNN']['accuracy'])*100:.2f} percentage points")
    cm = RESULTS / "mobilenet_confusion_matrix.png"
    if cm.exists(): st.image(str(cm), caption="MobileNetV2 confusion matrix")


def history_page():
    st.header("🕘 Prediction history")
    history = st.session_state.get("prediction_history", [])
    if not history:
        st.info("No predictions in this browser session yet. Open Disease Detection and analyse an image first.")
        return
    for item in reversed(history):
        plant, disease = split_label(item["label"])
        with st.expander(f"{item['time']} — {plant}: {disease} ({item['confidence']:.1%})"):
            col1, col2 = st.columns([1, 2])
            col1.image(item["image"], caption=item["filename"])
            col2.write(f"**Model:** {item['model']}")
            col2.write(f"**Prediction:** {plant}: {disease}")
            col2.write(f"**Confidence:** {item['confidence']:.2%}")
            for name, score in item["matches"]:
                p, d = split_label(name)
                col2.write(f"- {p}: {d} — {score:.1%}")
    if st.button("Clear prediction history"):
        st.session_state.prediction_history = []
        st.rerun()



@st.cache_data
def get_gallery_samples():
    extensions = {".jpg", ".jpeg", ".png"}
    if not GALLERY.is_dir():
        return []

    return [
        (path.stem, str(path))
        for path in sorted(GALLERY.iterdir())
        if path.is_file() and path.suffix.lower() in extensions
    ][:24]


@st.cache_data(max_entries=24)
def load_gallery_image(path):
    from PIL import Image

    with Image.open(path) as img:
        img.thumbnail((320, 240), Image.Resampling.LANCZOS)
        return img.convert("RGB")


def gallery():
    st.header("🖼️ Sample Leaf Gallery")
    st.write("Explore sample images from different plant disease classes.")

    samples = get_gallery_samples()

    if not samples:
        st.warning("No sample images found. Please check the `assets/gallery/` folder.")
        return

    st.success(f"Showing {len(samples)} different disease classes.")

    cols = st.columns(4)

    for i, (class_name, path) in enumerate(samples):
        with cols[i % 4]:
            display_name = (
                class_name.replace("___", " - ").replace("_", " ")
            )
            try:
                image = load_gallery_image(path)
                st.image(image, use_column_width=True)
                st.caption(f"**{display_name}**")
            except Exception as exc:
                logger.exception("Could not load gallery sample %s", class_name)
                st.warning(f"Could not load {display_name} ({type(exc).__name__}).")


        


def about():
    st.header("📘 About the project")
    st.markdown("""
### Problem statement
Plant diseases can affect crop health and yield. This project develops an image-classification application to identify possible plant leaf diseases from uploaded images.

### Objectives
- Classify a leaf image into one of the supported plant-disease categories.
- Display prediction confidence and the top three matching classes.
- Provide general educational information and prevention guidance.
- Compare a custom CNN with MobileNetV2.

### Dataset
The project uses the PlantVillage image dataset, organised into training, validation and test folders, with 38 classes in the trained MobileNetV2 model.

### Models
- **Original CNN:** a custom convolutional neural network trained to learn image features.
- **MobileNetV2:** an ImageNet-pretrained convolutional network adapted through transfer learning and fine-tuning.

### Methodology
Image collection → resizing and preprocessing → model training → validation → held-out test evaluation → Streamlit prediction interface.

### Evaluation
The recorded MobileNetV2 held-out PlantVillage test results are 95.43% accuracy, 93.62% precision, 94.78% recall and 94.14% F1-score. Original CNN accuracy is 78.06%.

### Limitations
PlantVillage test results do not guarantee equivalent performance on field photographs. Lighting, background, camera quality, leaf age and unseen diseases can affect predictions. Visual screening is heuristic and may miss unsupported plants; a high confidence score does not prove that an image is supported. Confirm diagnosis and treatment with an agricultural expert.
""")

st.sidebar.title("🌱 Plant Disease AI")
st.sidebar.caption("CNN + MobileNetV2")
st.navigation([
    st.Page(home, title="Home", icon="🏡"),
    st.Page(detect, title="Disease Detection", icon="🔍"),
    st.Page(comparison, title="Model Comparison", icon="📊"),
    st.Page(history_page, title="Prediction History", icon="🕘"),
    st.Page(gallery, title="Sample Gallery", icon="🖼️"),
    st.Page(about, title="About Project", icon="📘"),
]).run()
