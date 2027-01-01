import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import cv2
import sqlite3
import io
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from datetime import datetime
from pathlib import Path
from html import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Image as PDFImage, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch


# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AgriVision AI",
    page_icon="🌿",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "plant_disease_model_repaired.keras"
DB_PATH = BASE_DIR / "agrivision_history.db"

CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including sour)___Powdery_mildew",
    "Cherry_(including sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]


# =====================================================
# CSS
# =====================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #f5f9f5;
    color: #1f2937;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Headings */
h1, h2, h3, h4 {
    color: #14532d !important;
}

/* General text */
p, label, li {
    color: #26352b;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #e7f2e8;
}

/* KPI Cards */
div[data-testid="stMetric"] {
    background: #ffffff !important;
    border: 1px solid #cbdccf !important;
    padding: 20px 16px !important;
    border-radius: 12px !important;
    box-shadow: 0 2px 8px rgba(20, 83, 45, 0.08);
    min-height: 125px;
}

/* KPI Labels */
div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {
    color: #334155 !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}

/* KPI Values */
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] div {
    color: #14532d !important;
    font-size: 30px !important;
    font-weight: 800 !important;
    opacity: 1 !important;
}

/* KPI Delta */
div[data-testid="stMetricDelta"] {
    color: #166534 !important;
    font-weight: 600 !important;
}

/* Buttons */
.stButton button,
.stDownloadButton button {
    border-radius: 8px;
    font-weight: 600;
}

/* Dividers */
hr {
    border-color: #d5e4d7;
}

/* History table */
.history-table-wrapper {
    max-height: 450px;
    overflow-y: auto;
    overflow-x: auto;
    border: 1px solid #dce8df;
    border-radius: 10px;
    background: white;
}

.agrivision-table {
    width: 100%;
    border-collapse: collapse;
    background: white;
    color: #26352b;
    font-size: 14px;
}

.agrivision-table th {
    position: sticky;
    top: 0;
    background: #14532d;
    color: white;
    padding: 12px;
    text-align: left;
    z-index: 1;
}

.agrivision-table td {
    padding: 11px;
    border-bottom: 1px solid #e5eee7;
    color: #26352b;
}

.agrivision-table tr:nth-child(even) {
    background: #f5f9f5;
}

.agrivision-table tr:hover {
    background: #e7f2e8;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# DATABASE
# =====================================================

def db_connection():
    return sqlite3.connect(str(DB_PATH), timeout=30)


def init_database():
    with db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                plant TEXT,
                disease TEXT,
                confidence REAL
            )
        """)
        conn.commit()


def save_prediction(plant, disease, confidence):
    with db_connection() as conn:
        conn.execute("""
            INSERT INTO predictions
            (timestamp, plant, disease, confidence)
            VALUES (?, ?, ?, ?)
        """, (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            str(plant),
            str(disease),
            float(confidence)
        ))
        conn.commit()


def get_history():
    with db_connection() as conn:
        return pd.read_sql_query(
            """
            SELECT id, timestamp, plant, disease, confidence
            FROM predictions
            ORDER BY id DESC
            """,
            conn
        )


def clear_database():
    with db_connection() as conn:
        conn.execute("DELETE FROM predictions")
        conn.commit()


init_database()


# =====================================================
# MODEL
# =====================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )


try:
    model = load_model()
    model_loaded = True

except Exception as error:
    model = None
    model_loaded = False
    st.error(f"Model loading error: {error}")


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def format_name(name):
    return (
        str(name)
        .replace("___", " - ")
        .replace("_", " ")
        .replace(",", "")
    )


def get_plant_name(disease):
    return str(disease).split("___")[0].replace("_", " ")


def get_advice(disease):

    if "healthy" in disease.lower():
        return (
            "No disease detected by the model.",
            "Continue regular watering, proper sunlight and routine monitoring."
        )

    plant = get_plant_name(disease)

    advice = {
        "Apple": (
            "Possible fungal leaf symptoms.",
            "Remove severely affected leaves and maintain good airflow."
        ),
        "Tomato": (
            "Possible fungal, bacterial or viral symptoms.",
            "Avoid wetting foliage and monitor nearby plants."
        ),
        "Potato": (
            "Possible early or late blight symptoms.",
            "Remove affected plant material and seek local agricultural advice."
        ),
        "Grape": (
            "Possible fungal disease symptoms.",
            "Remove affected leaves and improve airflow."
        ),
        "Corn": (
            "Possible leaf spot or rust symptoms.",
            "Monitor disease spread and maintain field hygiene."
        ),
        "Peach": (
            "Possible bacterial leaf spot symptoms.",
            "Avoid overhead irrigation."
        ),
        "Pepper": (
            "Possible bacterial leaf spot symptoms.",
            "Maintain clean growing conditions."
        ),
        "Cherry": (
            "Possible powdery mildew symptoms.",
            "Improve airflow around the plant."
        ),
        "Strawberry": (
            "Possible leaf scorch symptoms.",
            "Remove affected leaves where appropriate."
        ),
        "Squash": (
            "Possible powdery mildew symptoms.",
            "Monitor the spread of white patches."
        ),
        "Orange": (
            "Possible citrus greening symptoms.",
            "Contact an agricultural expert for confirmation."
        )
    }

    for key, value in advice.items():
        if key.lower() in plant.lower():
            return value

    return (
        "Visible symptoms may indicate plant disease.",
        "Consult a local agricultural expert before treatment."
    )


# =====================================================
# GRAD-CAM
# =====================================================

def generate_gradcam(model, image_array, class_index):

    try:
        backbone = model.get_layer("mobilenetv2_1.00_160")

        grad_model = tf.keras.Model(
            inputs=backbone.input,
            outputs=backbone.get_layer("out_relu").output
        )

        normalized = (image_array / 127.5) - 1.0

        with tf.GradientTape() as tape:

            features = grad_model(
                normalized,
                training=False
            )

            x = model.get_layer(
                "global_average_pooling2d"
            )(features)

            x = model.get_layer(
                "dropout"
            )(x, training=False)

            predictions = model.get_layer("dense")(x)

            loss = predictions[:, class_index]

        grads = tape.gradient(loss, features)

        if grads is None:
            raise ValueError("Gradient calculation failed.")

        pooled = tf.reduce_mean(
            grads,
            axis=(0, 1, 2)
        )

        heatmap = tf.reduce_sum(
            features[0] * pooled,
            axis=-1
        )

        heatmap = tf.maximum(heatmap, 0)

        heatmap = heatmap / (
            tf.reduce_max(heatmap) +
            tf.keras.backend.epsilon()
        )

        heatmap = cv2.resize(
            heatmap.numpy(),
            (160, 160)
        )

        heatmap = np.uint8(255 * heatmap)

        heatmap_color = cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )

        original = np.uint8(image_array[0])

        overlay = cv2.addWeighted(
            original,
            0.6,
            heatmap_color,
            0.4,
            0
        )

        return cv2.cvtColor(
            overlay,
            cv2.COLOR_BGR2RGB
        )

    except Exception as error:
        st.warning(f"Grad-CAM unavailable: {error}")
        return np.uint8(image_array[0])


# =====================================================
# EXPERIMENTAL SEVERITY
# =====================================================

def estimate_disease_severity(pil_image, disease):

    image_rgb = np.array(
        pil_image.convert("RGB")
    )

    if "healthy" in disease.lower():
        return 0.0, "No disease predicted", image_rgb

    hsv = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2HSV
    )

    green = cv2.inRange(
        hsv,
        np.array([25, 25, 25]),
        np.array([95, 255, 255])
    )

    yellow = cv2.inRange(
        hsv,
        np.array([15, 35, 35]),
        np.array([40, 255, 255])
    )

    brown = cv2.inRange(
        hsv,
        np.array([5, 40, 20]),
        np.array([25, 255, 200])
    )

    red1 = cv2.inRange(
        hsv,
        np.array([0, 40, 30]),
        np.array([10, 255, 255])
    )

    red2 = cv2.inRange(
        hsv,
        np.array([170, 40, 30]),
        np.array([180, 255, 255])
    )

    leaf_mask = green | yellow | brown | red1 | red2

    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    leaf_mask = cv2.morphologyEx(
        leaf_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    leaf_mask = cv2.morphologyEx(
        leaf_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    dark = cv2.inRange(
        hsv,
        np.array([0, 35, 0]),
        np.array([180, 255, 65])
    )

    affected = yellow | brown | red1 | red2 | dark

    affected = cv2.bitwise_and(
        affected,
        leaf_mask
    )

    leaf_pixels = cv2.countNonZero(leaf_mask)
    affected_pixels = cv2.countNonZero(affected)

    if leaf_pixels < 100:
        return None, "Unable to estimate", image_rgb

    percent = min(
        max(
            (affected_pixels / leaf_pixels) * 100,
            0
        ),
        100
    )

    if percent < 10:
        label = "Low"
    elif percent < 30:
        label = "Moderate"
    elif percent < 60:
        label = "High"
    else:
        label = "Severe"

    visual = image_rgb.copy()

    red_overlay = np.zeros_like(image_rgb)
    red_overlay[:, :, 0] = 255

    mask = affected > 0

    visual[mask] = (
        0.5 * visual[mask] +
        0.5 * red_overlay[mask]
    ).astype(np.uint8)

    return percent, label, visual


# =====================================================
# PDF REPORT
# =====================================================

def create_pdf_report(
    original_image,
    gradcam_image,
    plant,
    disease,
    confidence,
    symptoms,
    treatment,
    severity_percent,
    severity_label
):

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4
    )

    styles = getSampleStyleSheet()
    story = []

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#14532d"),
        fontSize=22,
        spaceAfter=15
    )

    story.append(
        Paragraph(
            "AgriVision AI - Plant Health Report",
            title_style
        )
    )

    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 20))

    details = [
        ["Parameter", "Result"],
        ["Plant", str(plant)],
        ["Disease", format_name(disease)],
        ["Confidence", f"{confidence:.2f}%"],
        [
            "Estimated Discoloured Area",
            f"{severity_percent:.2f}%"
            if severity_percent is not None
            else "Unavailable"
        ],
        ["Estimated Severity", str(severity_label)]
    ]

    table = Table(
        details,
        colWidths=[2.4 * inch, 3.5 * inch]
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14532d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    story.extend([
        Spacer(1, 15),
        Paragraph("Prediction Summary", styles["Heading2"]),
        table,
        Spacer(1, 15),
        Paragraph("Observed Symptoms", styles["Heading2"]),
        Paragraph(escape(str(symptoms)), styles["BodyText"]),
        Spacer(1, 10),
        Paragraph("Suggested Care", styles["Heading2"]),
        Paragraph(escape(str(treatment)), styles["BodyText"]),
        Spacer(1, 15),
        Paragraph("Uploaded Plant Image", styles["Heading2"])
    ])

    original_buffer = io.BytesIO()

    original_image.save(
        original_buffer,
        format="PNG"
    )

    original_buffer.seek(0)

    story.append(
        PDFImage(
            original_buffer,
            width=2.5 * inch,
            height=2.5 * inch
        )
    )

    gradcam_buffer = io.BytesIO()

    Image.fromarray(gradcam_image).save(
        gradcam_buffer,
        format="PNG"
    )

    gradcam_buffer.seek(0)

    story.extend([
        Spacer(1, 15),
        Paragraph("Grad-CAM Visualization", styles["Heading2"]),
        PDFImage(
            gradcam_buffer,
            width=2.5 * inch,
            height=2.5 * inch
        ),
        Spacer(1, 15),
        Paragraph(
            "Disclaimer: AI predictions and colour-based severity "
            "estimates are experimental and are not a substitute for "
            "professional agricultural diagnosis.",
            styles["Italic"]
        )
    ])

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# =====================================================
# CHART RENDERING
# =====================================================

def display_chart(fig):

    try:
        # Important: Do not add labels here.
        # Individual charts already contain their labels.
        fig.tight_layout(pad=2.5)

        buffer = io.BytesIO()

        fig.savefig(
            buffer,
            format="png",
            dpi=180,
            bbox_inches="tight",
            facecolor="white"
        )

        buffer.seek(0)

        st.image(
            buffer.getvalue(),
            use_container_width=True
        )

        buffer.close()

    except Exception as error:
        st.error(
            f"Chart rendering error: {error}"
        )

    finally:
        plt.close(fig)


# =====================================================
# HISTORY DATA
# =====================================================

def prepare_history():

    df = get_history()

    if df.empty:
        return df

    required = [
        "id",
        "timestamp",
        "plant",
        "disease",
        "confidence"
    ]

    for column in required:
        if column not in df.columns:
            df[column] = None

    df["confidence"] = pd.to_numeric(
        df["confidence"],
        errors="coerce"
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    df["plant"] = df["plant"].fillna("Unknown")
    df["disease"] = df["disease"].fillna("Unknown")

    return df


def render_html_table(dataframe):

    safe_df = dataframe.copy()

    headers = "".join(
        f"<th>{escape(str(column))}</th>"
        for column in safe_df.columns
    )

    rows = []

    for row in safe_df.itertuples(
        index=False,
        name=None
    ):

        cells = "".join(
            f"<td>{escape(str(value))}</td>"
            for value in row
        )

        rows.append(f"<tr>{cells}</tr>")

    return (
        '<div class="history-table-wrapper">'
        '<table class="agrivision-table">'
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


# =====================================================
# NAVIGATION
# =====================================================

pages = [
    "Home",
    "Disease Detection",
    "Model Analytics",
    "Prediction History",
    "About Project"
]

if "page_request" in st.session_state:
    default_page = st.session_state.pop("page_request")
else:
    default_page = "Home"

if default_page not in pages:
    default_page = "Home"

st.sidebar.title("🌿 AgriVision AI")

st.sidebar.caption(
    "AI-powered Plant Health Assistant"
)

page = st.sidebar.radio(
    "Navigation",
    pages,
    index=pages.index(default_page)
)

st.sidebar.divider()

st.sidebar.info(
    "Plant disease detection using Deep Learning."
)


# =====================================================
# HOME
# =====================================================

if page == "Home":

    st.title("🌿 AgriVision AI")

    st.write(
        "AI-powered Plant Disease Detection and Health Analysis"
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Welcome to AgriVision AI")

        st.write(
            "Upload a plant leaf image or capture one using your camera "
            "to receive an AI-based prediction."
        )

        st.success(
            "Supports 38 PlantVillage categories."
        )

        if st.button(
            "Start Disease Detection",
            type="primary"
        ):

            st.session_state["page_request"] = "Disease Detection"
            st.rerun()

    with col2:

        st.image(
            "https://images.unsplash.com/photo-1416879595882-3373a0480b5b",
            caption="Healthy plants and agriculture",
            use_container_width=True
        )

    st.divider()

    st.subheader("Key Features")

    c1, c2, c3 = st.columns(3)

    c1.markdown("### 🔬")
    c1.write("AI Disease Detection")

    c2.markdown("### 📊")
    c2.write("Model Analytics")

    c3.markdown("### 📄")
    c3.write("PDF Health Reports")


# =====================================================
# DISEASE DETECTION
# =====================================================

elif page == "Disease Detection":

    st.title("🔬 Plant Disease Detection")

    if not model_loaded:
        st.error(
            "Model is not loaded. Check model file and path."
        )
        st.stop()

    input_method = st.radio(
        "Select Image Source",
        ["Upload Image", "Use Camera"],
        horizontal=True
    )

    if input_method == "Upload Image":

        uploaded_file = st.file_uploader(
            "Upload Plant Leaf Image",
            type=["jpg", "jpeg", "png"]
        )

    else:

        uploaded_file = st.camera_input(
            "Capture Plant Leaf Image"
        )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")

        except Exception as error:
            st.error(f"Unable to open image: {error}")
            st.stop()

        left, right = st.columns(2)

        with left:

            st.subheader("Uploaded Image")

            st.image(
                image,
                use_container_width=True
            )

        with right:

            st.subheader("Image Information")

            st.write(f"Width: {image.width} pixels")
            st.write(f"Height: {image.height} pixels")
            st.write("Format: RGB")

        if st.button(
            "🔍 Analyse Plant Image",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Analysing plant image..."):

                resized = image.resize((160, 160))

                image_array = np.array(
                    resized,
                    dtype=np.float32
                )

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                predictions = model.predict(
                    image_array,
                    verbose=0
                )[0]

                if len(predictions) != len(CLASS_NAMES):

                    st.error(
                        "Model output does not match 38 class names."
                    )

                    st.stop()

                class_index = int(
                    np.argmax(predictions)
                )

                confidence = float(
                    predictions[class_index] * 100
                )

                disease = CLASS_NAMES[class_index]

                plant = get_plant_name(disease)

                symptoms, treatment = get_advice(disease)

                gradcam = generate_gradcam(
                    model,
                    image_array,
                    class_index
                )

                severity, severity_label, severity_visual = (
                    estimate_disease_severity(
                        image,
                        disease
                    )
                )

                try:

                    save_prediction(
                        plant,
                        disease,
                        confidence
                    )

                except Exception as error:

                    st.error(
                        f"Could not save prediction: {error}"
                    )

                st.session_state["last_result"] = {
                    "image": image,
                    "gradcam": gradcam,
                    "plant": plant,
                    "disease": disease,
                    "confidence": confidence,
                    "symptoms": symptoms,
                    "treatment": treatment,
                    "severity_percent": severity,
                    "severity_label": severity_label,
                    "severity_visual": severity_visual,
                    "predictions": predictions
                }

        if "last_result" in st.session_state:

            result = st.session_state["last_result"]

            st.divider()

            st.subheader("🌱 Prediction Result")

            r1, r2, r3 = st.columns(3)

            r1.metric(
                "Plant",
                result["plant"]
            )

            r2.metric(
                "Predicted Disease",
                format_name(result["disease"])
            )

            r3.metric(
                "Confidence",
                f'{result["confidence"]:.2f}%'
            )

            st.progress(
                min(
                    max(result["confidence"] / 100, 0),
                    1
                )
            )

            st.divider()

            st.subheader("🧠 Grad-CAM Visualization")

            g1, g2 = st.columns(2)

            g1.image(
                result["image"],
                caption="Original Image",
                use_container_width=True
            )

            g2.image(
                result["gradcam"],
                caption="Grad-CAM Heatmap",
                use_container_width=True
            )

            st.divider()

            st.subheader("📋 Disease Information")

            st.write("**Possible Symptoms:**")
            st.write(result["symptoms"])

            st.write("**Suggested Care:**")
            st.write(result["treatment"])

            st.divider()

            st.subheader("📊 Experimental Disease Severity")

            if result["severity_percent"] is not None:

                s1, s2 = st.columns(2)

                s1.metric(
                    "Estimated Discoloured Area",
                    f'{result["severity_percent"]:.2f}%'
                )

                s2.metric(
                    "Estimated Severity",
                    result["severity_label"]
                )

                st.progress(
                    min(
                        max(result["severity_percent"] / 100, 0),
                        1
                    )
                )

                st.image(
                    result["severity_visual"],
                    caption="Estimated discoloured areas",
                    use_container_width=True
                )

            else:

                st.warning(
                    "Severity estimate unavailable."
                )

            st.info(
                "The colour-based severity estimate is experimental "
                "and is not a validated measurement of infected area."
            )

            st.divider()

            st.subheader("🏆 Top 3 Predictions")

            top_indices = np.argsort(
                result["predictions"]
            )[-3:][::-1]

            for rank, index in enumerate(
                top_indices,
                start=1
            ):

                st.write(
                    f"**{rank}. {format_name(CLASS_NAMES[index])}**"
                )

                st.progress(
                    float(result["predictions"][index])
                )

                st.caption(
                    f'Confidence: {result["predictions"][index] * 100:.2f}%'
                )

            st.divider()

            st.subheader("📄 Download Plant Health Report")

            try:

                pdf_data = create_pdf_report(
                    result["image"],
                    result["gradcam"],
                    result["plant"],
                    result["disease"],
                    result["confidence"],
                    result["symptoms"],
                    result["treatment"],
                    result["severity_percent"],
                    result["severity_label"]
                )

                st.download_button(
                    "Download PDF Report",
                    data=pdf_data,
                    file_name="AgriVision_Plant_Health_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

            except Exception as error:

                st.error(
                    f"PDF generation error: {error}"
                )


# =====================================================
# MODEL ANALYTICS
# =====================================================

elif page == "Model Analytics":

    st.title("📊 Model Analytics")

    try:

        df = prepare_history()

    except Exception as error:

        st.error(
            f"Database reading error: {error}"
        )

        st.stop()

    if df.empty:

        st.info(
            "No prediction history available yet. "
            "Analyse a plant image first."
        )

    else:

        valid_df = df.dropna(
            subset=["confidence"]
        ).copy()

        if valid_df.empty:

            st.warning(
                "No valid confidence records found."
            )

        else:

            # -----------------------------------------
            # KPI INDICATORS
            # -----------------------------------------

            st.subheader("Key Performance Indicators")

            k1, k2, k3, k4 = st.columns(4)

            k1.metric(
                "Total Predictions",
                f"{len(df):,}"
            )

            k2.metric(
                "Average Confidence",
                f'{valid_df["confidence"].mean():.2f}%'
            )

            k3.metric(
                "Highest Confidence",
                f'{valid_df["confidence"].max():.2f}%'
            )

            k4.metric(
                "Unique Plants",
                f'{df["plant"].nunique():,}'
            )

            st.divider()

            # -----------------------------------------
            # CHART 1: PREDICTIONS BY PLANT
            # -----------------------------------------

            st.subheader("🌿 Predictions by Plant")

            counts = (
                df["plant"]
                .value_counts()
                .sort_values()
            )

            fig_height = max(
                5,
                len(counts) * 0.65
            )

            fig, ax = plt.subplots(
                figsize=(11, fig_height)
            )

            bars = ax.barh(
                counts.index,
                counts.values,
                color="#2784C7",
                edgecolor="#14532d",
                height=0.65
            )

            ax.set_xlabel(
                "Number of Predictions",
                fontsize=11,
                fontweight="bold"
            )

            ax.set_ylabel(
                "Plant",
                fontsize=11,
                fontweight="bold"
            )

            ax.set_title(
                "Predictions by Plant",
                fontsize=15,
                fontweight="bold",
                pad=15
            )

            ax.bar_label(
                bars,
                fmt="%.0f",
                padding=7,
                fontsize=10,
                fontweight="bold",
                color="#172554"
            )

            ax.grid(
                axis="x",
                alpha=0.25,
                linestyle="--"
            )

            ax.set_axisbelow(True)

            ax.margins(x=0.18)

            display_chart(fig)

            st.divider()

            # -----------------------------------------
            # CHART 2: AVERAGE CONFIDENCE BY PLANT
            # -----------------------------------------

            st.subheader(
                "🎯 Average Confidence by Plant"
            )

            confidence_data = (
                valid_df.groupby("plant")["confidence"]
                .mean()
                .sort_values()
            )

            fig_height = max(
                5,
                len(confidence_data) * 0.65
            )

            fig, ax = plt.subplots(
                figsize=(11, fig_height)
            )

            bars = ax.barh(
                confidence_data.index,
                confidence_data.values,
                color="#2784C7",
                edgecolor="#14532d",
                height=0.65
            )

            ax.set_xlim(0, 115)

            ax.set_xlabel(
                "Average Confidence (%)",
                fontsize=11,
                fontweight="bold"
            )

            ax.set_title(
                "Average Confidence by Plant",
                fontsize=15,
                fontweight="bold",
                pad=15
            )

            ax.bar_label(
                bars,
                fmt="%.2f%%",
                padding=7,
                fontsize=10,
                fontweight="bold",
                color="#172554"
            )

            ax.grid(
                axis="x",
                alpha=0.25,
                linestyle="--"
            )

            ax.set_axisbelow(True)

            display_chart(fig)

            st.divider()

            # -----------------------------------------
            # CHART 3: DAILY PREDICTION ACTIVITY
            # -----------------------------------------

            st.subheader(
                "📈 Daily Number of Plant Disease Predictions"
            )

            activity = df.dropna(
                subset=["timestamp"]
            ).copy()

            if activity.empty:

                st.warning(
                    "No valid date information found."
                )

            else:

                activity["Date"] = (
                    activity["timestamp"]
                    .dt.strftime("%Y-%m-%d")
                )

                daily = (
                    activity.groupby("Date")
                    .size()
                    .reset_index(name="Predictions")
                    .sort_values("Date")
                )

                fig_width = max(
                    10,
                    len(daily) * 0.7
                )

                fig, ax = plt.subplots(
                    figsize=(fig_width, 5)
                )

                bars = ax.bar(
                    daily["Date"],
                    daily["Predictions"],
                    color="#2784C7",
                    edgecolor="#14532d"
                )

                ax.set_xlabel(
                    "Date",
                    fontsize=11,
                    fontweight="bold"
                )

                ax.set_ylabel(
                    "Number of Predictions",
                    fontsize=11,
                    fontweight="bold"
                )

                ax.set_title(
                    "Daily Plant Disease Predictions",
                    fontsize=15,
                    fontweight="bold",
                    pad=15
                )

                ax.tick_params(
                    axis="x",
                    rotation=45,
                    labelsize=9
                )

                ax.grid(
                    axis="y",
                    alpha=0.25,
                    linestyle="--"
                )

                ax.set_axisbelow(True)

                ax.bar_label(
                    bars,
                    fmt="%.0f",
                    padding=4,
                    fontsize=9,
                    fontweight="bold",
                    color="#172554"
                )

                ax.margins(y=0.18)

                display_chart(fig)

                st.subheader(
                    "Daily Prediction Records"
                )

                st.table(daily)

            st.divider()

            # -----------------------------------------
            # CHART 4: DISEASE DISTRIBUTION
            # -----------------------------------------

            st.subheader("🔍 Disease Distribution")

            disease_counts = (
                df["disease"]
                .value_counts()
                .sort_values()
            )

            fig_height = max(
                7,
                len(disease_counts) * 0.45
            )

            fig, ax = plt.subplots(
                figsize=(11, fig_height)
            )

            bars = ax.barh(
                [
                    format_name(x)
                    for x in disease_counts.index
                ],
                disease_counts.values,
                color="#2784C7",
                edgecolor="#14532d",
                height=0.65
            )

            ax.set_xlabel(
                "Number of Predictions",
                fontsize=11,
                fontweight="bold"
            )

            ax.set_title(
                "Disease Distribution",
                fontsize=15,
                fontweight="bold",
                pad=15
            )

            ax.bar_label(
                bars,
                fmt="%.0f",
                padding=5,
                fontsize=9,
                fontweight="bold",
                color="#172554"
            )

            ax.grid(
                axis="x",
                alpha=0.25,
                linestyle="--"
            )

            ax.set_axisbelow(True)

            ax.margins(x=0.15)

            display_chart(fig)

            st.divider()

            # -----------------------------------------
            # RECENT PREDICTIONS
            # -----------------------------------------

            st.subheader("Recent Predictions")

            recent = df.head(10).copy()

            recent["disease"] = (
                recent["disease"]
                .apply(format_name)
            )

            recent["timestamp"] = (
                recent["timestamp"]
                .dt.strftime("%d-%m-%Y %H:%M:%S")
                .fillna("N/A")
            )

            recent["confidence"] = (
                recent["confidence"].apply(
                    lambda x:
                    f"{x:.2f}%"
                    if pd.notna(x)
                    else "N/A"
                )
            )

            st.markdown(
                render_html_table(recent),
                unsafe_allow_html=True
            )

            st.caption(
                "These charts describe prediction history and model "
                "confidence. They do not represent independently measured "
                "model accuracy."
            )


# =====================================================
# PREDICTION HISTORY
# =====================================================

elif page == "Prediction History":

    st.title("📚 Prediction History")

    try:

        df = prepare_history()

    except Exception as error:

        st.error(
            f"Prediction history database error: {error}"
        )

        st.stop()

    if df.empty:

        st.warning(
            "No prediction records found in the database."
        )

    else:

        valid_confidence = df["confidence"].dropna()

        h1, h2, h3 = st.columns(3)

        h1.metric(
            "Total Records",
            len(df)
        )

        if not valid_confidence.empty:

            h2.metric(
                "Average Confidence",
                f"{valid_confidence.mean():.2f}%"
            )

        else:

            h2.metric(
                "Average Confidence",
                "N/A"
            )

        h3.metric(
            "Plants Analysed",
            df["plant"].nunique()
        )

        st.divider()

        st.subheader("All Prediction Records")

        display_df = df.copy()

        display_df["timestamp"] = (
            display_df["timestamp"]
            .dt.strftime("%d-%m-%Y %H:%M:%S")
            .fillna("N/A")
        )

        display_df["plant"] = (
            display_df["plant"].fillna("Unknown")
        )

        display_df["disease"] = (
            display_df["disease"]
            .fillna("Unknown")
            .apply(format_name)
        )

        display_df["confidence"] = (
            display_df["confidence"].apply(
                lambda x:
                f"{x:.2f}%"
                if pd.notna(x)
                else "N/A"
            )
        )

        display_df = display_df[
            [
                "id",
                "timestamp",
                "plant",
                "disease",
                "confidence"
            ]
        ]

        st.markdown(
            render_html_table(display_df),
            unsafe_allow_html=True
        )

        st.download_button(
            "📥 Export History as CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="AgriVision_Prediction_History.csv",
            mime="text/csv"
        )

        st.divider()

        st.subheader("Clear Prediction History")

        st.warning(
            "This will permanently delete all saved prediction records."
        )

        confirm = st.checkbox(
            "I understand that all history records will be deleted."
        )

        if st.button(
            "🗑️ Clear All History",
            disabled=not confirm
        ):

            clear_database()

            st.success(
                "Prediction history cleared."
            )

            st.rerun()


# =====================================================
# ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.title("ℹ️ About AgriVision AI")

    st.write(
        "AgriVision AI is a plant disease detection application "
        "built using Deep Learning and Streamlit."
    )

    st.divider()

    st.subheader("Technology Stack")

    technologies = {
        "Python": "Core programming language",
        "TensorFlow / Keras": "Deep learning model",
        "MobileNetV2": "CNN architecture",
        "Streamlit": "Web application interface",
        "OpenCV": "Image processing",
        "NumPy": "Numerical operations",
        "Pandas": "Data analysis",
        "SQLite": "Prediction history",
        "ReportLab": "PDF report generation",
        "Matplotlib": "Analytics charts"
    }

    for technology, description in technologies.items():

        st.write(
            f"**{technology}:** {description}"
        )

    st.divider()

    st.subheader("Project Workflow")

    st.markdown("""
    1. User uploads or captures a plant leaf image.
    2. Image is resized to 160 × 160 pixels.
    3. MobileNetV2-based model processes the image.
    4. Model predicts one of the supported 38 categories.
    5. Grad-CAM generates an explanation heatmap.
    6. Experimental colour-based severity estimate is calculated.
    7. Prediction is saved in SQLite.
    8. User can download a PDF health report.
    """)

    st.divider()

    st.subheader("Important Limitations")

    st.write(
        "- The model supports only its 38 trained PlantVillage categories."
    )

    st.write(
        "- It may give incorrect predictions for unsupported plants or diseases."
    )

    st.write(
        "- Grad-CAM is an explanation visualization, not lesion segmentation."
    )

    st.write(
        "- Severity estimation is experimental and not scientifically validated."
    )

    st.info(
        "Consult an agricultural expert for reliable diagnosis and treatment."
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    color:#52665a;
    padding:15px;
    background-color:#e7f2e8;
    border-radius:10px;
">
    🌿 <b>AgriVision AI</b><br>
    AI-powered Plant Disease Detection System<br>
    Built with Python, TensorFlow and Streamlit
</div>
""", unsafe_allow_html=True)