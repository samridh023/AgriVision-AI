import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import cv2
import sqlite3
import io
import matplotlib.pyplot as plt

from PIL import Image
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Image as PDFImage, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AgriVision AI",
    page_icon="🌿",
    layout="wide"
)

MODEL_PATH = "models/plant_disease_model_repaired.keras"
DB_PATH = "agrivision_history.db"


# =====================================================
# 38 PLANTVILLAGE CLASSES
# =====================================================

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
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f9f5 !important;
    color: #1f2937 !important;
}

section[data-testid="stMain"] {
    background-color: #f5f9f5 !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5 {
    color: #14532d !important;
}

.stApp p,
.stApp li,
.stApp label,
.stApp .stMarkdown,
.stApp [data-testid="stCaptionContainer"] {
    color: #26352b !important;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #14532d !important;
}

.subtitle {
    font-size: 16px;
    color: #52665a !important;
}

section[data-testid="stSidebar"] {
    background-color: #e7f2e8 !important;
}

section[data-testid="stSidebar"] * {
    color: #14532d !important;
}

div[data-testid="stMetric"] {
    background-color: #ffffff !important;
    border: 1px solid #dce8df !important;
    padding: 15px;
    border-radius: 12px;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    color: #14532d !important;
}

.stButton button,
.stDownloadButton button {
    border-radius: 8px;
    font-weight: 600;
}

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stTextArea textarea {
    background-color: #ffffff !important;
    color: #1f2937 !important;
}

[data-testid="stFileUploader"] {
    background-color: #ffffff !important;
    border-radius: 10px;
}

[data-testid="stDataFrame"] {
    background-color: #ffffff !important;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

.stProgress > div > div > div {
    background-color: #16a34a !important;
}

hr {
    border-color: #d5e4d7 !important;
}

.stRadio label {
    color: #14532d !important;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# DATABASE FUNCTIONS
# =====================================================

def init_database():

    conn = sqlite3.connect(DB_PATH)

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
    conn.close()


def save_prediction(plant, disease, confidence):

    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        INSERT INTO predictions
        (timestamp, plant, disease, confidence)
        VALUES (?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        plant,
        disease,
        float(confidence)
    ))

    conn.commit()
    conn.close()


def get_history():

    conn = sqlite3.connect(DB_PATH)

    df = pd.read_sql_query(
        "SELECT * FROM predictions ORDER BY id DESC",
        conn
    )

    conn.close()

    return df


def clear_database():

    conn = sqlite3.connect(DB_PATH)

    conn.execute("DELETE FROM predictions")

    conn.commit()
    conn.close()


init_database()


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


try:

    model = load_model()
    model_loaded = True

except Exception as e:

    model_loaded = False
    model = None

    st.error(f"Model loading error: {e}")


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def format_name(name):

    return (
        name.replace("___", " - ")
        .replace("_", " ")
        .replace(",", "")
    )


def get_plant_name(disease):

    return disease.split("___")[0].replace("_", " ")


def get_advice(disease):

    if "healthy" in disease.lower():

        return (
            "No disease detected by the model.",
            "Continue regular watering, proper sunlight, "
            "and routine plant monitoring."
        )

    advice = {

        "Apple": (
            "Leaf spots, discolouration or fungal symptoms.",
            "Remove severely affected leaves. Avoid overhead watering "
            "and maintain good air circulation."
        ),

        "Tomato": (
            "Possible fungal, bacterial or viral symptoms.",
            "Remove affected leaves where appropriate. Avoid wetting "
            "foliage and monitor nearby plants."
        ),

        "Potato": (
            "Possible early blight or late blight symptoms.",
            "Remove affected plant material and avoid excessive leaf "
            "moisture. Seek local agricultural guidance."
        ),

        "Grape": (
            "Possible fungal disease symptoms.",
            "Remove affected leaves and improve airflow around the plant."
        ),

        "Corn (maize)": (
            "Possible leaf spot or rust symptoms.",
            "Monitor disease spread and remove heavily affected plant "
            "material where appropriate."
        ),

        "Peach": (
            "Possible bacterial leaf spot symptoms.",
            "Avoid overhead irrigation and remove severely affected "
            "plant material."
        ),

        "Pepper": (
            "Possible bacterial leaf spot symptoms.",
            "Maintain clean growing conditions and avoid wet foliage."
        ),

        "Cherry (including sour)": (
            "Possible powdery mildew symptoms.",
            "Improve airflow and remove severely affected plant material."
        ),

        "Strawberry": (
            "Possible leaf scorch or fungal symptoms.",
            "Remove affected leaves and avoid prolonged leaf wetness."
        ),

        "Squash": (
            "Possible powdery mildew symptoms.",
            "Improve airflow and monitor the spread of white powdery patches."
        ),

        "Orange": (
            "Possible citrus greening symptoms.",
            "Contact a local agricultural expert for confirmation and advice."
        )
    }

    plant = get_plant_name(disease)

    for key, value in advice.items():

        if key.lower() in plant.lower():
            return value

    return (
        "Visible symptoms may indicate plant disease.",
        "Monitor the plant and consult a local agricultural expert "
        "before applying treatment."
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
            raise ValueError("Gradients could not be calculated.")

        pooled_grads = tf.reduce_mean(
            grads,
            axis=(0, 1, 2)
        )

        feature_maps = features[0]

        heatmap = tf.reduce_sum(
            feature_maps * pooled_grads,
            axis=-1
        )

        heatmap = tf.maximum(heatmap, 0)

        maximum = tf.reduce_max(heatmap)

        heatmap = heatmap / (
            maximum + tf.keras.backend.epsilon()
        )

        heatmap = heatmap.numpy()

        heatmap = cv2.resize(
            heatmap,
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

    except Exception as e:

        st.warning(f"Grad-CAM could not be generated: {e}")

        return np.uint8(image_array[0])


# =====================================================
# EXPERIMENTAL DISEASE SEVERITY
# =====================================================

def estimate_disease_severity(pil_image, predicted_disease):

    image_rgb = np.array(
        pil_image.convert("RGB")
    )

    if "healthy" in predicted_disease.lower():

        return 0.0, "No disease predicted", image_rgb

    image_bgr = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2BGR
    )

    hsv = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2HSV
    )

    green_mask = cv2.inRange(
        hsv,
        np.array([25, 25, 25]),
        np.array([95, 255, 255])
    )

    yellow_mask = cv2.inRange(
        hsv,
        np.array([15, 35, 35]),
        np.array([40, 255, 255])
    )

    brown_mask = cv2.inRange(
        hsv,
        np.array([5, 40, 20]),
        np.array([25, 255, 200])
    )

    red_mask_1 = cv2.inRange(
        hsv,
        np.array([0, 40, 30]),
        np.array([10, 255, 255])
    )

    red_mask_2 = cv2.inRange(
        hsv,
        np.array([170, 40, 30]),
        np.array([180, 255, 255])
    )

    leaf_mask = (
        green_mask
        | yellow_mask
        | brown_mask
        | red_mask_1
        | red_mask_2
    )

    kernel = np.ones((5, 5), np.uint8)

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

    dark_mask = cv2.inRange(
        hsv,
        np.array([0, 35, 0]),
        np.array([180, 255, 65])
    )

    discoloured_mask = (
        yellow_mask
        | brown_mask
        | red_mask_1
        | red_mask_2
        | dark_mask
    )

    discoloured_mask = cv2.bitwise_and(
        discoloured_mask,
        leaf_mask
    )

    leaf_pixels = cv2.countNonZero(leaf_mask)

    affected_pixels = cv2.countNonZero(
        discoloured_mask
    )

    if leaf_pixels < 100:

        return None, "Unable to estimate", image_rgb

    severity_percent = (
        affected_pixels / leaf_pixels
    ) * 100

    severity_percent = min(
        max(severity_percent, 0.0),
        100.0
    )

    if severity_percent < 10:
        severity_label = "Low"

    elif severity_percent < 30:
        severity_label = "Moderate"

    elif severity_percent < 60:
        severity_label = "High"

    else:
        severity_label = "Severe"

    severity_visual = image_rgb.copy()

    red_overlay = np.zeros_like(image_rgb)
    red_overlay[:, :, 0] = 255

    mask_bool = discoloured_mask > 0

    severity_visual[mask_bool] = (
        0.5 * severity_visual[mask_bool]
        + 0.5 * red_overlay[mask_bool]
    ).astype(np.uint8)

    return (
        severity_percent,
        severity_label,
        severity_visual
    )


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

    story.append(
        Paragraph(
            "Prediction Summary",
            styles["Heading2"]
        )
    )

    details = [
        ["Parameter", "Result"],
        ["Plant", str(plant)],
        ["Predicted Disease", format_name(disease)],
        ["Model Confidence", f"{confidence:.2f}%"],
        [
            "Estimated Discoloured Area",
            f"{severity_percent:.2f}%"
            if severity_percent is not None
            else "Unavailable"
        ],
        ["Estimated Severity Category", str(severity_label)]
    ]

    table = Table(
        details,
        colWidths=[2.4 * inch, 3.5 * inch]
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14532d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    story.append(table)
    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Observed Symptoms",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(str(symptoms), styles["BodyText"])
    )

    story.append(Spacer(1, 12))

    story.append(
        Paragraph(
            "Suggested Care",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(str(treatment), styles["BodyText"])
    )

    story.append(Spacer(1, 20))

    original_buffer = io.BytesIO()

    original_image.resize((400, 400)).save(
        original_buffer,
        format="PNG"
    )

    original_buffer.seek(0)

    story.append(
        Paragraph(
            "Uploaded Plant Image",
            styles["Heading2"]
        )
    )

    story.append(
        PDFImage(
            original_buffer,
            width=2.5 * inch,
            height=2.5 * inch
        )
    )

    story.append(Spacer(1, 15))

    gradcam_buffer = io.BytesIO()

    Image.fromarray(gradcam_image).save(
        gradcam_buffer,
        format="PNG"
    )

    gradcam_buffer.seek(0)

    story.append(
        Paragraph(
            "Grad-CAM Visualization",
            styles["Heading2"]
        )
    )

    story.append(
        PDFImage(
            gradcam_buffer,
            width=2.5 * inch,
            height=2.5 * inch
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "Disclaimer: This report is generated using an AI model. "
            "The prediction and experimental severity estimate are not "
            "a substitute for professional agricultural diagnosis. "
            "The colour-based severity estimate is not a validated "
            "measurement of infected leaf area.",
            styles["Italic"]
        )
    )

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# =====================================================
# MATPLOTLIB CHART HELPER
# =====================================================

def display_chart(fig):

    fig.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


# =====================================================
# NAVIGATION
# =====================================================

if "page_request" in st.session_state:

    default_page = st.session_state.pop("page_request")

else:

    default_page = "Home"


pages = [
    "Home",
    "Disease Detection",
    "Model Analytics",
    "Prediction History",
    "About Project"
]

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
# HOME PAGE
# =====================================================

if page == "Home":

    st.markdown(
        '<div class="main-title">🌿 AgriVision AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-powered Plant Disease Detection and Health Analysis</div>',
        unsafe_allow_html=True
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Welcome to AgriVision AI")

        st.write(
            "AgriVision AI is a deep learning-based application "
            "designed to identify plant diseases from leaf images."
        )

        st.write(
            "Upload a plant image or capture one using your camera "
            "to receive an AI-based prediction."
        )

        st.success(
            "The current model supports 38 PlantVillage categories."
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

    with c1:
        st.markdown("### 🔬")
        st.write("AI Disease Detection")

    with c2:
        st.markdown("### 📊")
        st.write("Model Analytics")

    with c3:
        st.markdown("### 📄")
        st.write("PDF Health Reports")


# =====================================================
# DISEASE DETECTION
# =====================================================

elif page == "Disease Detection":

    st.title("🔬 Plant Disease Detection")

    st.write(
        "Upload a leaf image or capture a photo using your camera."
    )

    if not model_loaded:

        st.error(
            "Model is not loaded. Please check the model file."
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

        image = Image.open(uploaded_file).convert("RGB")

        st.divider()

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

        st.divider()

        if st.button(
            "🔍 Analyse Plant Image",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Analysing plant image..."):

                resized_image = image.resize((160, 160))

                image_array = np.array(
                    resized_image,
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
                        "Model output does not match the 38 class names."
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

                gradcam_image = generate_gradcam(
                    model,
                    image_array,
                    class_index
                )

                (
                    severity_percent,
                    severity_label,
                    severity_visual
                ) = estimate_disease_severity(
                    image,
                    disease
                )

                save_prediction(
                    plant,
                    disease,
                    confidence
                )

                st.session_state["last_result"] = {

                    "image": image,
                    "gradcam": gradcam_image,
                    "plant": plant,
                    "disease": disease,
                    "confidence": confidence,
                    "symptoms": symptoms,
                    "treatment": treatment,
                    "severity_percent": severity_percent,
                    "severity_label": severity_label,
                    "severity_visual": severity_visual,
                    "predictions": predictions
                }

        if "last_result" in st.session_state:

            result = st.session_state["last_result"]

            st.divider()

            st.subheader("🌱 Prediction Result")

            r1, r2, r3 = st.columns(3)

            with r1:

                st.metric(
                    "Plant",
                    result["plant"]
                )

            with r2:

                st.metric(
                    "Predicted Disease",
                    format_name(result["disease"])
                )

            with r3:

                st.metric(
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

            st.caption(
                "The heatmap highlights image regions that influenced "
                "the model's prediction. It does not measure infected area."
            )

            g1, g2 = st.columns(2)

            with g1:

                st.image(
                    result["image"],
                    caption="Original Image",
                    use_container_width=True
                )

            with g2:

                st.image(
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

            st.caption(
                "Colour-based visual estimate. This is not a trained "
                "lesion segmentation measurement."
            )

            if result["severity_percent"] is not None:

                s1, s2 = st.columns(2)

                with s1:

                    st.metric(
                        "Estimated Discoloured Area",
                        f'{result["severity_percent"]:.2f}%'
                    )

                with s2:

                    st.metric(
                        "Estimated Severity",
                        result["severity_label"]
                    )

                st.progress(
                    min(
                        max(
                            result["severity_percent"] / 100,
                            0
                        ),
                        1
                    )
                )

                st.image(
                    result["severity_visual"],
                    caption="Red areas indicate estimated discolouration",
                    use_container_width=True
                )

            else:

                st.warning(
                    "Leaf area could not be identified reliably. "
                    "Severity estimate is unavailable."
                )

            st.info(
                "This experimental estimate may include natural leaf "
                "colour variations, shadows and lighting effects. "
                "It should not be treated as a validated disease measurement."
            )

            st.divider()

            st.subheader("🏆 Top 3 Predictions")

            top_indices = np.argsort(
                result["predictions"]
            )[-3:][::-1]

            for rank, idx in enumerate(top_indices, start=1):

                st.write(
                    f"**{rank}. {format_name(CLASS_NAMES[idx])}**"
                )

                st.progress(
                    float(result["predictions"][idx])
                )

                st.caption(
                    f'Confidence: {result["predictions"][idx] * 100:.2f}%'
                )

            st.divider()

            st.subheader("📄 Download Plant Health Report")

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
                label="Download PDF Report",
                data=pdf_data,
                file_name="AgriVision_Plant_Health_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )


# =====================================================
# MODEL ANALYTICS
# =====================================================

elif page == "Model Analytics":

    st.title("📊 Model Analytics")

    df = get_history()

    if df.empty:

        st.info(
            "No prediction history available yet. "
            "Analyse a plant image to generate analytics."
        )

    else:

        df["confidence"] = pd.to_numeric(
            df["confidence"],
            errors="coerce"
        )

        df = df.dropna(
            subset=["confidence"]
        )

        if df.empty:

            st.warning("No valid prediction records found.")

        else:

            st.subheader("Key Performance Indicators")

            k1, k2, k3, k4 = st.columns(4)

            with k1:

                st.metric(
                    "Total Predictions",
                    len(df)
                )

            with k2:

                st.metric(
                    "Average Confidence",
                    f'{df["confidence"].mean():.2f}%'
                )

            with k3:

                st.metric(
                    "Highest Confidence",
                    f'{df["confidence"].max():.2f}%'
                )

            with k4:

                st.metric(
                    "Unique Plants",
                    df["plant"].nunique()
                )

            st.divider()

            # CHART 1: PREDICTIONS BY PLANT

            st.subheader("🌿 Predictions by Plant")

            plant_counts = (
                df["plant"]
                .value_counts()
                .sort_values()
            )

            fig, ax = plt.subplots(figsize=(10, 5))

            ax.barh(
                plant_counts.index,
                plant_counts.values
            )

            ax.set_xlabel("Number of Predictions")
            ax.set_ylabel("Plant")
            ax.set_title("Predictions by Plant")
            ax.grid(axis="x", alpha=0.25)

            display_chart(fig)

            st.divider()

            # CHART 2: AVERAGE CONFIDENCE

            st.subheader("🎯 Average Confidence by Plant")

            confidence_by_plant = (
                df.groupby("plant")["confidence"]
                .mean()
                .sort_values()
            )

            fig, ax = plt.subplots(figsize=(10, 5))

            ax.barh(
                confidence_by_plant.index,
                confidence_by_plant.values
            )

            ax.set_xlabel("Average Confidence (%)")
            ax.set_ylabel("Plant")
            ax.set_title("Average Model Confidence by Plant")
            ax.set_xlim(0, 100)
            ax.grid(axis="x", alpha=0.25)

            display_chart(fig)

            st.divider()

            # CHART 3: DAILY ACTIVITY

            st.subheader("📈 Prediction Activity Over Time")

            activity_df = df.copy()

            activity_df["timestamp"] = pd.to_datetime(
                activity_df["timestamp"],
                errors="coerce"
            )

            activity_df = activity_df.dropna(
                subset=["timestamp"]
            )

            if activity_df.empty:

                st.warning(
                    "No valid date information found in prediction history."
                )

            else:

                activity_df["Date"] = (
                    activity_df["timestamp"].dt.floor("D")
                )

                daily_predictions = (
                    activity_df.groupby("Date")
                    .size()
                    .reset_index(name="Predictions")
                    .sort_values("Date")
                )

                all_dates = pd.date_range(
                    start=daily_predictions["Date"].min(),
                    end=daily_predictions["Date"].max(),
                    freq="D"
                )

                daily_predictions = (
                    daily_predictions
                    .set_index("Date")
                    .reindex(all_dates, fill_value=0)
                    .rename_axis("Date")
                    .reset_index()
                )

                daily_predictions["Predictions"] = (
                    daily_predictions["Predictions"].astype(int)
                )

                fig, ax = plt.subplots(figsize=(10, 5))

                ax.plot(
                    daily_predictions["Date"],
                    daily_predictions["Predictions"],
                    marker="o",
                    linewidth=2
                )

                ax.set_xlabel("Date")
                ax.set_ylabel("Number of Predictions")
                ax.set_title("Daily Prediction Activity")
                ax.grid(alpha=0.25)

                fig.autofmt_xdate()

                display_chart(fig)

                st.caption(
                    "Daily number of plant disease predictions."
                )

                st.dataframe(
                    daily_predictions,
                    use_container_width=True,
                    hide_index=True
                )

            st.divider()

            # CHART 4: DISEASE DISTRIBUTION

            st.subheader("🔍 Disease Distribution")

            disease_counts = (
                df["disease"]
                .value_counts()
                .sort_values()
            )

            fig, ax = plt.subplots(figsize=(10, 7))

            ax.barh(
                disease_counts.index.map(format_name),
                disease_counts.values
            )

            ax.set_xlabel("Number of Predictions")
            ax.set_ylabel("Disease")
            ax.set_title("Disease Distribution")
            ax.grid(axis="x", alpha=0.25)

            display_chart(fig)

            st.divider()

            # RECENT PREDICTIONS

            st.subheader("Recent Predictions")

            recent_df = df.head(10).copy()

            recent_df["disease"] = (
                recent_df["disease"].apply(format_name)
            )

            st.dataframe(
                recent_df,
                use_container_width=True,
                hide_index=True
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

    df = get_history()

    if df.empty:

        st.info("No prediction history found.")

    else:

        h1, h2, h3 = st.columns(3)

        with h1:

            st.metric(
                "Total Records",
                len(df)
            )

        with h2:

            st.metric(
                "Average Confidence",
                f'{df["confidence"].mean():.2f}%'
            )

        with h3:

            st.metric(
                "Plants Analysed",
                df["plant"].nunique()
            )

        st.divider()

        display_df = df.copy()

        display_df["disease"] = (
            display_df["disease"].apply(format_name)
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Export History as CSV",
            data=csv_data,
            file_name="AgriVision_Prediction_History.csv",
            mime="text/csv"
        )

        st.divider()

        st.subheader("Clear Prediction History")

        st.warning(
            "This will permanently delete all saved prediction records."
        )

        if st.button("🗑️ Clear All History"):

            clear_database()

            st.success("Prediction history cleared.")

            st.rerun()


# =====================================================
# ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.title("ℹ️ About AgriVision AI")

    st.write(
        "AgriVision AI is a plant disease detection project "
        "built using Deep Learning and Streamlit."
    )

    st.divider()

    st.subheader("Technology Stack")

    technologies = {

        "Python": "Core programming language",
        "TensorFlow / Keras": "Deep learning model",
        "MobileNetV2": "CNN architecture",
        "Streamlit": "Web application interface",
        "OpenCV": "Image processing and visualization",
        "NumPy": "Numerical operations",
        "Pandas": "Data analysis",
        "SQLite": "Permanent prediction history",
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
    5. Grad-CAM generates a model explanation heatmap.
    6. Experimental colour-based severity estimation is calculated.
    7. Prediction is saved in SQLite.
    8. User can download a PDF health report.
    """)

    st.divider()

    st.subheader("Important Limitations")

    st.write(
        "- The current model supports only its 38 trained PlantVillage categories."
    )

    st.write(
        "- It may give an incorrect prediction for plant species or diseases "
        "outside its training categories."
    )

    st.write(
        "- Grad-CAM is an explanation visualization, not an infected-area detector."
    )

    st.write(
        "- Severity estimation is experimental and has not been validated "
        "as an agricultural measurement."
    )

    st.info(
        "For reliable diagnosis and treatment decisions, consult an "
        "agricultural expert."
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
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
    """,
    unsafe_allow_html=True
)