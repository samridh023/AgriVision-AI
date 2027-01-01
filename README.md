🌿 AgriVision AI – Plant Disease Detection & Health Monitoring System

An AI-powered plant disease detection application built using Python, TensorFlow, MobileNetV2 and Streamlit. AgriVision AI helps users analyze plant leaf images, identify possible diseases and view plant health insights.

🚀 Features

* Plant Disease Detection: Classifies images into 38 PlantVillage categories.
* Image Upload & Camera: Analyze uploaded or captured leaf images.
* Top 3 Predictions: Displays the three most likely predictions with confidence scores.
* Grad-CAM Visualization: Provides a visual explanation of model predictions.
* Disease Care Suggestions: Displays basic recommendations for detected diseases.
* Disease Severity Estimate: Experimental image-colour-based severity estimation.
* Prediction History: Stores previous predictions using SQLite.
* Model Analytics Dashboard: Visualizes prediction trends and statistics.
* CSV Export: Export prediction history.
* PDF Health Reports: Generate downloadable plant health reports.

🛠️ Tech Stack

* Python
* TensorFlow / Keras
* MobileNetV2
* Streamlit
* OpenCV
* NumPy
* Pandas
* Altair
* SQLite
* ReportLab
* Pillow

📁 Project Structure

AgriVision-AI/
│
├── app/
│   ├── app.py
│   └── test_app.py
│
├── models/
│   ├── plant_disease_model.keras
│   └── plant_disease_model_repaired.keras
│
├── src/
│   ├── __init__.py
│   └── preprocessing.py
│
├── .gitignore
└── README.md

⚙️ Installation & Setup

1. Clone the repository

git clone https://github.com/samridh023/AgriVision-AI.git
cd AgriVision-AI

2. Create a virtual environment

python3 -m venv .venv

3. Activate the environment

Mac/Linux:

source .venv/bin/activate

Windows:

.venv\Scripts\activate

4. Install dependencies

pip install streamlit tensorflow numpy pandas opencv-python pillow altair reportlab pyarrow

5. Run the application

streamlit run app/app.py

The application will open in your browser.

🧠 Model Information

AgriVision AI uses a TensorFlow/Keras deep learning model based on MobileNetV2 for plant disease classification.

* Input image size: 160 × 160 pixels
* Output categories: 38
* Dataset category coverage: PlantVillage

⚠️ Limitations

* The current model supports only its 38 trained categories. It cannot reliably identify plants or diseases outside these categories.
* Grad-CAM is an explanation heatmap, not a disease segmentation mask.
* Severity estimation is experimental and based on image colour analysis; it is not a validated measurement of infected leaf area.
* Predictions should not replace professional agricultural diagnosis.

🔮 Future Improvements

* Support for more plant species and disease categories.
* Model training on more diverse real-world images.
* Improved disease severity estimation.
* Mobile application integration.
* Multilingual agricultural recommendations.

👨‍💻 Author

Samridh Gupta

B.Tech – Computer Science Engineering (AI)

GitHub: @samridh023

⸻

⭐ If you find this project useful, consider giving it a star!

## 📸 Application Screenshots

### Home Dashboard
![Home](screenshots/home.jpeg)

### Disease Detection
![Disease Detection](screenshots/disease_detection.jpeg)

### Grad-CAM Visualization
![Grad-CAM](screenshots/gradcam.jpeg)

### Model Analytics
![Analytics](screenshots/analytics.jpeg)
![Analytics](screenshots/analytics2.jpeg)
![Analytics](screenshots/analytics3.jpeg)
![Analytics](screenshots/analytics4.jpeg)
