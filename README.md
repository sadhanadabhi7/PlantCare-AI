# 🌱 PlantCare AI
### AI-Based Plant Disease Detection and Smart Plant Care System

PlantCare AI is an AI-powered web application that detects plant diseases from leaf images and provides disease information and care recommendations.

Users can upload a plant leaf image, receive a disease prediction with a confidence score, and view information in English, Gujarati, and Hindi.

## ✨ Features

- AI-based plant disease detection.
- Upload plant leaf images for prediction.
- Disease prediction with confidence score.
- Disease symptoms, causes, and treatment recommendations.
- Multilingual support (English, Gujarati, Hindi).
- User registration and login.
- Password hashing for user security.
- Prediction history.
- Responsive web interface.

## 🛠️ Technologies Used

- Python
- Flask
- TensorFlow / Keras
- MobileNetV2
- HTML, CSS, JavaScript
- SQLite
- Flask-SQLAlchemy
- Pillow
- NumPy
- OpenCV

## 🤖 Model Information

- Architecture: MobileNetV2
- Input Image Size: 224 × 224
- Number of Classes: 25
- Model File: `fine_tuned_best_model.keras`
- Confidence Threshold: 60%

## 📊 Model Evaluation

### PlantVillage Test Dataset

| Metric | Result |
|---|---:|
| Test Images | 4,730 |
| Accuracy | 96.68% |
| Loss | 0.1025 |

### PlantDoc External Evaluation

| Metric | Result |
|---|---:|
| Selected Test Images | 131 |
| Mapped Classes | 15 |
| Correct Predictions | 35 |
| Incorrect Predictions | 96 |
| Accuracy | 26.72% |

**Note:** PlantDoc evaluation shows that model performance decreases on external images. Differences in image backgrounds, lighting, leaf conditions, and dataset characteristics can affect predictions. Therefore, predictions should be treated as AI-based assistance, not a guaranteed diagnosis.

## 📁 Project Structure

```text
PlantCare_AI/
│
├── app.py
├── requirements.txt
├── download_dataset.py
├── .gitignore
├── README.md
│
├── data/
│   └── disease_info.json
│
├── model/
│   ├── fine_tuned_best_model.keras
│   └── class_names.json
│
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── evaluate_plantdoc.py
│   ├── predict.py
│   ├── preprocess_dataset.py
│   └── plot_results.py
│
├── reports/
│   ├── graphs/
│   ├── results/
│   └── plantdoc_results/
│
├── templates/
│   ├── index.html
│   ├── login.html
│   ├── register.html
│   ├── result.html
│   └── history.html
│
└── static/
    └── uploads/

⚙️ Installation and Setup

1. Clone the Repository
git clone YOUR_GITHUB_REPOSITORY_URL
cd PlantCare_AI

2. Create a Virtual Environment
python -m venv .venv

3. Activate the Environment
.venv\Scripts\activate

4. Install Dependencies
pip install -r requirements.txt

5. Run the Application
python app.py

📂 Dataset

The model was trained using the PlantVillage dataset.

PlantDoc was used for external evaluation.

Dataset files are not included in this repository because of their size.

🔮 Future Enhancements

- Improve prediction accuracy on real-world images.
- Add support for more plant species and diseases.
- Improve external dataset performance.
- Deploy the application online.
- Add more plant care recommendations.

👩‍💻 Project Information

Project Name: PlantCare AI
Project Type: MCA Minor Project
Domain: Artificial Intelligence and Machine Learning


---

*Developed as an AI-based plant disease detection and smart plant care system.*
