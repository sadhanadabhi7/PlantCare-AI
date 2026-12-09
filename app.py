
import os
import re
import json
import uuid
import numpy as np
import tensorflow as tf

from datetime import timedelta
from flask import Flask, render_template, request, redirect, url_for, session
from tensorflow import keras
from PIL import Image

from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash

# Flask application
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY")

if not app.secret_key:
    raise RuntimeError("SECRET_KEY environment variable is not set.")

# Database configuration
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///plantcare.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# User Model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)

    predictions = db.relationship(
        "PredictionHistory",
        backref="user",
        lazy=True
    )


# Prediction History Model
class PredictionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id"),
        nullable=False
    )
    disease = db.Column(db.String(150), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    image_path = db.Column(db.String(255), nullable=False)
    date = db.Column(
        db.DateTime,
        default=db.func.current_timestamp()
    )


# Configuration
MODEL_PATH = "model/fine_tuned_best_model.keras"
CLASS_PATH = "model/class_names.json"

IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 60

app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# GPU memory configuration
gpus = tf.config.list_physical_devices("GPU")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# Load trained model
model = keras.models.load_model(MODEL_PATH)

# Load class names
with open(CLASS_PATH, "r") as file:
    class_names = json.load(file)

# Load disease information
with open("data/disease_info.json", "r", encoding="utf-8") as file:
    disease_info = json.load(file)

# User Registration
@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = (request.form.get("name") or "").strip()
        email = (request.form.get("email") or "").lower().strip()
        password = request.form.get("password") or ""

        # Check empty fields
        if not name or not email or not password:
            return render_template(
                "register.html",
                error="All fields are required."
            )

        # Validate email format
        email_pattern = r"^[\w\.-]+@[\w\.-]+\.\w+$"

        if not re.match(email_pattern, email):
            return render_template(
                "register.html",
                error="Please enter a valid email address."
            )

        # Validate password length
        if len(password) < 8:
            return render_template(
                "register.html",
                error="Password must be at least 8 characters long."
            )

        # Check existing user
        existing_user = User.query.filter_by(email=email).first()

        if existing_user:
            return render_template(
                "register.html",
                error="Email already registered."
            )

        # Hash password
        hashed_password = generate_password_hash(password)

        new_user = User(
            name=name,
            email=email,
            password=hashed_password
        )

        db.session.add(new_user)
        db.session.commit()

        return redirect(url_for("login"))

    return render_template("register.html")

# User Login
@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = (request.form.get("email") or "").lower().strip()
        password = request.form.get("password") or ""

        # Check empty fields
        if not email or not password:
            return render_template(
                "login.html",
                error="Email and password are required."
            )

        # Validate email format
        email_pattern = r"^[\w\.-]+@[\w\.-]+\.\w+$"

        if not re.match(email_pattern, email):
            return render_template(
                "login.html",
                error="Please enter a valid email address."
            )

        # Find user
        user = User.query.filter_by(email=email).first()

        # Verify password
        if user and check_password_hash(user.password, password):

            session["user_id"] = user.id
            session["user_name"] = user.name

            return redirect(url_for("home"))

        return render_template(
            "login.html",
            error="Invalid email or password."
        )

    return render_template("login.html")

# User Logout
@app.route("/logout")
def logout():

    session.pop("user_id", None)
    session.pop("user_name", None)

    return redirect(url_for("home"))


# Prediction History
@app.route("/history")
def history():

    if "user_id" not in session:
        return redirect(url_for("login"))

    records = PredictionHistory.query.filter_by(
        user_id=session["user_id"]
    ).order_by(
        PredictionHistory.date.desc()
    ).all()

    print("DATABASE TIME:", records[0].date if records else "No records")

    return render_template(
        "history.html",
        records=records,
        timedelta=timedelta
    )

# Create Database Tables
with app.app_context():
    db.create_all()

    old_records = PredictionHistory.query.all()

    for record in old_records:
        if record.image_path.startswith("static/uploads\\"):
            record.image_path = record.image_path.replace(
                "static/uploads\\",
                "uploads/"
            )
        elif record.image_path.startswith("static/uploads/"):
            record.image_path = record.image_path.replace(
                "static/",
                "",
                1
            )

    db.session.commit()
# Home page
@app.route("/")
def home():

    language = request.args.get("language", "en")

    if language not in ["en", "gu", "hi"]:
        language = "en"

    error = session.pop("error", None)

    return render_template(
        "index.html",
        language=language,
        error=error
    )


# Disease prediction
@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        session["error"] = "Please upload a leaf image."
        return redirect(url_for("home"))

    file = request.files["file"]
    language = request.form.get("language", "en")

    if language not in ["en", "gu", "hi"]:
        language = "en"

    if file.filename == "":
        session["error"] = "No image selected."
        return redirect(url_for("home", language=language))

    try:
        # Read and process image
        image = Image.open(file.stream).convert("RGB")
        image = image.resize((IMG_SIZE, IMG_SIZE))

        image_array = np.array(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)[0]

        top_5 = np.argsort(predictions)[-5:][::-1]

        print("\nTop 5 Predictions:")
        for i in top_5:
            print(class_names[i], ":", round(float(predictions[i]) * 100, 2), "%")

        predicted_index = int(np.argmax(predictions))
        confidence = float(predictions[predicted_index]) * 100

        # Confidence check
        if confidence < CONFIDENCE_THRESHOLD:
            session["error"] = (
                "Unable to identify the disease confidently. "
                "Please try another clear leaf image."
            )
            return redirect(url_for("home", language=language))

        # Format disease name
        disease = class_names[predicted_index]
        disease = disease.replace("___", " - ")
        disease = disease.replace("_", " ")

        # Check disease information
        all_info = disease_info.get(disease, {})

        if language not in all_info:
            raise ValueError("Disease information not found.")

        info = all_info[language]

        # Save uploaded image
        filename = uuid.uuid4().hex + ".jpg"

        upload_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        image.save(upload_path, format="JPEG")

        # Store result in session
        session["result"] = {
            "disease": disease,
            "confidence": round(confidence, 2),
            "image_path": upload_path,
            "language": language
        }

        # Save prediction history for logged-in user
        if "user_id" in session:
            history_record = PredictionHistory(
                user_id=session["user_id"],
                disease=disease,
                confidence=round(confidence, 2),
                image_path=f"uploads/{filename}"
            )
            db.session.add(history_record)
            db.session.commit()

        # Open separate result page
        return redirect(url_for("result"))

    except Exception as e:
        print("Prediction Error:", e)

        session["error"] = (
            "Unable to process this image. Please upload a valid image."
        )

        return redirect(url_for("home", language=language))


# Prediction result page
@app.route("/result")
def result():

    result_data = session.get("result")

    if not result_data:
        return redirect(url_for("home"))

    language = request.args.get(
        "language",
        result_data["language"]
    )

    if language not in ["en", "gu", "hi"]:
        language = "en"

    disease = result_data["disease"]

    all_info = disease_info.get(disease, {})

    info = all_info.get(language)

    if not info:
        return redirect(url_for("home", language=language))

    return render_template(
        "result.html",
        prediction=info["name"],
        confidence=result_data["confidence"],
        image_path=result_data["image_path"],
        info=info,
        language=language
    )


if __name__ == "__main__":
    app.run(debug=False)
