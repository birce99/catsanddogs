from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from ultralytics import YOLO
from PIL import Image, ImageDraw
import numpy as np
import io
import base64

app = Flask(__name__)

MODEL_PATH = "cat_dog_model.h5"
model = load_model(MODEL_PATH)
IMG_SIZE = (150, 150)
CLASS_NAMES = ["Cat", "Dog", "Other"]

detector = YOLO("yolov8n.pt")
ANIMAL_CLASS_IDS = {15, 16}


def prepare_image(pil_image):
    img = pil_image.convert("RGB").resize(IMG_SIZE)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def classify(pil_image):
    img_array = prepare_image(pil_image)
    prediction = model.predict(img_array)[0]
    class_idx = int(np.argmax(prediction))
    label = CLASS_NAMES[class_idx]
    confidence = float(prediction[class_idx])
    return label, confidence


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image was sent"}), 400

    file = request.files["image"]
    image_bytes = file.read()

    try:
        pil_image = Image.open(io.BytesIO(image_bytes))

        results = detector(pil_image, verbose=False)[0]
        box = None
        best_conf = -1
        for b in results.boxes:
            cls_id = int(b.cls[0])
            conf = float(b.conf[0])
            if cls_id in ANIMAL_CLASS_IDS and conf > best_conf:
                best_conf = conf
                box = b.xyxy[0].tolist()

        if box is not None:
            img_w, img_h = pil_image.size
            x1, y1, x2, y2 = box
            x1, x2 = sorted([x1, x2])
            y1, y2 = sorted([y1, y2])
            box_w = x2 - x1
            box_h = y2 - y1
            
            padding_x = int(box_w * 0.15)
            padding_y = int(box_h * 0.15)
            x1 = max(0, min(int(x1) - padding_x, img_w - 1))
            y1 = max(0, min(int(y1) - padding_y, img_h - 1))
            x2 = max(x1 + 1, min(int(x2) + padding_x, img_w))
            y2 = max(y1 + 1, min(int(y2) + padding_y, img_h))
            box = [x1, y1, x2, y2]
            crop = pil_image.crop((x1, y1, x2, y2))
            label, confidence = classify(crop)
        else:
            label, confidence = classify(pil_image)

        annotated = pil_image.copy()
        if box is not None:
            draw = ImageDraw.Draw(annotated)
            draw.rectangle(box, outline=(0, 200, 0), width=6)
            draw.text((box[0] + 8, max(box[1] - 28, 0)), label, fill=(0, 200, 0))

        buffer = io.BytesIO()
        annotated.save(buffer, format="JPEG")
        annotated_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        return jsonify({
            "label": label,
            "confidence": round(confidence * 100, 2),
            "box_found": box is not None,
            "annotated_image": f"data:image/jpeg;base64,{annotated_b64}"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
