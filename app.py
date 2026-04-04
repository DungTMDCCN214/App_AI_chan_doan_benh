import os
import base64
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from PIL import Image
from io import BytesIO

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
MODEL_FOLDER = "models"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Cache model
model_cache = {}

# Label cho từng loại cây (bạn chỉnh theo model thật)
CLASS_NAMES = {
    "Cay_cam": ["thieu_dinh_duong", "benh_loet", "benh_da_dang", "la_khoe_manh"],
    "Cay_dua_hau": ["virus_kham", "benh_than_thu", "benh_suong_mai", "la_khoe_manh"],
    "Cay_xoai": ["ruoi_gay_u", "nam_bo_hong", "chet_dan", "bo_canh_cung_cat", "benh_than_thu", "benh_phan_trang", "benh_loet_do_vi_khuan", "la_khoe_manh"],
}

ADVICE = {
    "Benh vang la": "Bón phân vi lượng, kiểm tra đất",
    "Sau la": "Dùng thuốc trừ sâu sinh học",
    "Kho la": "Tưới nước đều",
    "Thoi re": "Giảm tưới nước, cải tạo đất",
    "Nam la": "Phun thuốc nấm",
    "La khoe": "Cây khỏe mạnh",
}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_model_cached(plant_type):
    if plant_type in model_cache:
        return model_cache[plant_type]

    model_path = os.path.join(MODEL_FOLDER, f"{plant_type}.keras")
    if not os.path.exists(model_path):
        return None

    model = load_model(model_path)
    model_cache[plant_type] = model
    return model


def preprocess_image(img):
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    plant_type = request.form.get("plant")

    if not plant_type:
        return jsonify({"error": "Vui lòng chọn loại cây trước"})

    model = load_model_cached(plant_type)
    if model is None:
        return jsonify({"error": f"Không tìm thấy model cho {plant_type}"})

    # Nhận file hoặc webcam
    file = request.files.get("file")
    image_data = request.form.get("image")

    if file:
        if not allowed_file(file.filename):
            return jsonify({"error": "File không hợp lệ"})
        img = Image.open(file.stream).convert("RGB")

    elif image_data:
        image_data = image_data.split(",")[1]
        img_bytes = base64.b64decode(image_data)
        img = Image.open(BytesIO(img_bytes)).convert("RGB")

    else:
        return jsonify({"error": "Vui lòng upload hoặc chụp ảnh"})

    img_array = preprocess_image(img)
    preds = model.predict(img_array)[0]

    class_names = CLASS_NAMES.get(plant_type, [])
    top3_idx = preds.argsort()[-3:][::-1]

    results = []
    for i in top3_idx:
        disease = class_names[i]
        results.append({
            "name": disease,
            "confidence": float(preds[i]),
            "advice": ADVICE.get(disease, "Không có thông tin")
        })

    return jsonify({
        "model": plant_type,
        "top1": results[0],
        "top3": results
    })


if __name__ == "__main__":
    app.run(debug=True)