import os
import base64
import uuid
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

from predict import predict_disease

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Từ điển bệnh tạm thời sau thay bằng sql
ADVICE = {
    "Benh_loet_do_vi_khuan": "Cắt bỏ cành bệnh, phun thuốc gốc Đồng (Copper).",
    "Benh_than_thu": "Phun thuốc trừ nấm (Mancozeb, Propineb), đảm bảo vườn thông thoáng.",
    "La_khoe": "Cây khỏe mạnh, tiếp tục duy trì chế độ chăm sóc hiện tại.",
    "thieu_dinh_duong": "Bón bổ sung phân bón lá vi lượng, kiểm tra lại độ pH của đất.",
    "dom_den": "Sử dụng thuốc diệt nấm phổ rộng, gom và đốt lá bệnh rụng dưới gốc.",

}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/")
def index():
    # Render giao diện web
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    plant_type = request.form.get("plant")

    if not plant_type:
        return jsonify({"status": "error", "message": "Vui lòng chọn loại cây trước"})

    file = request.files.get("file")
    image_data = request.form.get("image")

    filepath = ""

    try:
        filename = str(uuid.uuid4()) + ".jpg"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

        if file and allowed_file(file.filename):
            file.save(filepath)

        elif image_data:
            image_data = image_data.split(",")[1]
            img_bytes = base64.b64decode(image_data)
            with open(filepath, "wb") as f:
                f.write(img_bytes)
                
        else:
            return jsonify({"status": "error", "message": "Vui lòng upload hoặc chụp ảnh"})

      
        result = predict_disease(filepath, plant_type)


        if result.get("status") == "success":
            disease_name = result["disease"]
            
            result["advice"] = ADVICE.get(disease_name, "Đang cập nhật phương pháp điều trị cho bệnh này.")
            
           
            formatted_result = {
                "model": plant_type,
                "top1": {
                    "name": result["disease"],
                    "confidence": result["confidence"],
                    "advice": result["advice"]
                }
            }
            return jsonify(formatted_result)
        else:
           
            return jsonify(result)

    except Exception as e:
        return jsonify({"status": "error", "message": f"Lỗi hệ thống: {str(e)}"})

    finally:
      
        if filepath and os.path.exists(filepath):
            os.remove(filepath)

if __name__ == "__main__":
    app.run(debug=True)