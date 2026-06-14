import os
import io
import base64
import threading
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template

# Use LiteRT (TFLite) runtime to load the pre-trained model
import ai_edge_litert.interpreter as tflite

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'mnist_model.tflite')

class ModelManager:
    def __init__(self):
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self.status = "idle"  # idle, loading, ready, error
        self.error_message = ""
        self.lock = threading.Lock()
        self.progress = {
            "epoch": 0,
            "total_epochs": 5,
            "loss": 0.0,
            "accuracy": 0.0,
            "val_loss": 0.0,
            "val_accuracy": 0.0,
            "message": "Model not initialized"
        }

    def get_status(self):
        with self.lock:
            return {
                "status": self.status,
                "error": self.error_message,
                "progress": self.progress
            }

    def set_status(self, status, message="", error=""):
        with self.lock:
            self.status = status
            self.progress["message"] = message
            self.error_message = error

    def init_model(self):
        if os.path.exists(MODEL_PATH):
            try:
                self.set_status("loading", "Loading pre-trained TFLite model...")
                self.interpreter = tflite.Interpreter(model_path=MODEL_PATH)
                self.interpreter.allocate_tensors()
                
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                
                self.set_status("ready", "Model loaded successfully and is ready.")
                print("[ModelManager] Pre-trained TFLite model loaded.")
                return
            except Exception as e:
                print(f"[ModelManager] Error loading pre-trained TFLite model: {e}")
                self.set_status("error", "Error loading model", error=str(e))
        else:
            self.set_status("error", "Model file not found. Pre-trained TFLite model is required.", error="mnist_model.tflite is missing.")

    def predict(self, input_tensor):
        with self.lock:
            if self.status != "ready":
                raise ValueError("Model is not loaded.")
            
            self.interpreter.set_tensor(self.input_details[0]['index'], input_tensor)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
            return output_data[0]

manager = ModelManager()

def preprocess_canvas_image(base64_data):
    """
    Decodes drawing canvas image, crops it to content bounding box,
    resizes to fit 20x20 keeping aspect ratio, and centers in 28x28 pixel frame.
    Returns: (preprocessed_tensor, base64_preview_image)
    """
    # 1. Decode base64
    if ',' in base64_data:
        base64_data = base64_data.split(',')[1]
    
    img_bytes = base64.b64decode(base64_data)
    img = Image.open(io.BytesIO(img_bytes))
    
    # 2. Extract drawing stroke. Canvas will draw white on transparent background
    if 'A' in img.mode or img.mode == 'RGBA':
        # Blend canvas transparent background with black
        background = Image.new("RGBA", img.size, (0, 0, 0, 255))
        merged = Image.alpha_composite(background, img.convert("RGBA"))
        img_gray = merged.convert("L")
    else:
        img_gray = img.convert("L")
    
    # Check if image has a light background (drawn with black on white)
    # If so, invert it (MNIST needs white text on black background)
    arr = np.array(img_gray)
    if np.mean(arr) > 127:
        arr = 255 - arr
        img_gray = Image.fromarray(arr)
    
    # 3. Find digit bounding box (pixels thresholded above 15)
    non_zero = np.argwhere(arr > 15)
    if len(non_zero) == 0:
        # Canvas is empty or black
        empty_tensor = np.zeros((1, 28, 28, 1), dtype=np.float32)
        # Create a blank 28x28 png to return
        blank_img = Image.new("L", (28, 28), 0)
        buf = io.BytesIO()
        blank_img.save(buf, format="PNG")
        blank_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        return empty_tensor, blank_b64

    # Bounding Box
    ymin, xmin = non_zero.min(axis=0)
    ymax, xmax = non_zero.max(axis=0)
    
    # Crop the digit
    cropped = img_gray.crop((xmin, ymin, xmax, ymax))
    
    # 4. Resize cropped digit to fit in 20x20 box preserving aspect ratio
    w, h = cropped.size
    if w > h:
        new_w = 20
        new_h = max(1, int(20 * (h / w)))
    else:
        new_h = 20
        new_w = max(1, int(20 * (w / h)))
        
    resized_digit = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    # 5. Place centered on a new 28x28 black image (standard MNIST formatting)
    centered_img = Image.new("L", (28, 28), 0)
    offset_x = (28 - new_w) // 2
    offset_y = (28 - new_h) // 2
    centered_img.paste(resized_digit, (offset_x, offset_y))
    
    # Convert back to standard Base64 representation to show in frontend
    buf = io.BytesIO()
    centered_img.save(buf, format="PNG")
    preview_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    
    # 6. Normalize and reshape for Tensorflow
    final_arr = np.array(centered_img).astype("float32") / 255.0
    tensor = final_arr.reshape(1, 28, 28, 1)
    
    return tensor, preview_b64


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/model-status', methods=['GET'])
def model_status():
    return jsonify(manager.get_status())


@app.route('/retrain', methods=['POST'])
def retrain():
    return jsonify({"status": "error", "message": "On-server training is disabled in production."}), 400


@app.route('/predict', methods=['POST'])
def predict():
    status_info = manager.get_status()
    if status_info['status'] != 'ready':
        return jsonify({"error": "Model is not ready. Current status: " + status_info['status']}), 503
    
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({"error": "No image data provided"}), 400
        
        # Preprocess base64 canvas drawing
        input_tensor, preview_b64 = preprocess_canvas_image(data['image'])
        
        # Perform inference
        predictions = manager.predict(input_tensor)
        
        # Format prediction response
        probabilities = [float(p) for p in predictions]
        predicted_digit = int(np.argmax(probabilities))
        confidence = probabilities[predicted_digit]
        
        return jsonify({
            "success": True,
            "predicted_digit": predicted_digit,
            "confidence": confidence,
            "probabilities": probabilities,
            "preview_image": f"data:image/png;base64,{preview_b64}"
        })
        
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


# Start the background training check on load
with app.app_context():
    manager.init_model()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port, debug=False)
