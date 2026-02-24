import sys
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

# Add src to path to import ML modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from predict import SkinCancerPredictor

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# Configuration
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Initialize Predictor
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'skin_model.h5')
predictor = SkinCancerPredictor(model_path=MODEL_PATH)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    if file:
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        # Get prediction
        result = predictor.predict(file_path)
        
        # Clean up uploaded file if desired
        # os.remove(file_path)
        
        return jsonify(result)

@app.route('/metrics', methods=['GET'])
def get_metrics():
    metrics_path = '../models/evaluation_results.txt'
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            content = f.read()
        return jsonify({"metrics": content})
    else:
        # Fallback if model hasn't been evaluated yet
        return jsonify({"metrics": "Model evaluation results not yet available. Please run training and evaluation."})

@app.route('/', methods=['GET'])
def health_check():
    return jsonify({"status": "API is running", "model_loaded": predictor.model is not None})

if __name__ == '__main__':
    app.run(debug=True, port=5001)
