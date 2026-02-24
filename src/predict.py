import os

# Deferred imports to prevent segmentation faults on certain Python 3.13 environments
# from preprocessing import preprocess_image

class SkinCancerPredictor:
    def __init__(self, model_path='models/skin_model.h5'):
        self.model_path = model_path
        self.model = None
        self._load_model()

    def _load_model(self):
        if os.path.exists(self.model_path):
            try:
                import tensorflow as tf
                self.model = tf.keras.models.load_model(self.model_path)
                print(f"Model loaded from {self.model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")
                print("Falling back to Simulation Mode.")
                self.model = None
        else:
            print(f"Warning: Model file not found at {self.model_path}")
            print("System will run in Simulation Mode (Mock Predictions).")
            self.model = None

    def predict(self, image_path):
        # Simulation Mode Logic
        if self.model is None:
            import random
            import time
            time.sleep(1) # Simulate processing time
            
            # Predict based on filename hint (for testing) or just random
            filename = os.path.basename(image_path).lower()
            if 'malignant' in filename or 'melanoma' in filename or 'carcinoma' in filename:
                prediction_prob = random.uniform(0.6, 0.95)
            elif 'benign' in filename or 'nevus' in filename:
                prediction_prob = random.uniform(0.05, 0.4)
            else:
                prediction_prob = random.random()
            
            result = "Malignant" if prediction_prob > 0.5 else "Benign"
            confidence = float(prediction_prob) if result == "Malignant" else float(1 - prediction_prob)
            
            return {
                "prediction": result,
                "confidence": round(confidence, 4),
                "probability": round(float(prediction_prob), 4),
                "mode": "Simulation (Mock)"
            }
        
        try:
            from preprocessing import preprocess_image
            import tensorflow as tf
            
            # Preprocess image
            processed_img = preprocess_image(image_path)
            
            # Prediction
            prediction_prob = self.model.predict(processed_img)[0][0]
            
            # Map prediction to class
            result = "Malignant" if prediction_prob > 0.5 else "Benign"
            confidence = float(prediction_prob) if result == "Malignant" else float(1 - prediction_prob)
            
            return {
                "prediction": result,
                "confidence": round(confidence, 4),
                "probability": round(float(prediction_prob), 4)
            }
        except Exception as e:
            return {"error": str(e)}

if __name__ == "__main__":
    # Test prediction (requires a test image)
    predictor = SkinCancerPredictor()
    # test_image = "data/test/melanoma/ISIC_0000029.jpg" # Example path
    # print(predictor.predict(test_image))
