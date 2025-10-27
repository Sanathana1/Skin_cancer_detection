import os
import numpy as np
from flask import Flask, request, jsonify, render_template_string
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import io

# Initialize the Flask application
app = Flask(__name__)

# --- Model Loading ---
# Load your trained .h5 model
# MAKE SURE 'model.h5' is in the same directory as this app.py file
MODEL_PATH = 'model.h5' 
try:
    model = load_model(MODEL_PATH)
    print(f"Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# --- Image Preprocessing ---
def preprocess_image(img_stream):
    """
    Preprocesses the uploaded image to the format your model expects.
    - Resizes to (224, 224) - typical for skin models (ResNet, DenseNet).
    - Converts to a NumPy array.
    - Normalizes pixel values to [0, 1].
    - Expands dimensions to create a batch of 1.
    """
    try:
        # Use PIL to open the image stream
        img = Image.open(img_stream)
        
        # Ensure image is in RGB format
        if img.mode != 'RGB':
            img = img.convert('RGB')
            
        # Resize the image
        img = img.resize((224, 224))
        
        # Convert to numpy array
        img_array = image.img_to_array(img)
        
        # Normalize the image (scale pixel values to [0, 1])
        img_array = img_array / 255.0
        
        # Expand dimensions to match model's expected input shape (1, 224, 224, 3)
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    except Exception as e:
        print(f"Error in preprocessing: {e}")
        return None

# --- Routes ---

@app.route('/', methods=['GET'])
def home():
    """Renders a simple HTML page with an upload form."""
    # This HTML is served directly from the Python file for simplicity.
    return render_template_string('''
    <!doctype html>
    <title>AI Skin Lesion Classifier</title>
    <h1 style="font-family: sans-serif;">Upload an Image for Skin Lesion Analysis</h1>
    <form method=post action="/predict" enctype=multipart/form-data>
      <input type=file name=file>
      <input type=submit value=Upload>
    </form>
    ''')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles the image upload and returns a prediction."""
    
    if model is None:
        return jsonify({'error': 'Model is not loaded. Check server logs.'}), 500

    # Check if a file was posted
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    
    file = request.files['file']
    
    # Check if the file is empty
    if file.filename == '':
        return jsonify({'error': 'No file selected for uploading'}), 400

    if file:
        try:
            # Read the file stream
            img_stream = io.BytesIO(file.read())
            
            # Preprocess the image
            processed_img = preprocess_image(img_stream)
            
            if processed_img is None:
                return jsonify({'error': 'Could not process image'}), 400

            # Make a prediction
            prediction = model.predict(processed_img)
            
            # --- Format the Prediction ---
            # This part DEPENDS on your model's output.
            # 1. If your model outputs a single number (binary classification, sigmoid):
            prediction_value = float(prediction[0][0])
            result = {
                'prediction_score': prediction_value,
                'class': 'Malignant' if prediction_value > 0.5 else 'Benign' 
                # ^^^ ADJUST 0.5 threshold if needed
            }
            
            # 2. If your model outputs multiple numbers (categorical, softmax):
            # (Uncomment the code below and delete the code above if this is your case)
            
            # prediction_list = prediction[0].tolist()
            # predicted_class_index = int(np.argmax(prediction[0]))
            # class_names = ['Class1', 'Class2', 'Class3'] # <-- MUST EDIT with your class names
            # result = {
            #     'predictions': prediction_list,
            #     'predicted_class_index': predicted_class_index,
            #     'predicted_class_name': class_names[predicted_class_index]
            # }

            return jsonify(result)

        except Exception as e:
            return jsonify({'error': f'An error occurred: {str(e)}'}), 500

# --- Main ---
# This is the part that runs the server.
# host='0.0.0.0' makes it accessible from your public IP.
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
