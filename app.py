from flask import Flask, request, render_template, jsonify
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input
import numpy as np
from PIL import Image
import pickle

app = Flask(__name__)

try:
    models_dict = {
        "resnet": load_model('polypnet_model_updated.h5', custom_objects={'BatchNormalization': tf.keras.layers.BatchNormalization}),
        "knn": load_model('knn.h5', custom_objects={'BatchNormalization': tf.keras.layers.BatchNormalization}),
        "rf": pickle.load(open('rf_model.pkl', 'rb'))  
    }
except OSError as e:
    print(f"Error loading model: {e}")
    models_dict = {}

try:
    with open('pca_model.pkl', 'rb') as f:
        pca_model = pickle.load(f)
except OSError as e:
    print(f"Error loading PCA model: {e}")
    pca_model = None



classes = ['dyed-lifted-polyps', 'dyed-resection-margins', 'esophagitis', 'normal-cecum', 
           'normal-pylorus', 'normal-z-line', 'polyps', 'ulcerative-colitis']

def read_imagefile(file) -> Image.Image:
    return Image.open(file)

def predict(image: Image.Image, model):
    img = image.resize((256, 256))
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    preds = model.predict(x)[0]
    preds = preds.astype(float)
    return dict(zip(classes, preds))

def predict_pca(image: Image.Image, pca_model, rf_model):
    img = image.resize((32, 32))  
    x = img_to_array(img)
    x = x.flatten() 
    x = np.expand_dims(x, axis=0)
    x_pca = pca_model.transform(x)  
    prediction = rf_model.predict(x_pca) 
    predicted_class = classes[prediction[0]]
    return {"Prediction": predicted_class}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/models')
def models():
    return render_template('models.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/login')
def login():
    return render_template('login.html')

@app.route('/predict', methods=['POST', 'GET'])
def predict_image():
    if request.method == 'POST':
        file = request.files['file']
        model_name = request.form['model']
        img = read_imagefile(file)

        if model_name == "pca" and pca_model and 'rf' in models_dict:
            predictions = predict_pca(img, pca_model, models_dict['rf'])
        else:
            model = models_dict.get(model_name)
            if not model:
                return jsonify({"error": "Model not found"}), 400

            predictions = predict(img, model)
        return render_template('result.html', predictions=predictions, model_name=model_name)
    else:
        return render_template('predict.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
