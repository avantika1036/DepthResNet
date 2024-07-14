from flask import Flask, request, jsonify, render_template
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input
import numpy as np
from PIL import Image

app = Flask(__name__)


model = load_model('polypnet_model_updated.h5', custom_objects={'BatchNormalization': tf.keras.layers.BatchNormalization})


classes = ['dyed-lifted-polyps', 'dyed-resection-margins', 'esophagitis', 'normal-cecum', 
           'normal-pylorus', 'normal-z-line', 'polyps', 'ulcerative-colitis']

def read_imagefile(file) -> Image.Image:
    return Image.open(file)

def predict(image: Image.Image):
    img = image.resize((256, 256))
    x = img_to_array(img)  
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    preds = model.predict(x)[0]
    preds = preds.astype(float) 
    return dict(zip(classes, preds))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods = ['POST'])
def predict_image():
    file = request.files['file']
    img = read_imagefile(file)
    predictions = predict(img)
    return jsonify(predictions)

if __name__ == "__main__":
    app.run(debug = True, port = 5001)

