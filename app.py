from flask import Flask, request, render_template, jsonify
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input
import numpy as np
from PIL import Image

app = Flask(__name__)

models_dict = {
    "resnet": load_model('polypnet_model.h5', custom_objects={'BatchNormalization': tf.keras.layers.BatchNormalization}),
    # "knn": load_model('knn.h5', custom_objects={'BatchNormalization': tf.keras.layers.BatchNormalization})
}

classes = ['dyed-lifted-polyps', 'dyed-resection-margins', 'esophagitis', 'normal-cecum', 
           'normal-pylorus', 'normal-z-line', 'polyps', 'ulcerative-colitis']

def read_imagefile(file) -> Image.Image:
    return Image.open(file)

def predict(image: Image.Image, model):
    img = image.resize((224, 224))
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    preds = model.predict(x)[0]
    preds = preds.astype(float)
    return dict(zip(classes, preds))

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
        model = models_dict.get(model_name)

        if not model:
            return jsonify({"error": "Model not found"}), 400

<<<<<<< HEAD
        predictions = predict(img, model)
        return render_template('result.html', predictions=predictions)
    else:
        return render_template('predict.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
=======
    predictions = predict(img, model)
    return render_template('result.html', predictions=predictions)

if __name__ == "__main__":
    app.run(debug=True, port=5002)


if __name__ == '__main__':
    app.run(debug=True)
>>>>>>> 9c267f9db7cd18dddb7732645abda2227ea62d5c
