from keras.models import load_model

class_names = ['dyed-lifted-polyps', 'dyed-resection-margins', 'esophagitis', 'normal-cecum', 'normal-pylorus', 'normal-z-line', 'polyps', 'ulcerative-colitis']
from keras.applications import ResNet50
import numpy as np
import cv2
import pandas as pd
resnet = ResNet50(weights='imagenet', pooling='avg')

resnet.save('polypnet_model.h5')
resnet = load_model('polypnet_model.h5')
resnet.make_predict_function()

from flask import Flask, render_template, request

app = Flask(__name__)

# MODEL_PATH = 'polypnet_model.h5'
# 
# model = load_model(MODEL_PATH)
# model._make_predict_function()

# from keras.applications.resnet50 import ResNet50
# model = ResNet50(weights = 'imagenet')
# model.save('')

# def model_predict(img_path, model):
    # img = image.load_img(img_path, target_size = (256, 256))
    # 
    # x = image.img_to_array(img)
    # x = np.expand(x, axis =0)
    # x = preprocess_input(x, mode='caffe')
    # preds = model_predict(x)
    # return preds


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

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']

    #file.save(f'uploads/{file.filename}')
    file.save("img.jpg")
    image = cv2.imread("img.jpg")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224))
    #image = np.reshape(image, (1, 1, 224, 224, 3))
    image = np.expand_dims(image, axis=0)
    pred = resnet.predict(image)
    output = class_names[np.argmax(pred)]

    # preds = model_predict(file, model)
# 
    # pred_class = decode_predictions(preds, top =1)
    # result = str(pred_class)
    # return result

    return  f'Prediction: {{output}}'


if __name__ == '__main__':
    app.run(debug=True)
