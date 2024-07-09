from flask import Flask, render_template, request, redirect, send_from_directory
import os

app = Flask(__name__)

@app.route('/')
def index():

    return render_template('index.html')

@app.route('/uploads', methods=['POST'])
def upload():
    file = request.files['file']

    if file:
        file.save(f'uploads/{file.filename}')

    return redirect('/')


if __name__ == '__main__':
    app.run(debug=True)