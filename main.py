from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load('laptop_model_joblib')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/predict')
def predict_page():
    return render_template('project.html')


@app.route('/predict', methods=['POST'])
def predict():

    brand = request.form['brand']
    ram = int(request.form['ram'])
    ssd = int(request.form['ssd'])
    hdd = int(request.form['hdd'])
    graphic = int(request.form['graphic'])
    touchscreen = int(request.form['touchscreen'])
    msoffice = int(request.form['msoffice'])
    weight = int(request.form['weight'])

    data = [[brand, ram, ssd, hdd, graphic, touchscreen, msoffice, weight]]

    prediction = model.predict(data)

    return render_template('project.html', prediction=prediction[0])


if __name__ == '__main__':
    app.run(debug=True)