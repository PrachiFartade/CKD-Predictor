from flask import Flask, render_template, request
import numpy as np # type: ignore
import pickle


app = Flask(__name__)   # initializing a flask app
model = pickle.load(open('CKD.pkl' , 'rb'))   # loading the saved model

@app.route('/')   # route to display the home page
def home():
    return render_template('index.html')   # rendering the home page


