# Flask wrapper around the fortuna model
from flask import Flask, request, render_template
import os

from fortuna_model import FortunaModel

# file path to trained model file
MODEL_JSON =  "model_fortuna.json"

# Creates the Flask app object
app = Flask(__name__)

# Creates a new FortunaModel object, with the numbers from the model_fortuna.json
model = FortunaModel.load(MODEL_JSON)


@app.route('/', methods=['GET', 'POST'])
def home():

    yhat = None
    if request.method == 'POST':

        # Reads values from the web forms
        k1 = float(request.form['k1'])
        k2 = float(request.form['k2'])
        step_m = float(request.form['step_m'])

        # Extracts a list of rows [[k1,k2,step_m]]
        yhat = model.predict([[k1, k2, step_m]])[0]

    # Renders the HTML
    return render_template("index.html", yhat=yhat, model_loaded=os.path.exists(MODEL_JSON))

app.run()