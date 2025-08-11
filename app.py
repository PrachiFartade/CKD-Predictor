from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open('CKD.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get input data
    age = float(request.form['age'])
    blood_pressure = float(request.form['blood_pressure'])
    blood_urea = float(request.form['blood_urea'])
    serum_creatinine = float(request.form['serum_creatinine'])
    sodium = float(request.form['sodium'])
    potassium = float(request.form['potassium'])
    hemoglobin = float(request.form['hemoglobin'])
    packed_cell_volume = float(request.form['packed_cell_volume'])
    albumin = float(request.form['albumin'])

    input_features = [
        age, blood_pressure, blood_urea, serum_creatinine,
        sodium, potassium, hemoglobin, packed_cell_volume, albumin
    ]

    # Predict
    prediction = model.predict([input_features])[0]
    result = "CKD Detected" if prediction == 1 else "No CKD Detected"

    # Show detailed report
    return render_template('report.html',
                           age=age,
                           blood_pressure=blood_pressure,
                           blood_urea=blood_urea,
                           serum_creatinine=serum_creatinine,
                           sodium=sodium,
                           potassium=potassium,
                           hemoglobin=hemoglobin,
                           packed_cell_volume=packed_cell_volume,
                           albumin=albumin,
                           prediction=result)
if __name__ == "__main__":
    app.run(debug=True)
