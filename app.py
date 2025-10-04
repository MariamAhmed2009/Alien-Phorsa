from flask import Flask, request, render_template, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

# تحميل الموديل
model, le = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()  # قراءة JSON من الـ AJAX
    features = ['orbital_period', 'transit_duration', 'planetary_radius', 'stellar_temp', 'stellar_mass']
    
    input_data = [[data[feat] for feat in features]]
    df = pd.DataFrame(input_data, columns=features)
    
    # تنبؤ
    prediction = model.predict(df)
    result = le.inverse_transform(prediction)[0]
    
    return jsonify({'prediction': result})

if __name__ == "__main__":
    app.run(debug=True)
