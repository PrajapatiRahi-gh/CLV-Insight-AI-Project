
from flask import Flask, render_template, request, send_file
import pandas as pd
import numpy as np
import joblib
import os
from io import BytesIO

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FOLDER = os.path.join(BASE_DIR, 'models')

model = joblib.load(MODEL_FOLDER + '/final_clv_model.pkl')
scaler = joblib.load(MODEL_FOLDER + '/scaler.pkl')
label_encoder = joblib.load(MODEL_FOLDER + '/label_encoder.pkl')
error_margin = float(joblib.load(MODEL_FOLDER + '/error_margin.pkl'))

rfm_options = [str(value) for value in label_encoder.classes_]


def prepare_customer_data(total_quantity, avg_order_value, rfm_score):

    rfm_score = str(rfm_score)

    if rfm_score not in rfm_options:
        raise ValueError("Please select a valid RFM customer segment.")

    if len(rfm_score) != 3 or not rfm_score.isdigit():
        raise ValueError("Invalid RFM score.")

    r_score = int(rfm_score[0])
    f_score = int(rfm_score[1])
    m_score = int(rfm_score[2])

    encoded_score = label_encoder.transform([rfm_score])[0]

    customer_data = pd.DataFrame([{
        'TotalQuantity': float(total_quantity),
        'AvgOrderValue': float(avg_order_value),
        'LogTotalQuantity': np.log1p(float(total_quantity)),
        'R_Score': r_score,
        'F_Score': f_score,
        'M_Score': m_score,
        'RFM_Score_Encoded': encoded_score
    }])

    return customer_data


@app.route('/')
def home():
    return render_template(
        'index.html',
        rfm_options=rfm_options
    )


@app.route('/predict', methods=['POST'])
def predict():

    try:
        total_quantity = float(request.form['total_quantity'])
        avg_order_value = float(request.form['avg_order_value'])
        rfm_score = request.form['rfm_score']

        if total_quantity <= 0 or avg_order_value <= 0:
            raise ValueError("Please enter values greater than zero.")

        customer_data = prepare_customer_data(
            total_quantity,
            avg_order_value,
            rfm_score
        )

        scaled_data = scaler.transform(customer_data)

        prediction = float(model.predict(scaled_data)[0])

        lower_bound = max(0, prediction - error_margin)
        upper_bound = prediction + error_margin

        return render_template(
            'index.html',
            rfm_options=rfm_options,
            prediction=prediction,
            lower_bound=lower_bound,
            upper_bound=upper_bound
        )

    except Exception as error:
        return render_template(
            'index.html',
            rfm_options=rfm_options,
            error=str(error)
        )


@app.route('/batch', methods=['POST'])
def batch_predict():

    try:
        uploaded_file = request.files.get('file')

        if uploaded_file is None or uploaded_file.filename == '':
            raise ValueError("Please select a CSV file.")

        if not uploaded_file.filename.lower().endswith('.csv'):
            raise ValueError("Only CSV files are supported.")

        data = pd.read_csv(uploaded_file)

        required_columns = [
            'TotalQuantity',
            'AvgOrderValue',
            'RFM_Score'
        ]

        missing_columns = [
            column for column in required_columns
            if column not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                "Missing CSV columns: " + ", ".join(missing_columns)
            )

        if data.empty:
            raise ValueError("The uploaded CSV file is empty.")

        if data[required_columns].isnull().any().any():
            raise ValueError("Please remove missing values from the CSV.")

        data['RFM_Score'] = data['RFM_Score'].astype(str).str.strip()

        if not data['RFM_Score'].isin(rfm_options).all():
            raise ValueError(
                "The CSV contains an RFM score not found in the training data."
            )

        if (data['TotalQuantity'] <= 0).any():
            raise ValueError("TotalQuantity must be greater than zero.")

        if (data['AvgOrderValue'] <= 0).any():
            raise ValueError("AvgOrderValue must be greater than zero.")

        encoded_scores = label_encoder.transform(data['RFM_Score'])

        prediction_data = pd.DataFrame({
            'TotalQuantity': data['TotalQuantity'].astype(float),
            'AvgOrderValue': data['AvgOrderValue'].astype(float),
            'LogTotalQuantity': np.log1p(
                data['TotalQuantity'].astype(float)
            ),
            'R_Score': data['RFM_Score'].str[0].astype(int),
            'F_Score': data['RFM_Score'].str[1].astype(int),
            'M_Score': data['RFM_Score'].str[2].astype(int),
            'RFM_Score_Encoded': encoded_scores
        })

        scaled_data = scaler.transform(prediction_data)

        data['Predicted_CLV'] = np.maximum(
            model.predict(scaled_data), 0
        )
        data['Lower_Estimate'] = np.maximum(
            0,
            data['Predicted_CLV'] - error_margin
        )
        data['Upper_Estimate'] = np.maximum(
            0,
            data['Predicted_CLV'] + error_margin
        )

        output = BytesIO()
        data.to_csv(output, index=False)
        output.seek(0)

        return send_file(
            output,
            mimetype='text/csv',
            as_attachment=True,
            download_name='CLV_Prediction_Results.csv'
        )

    except Exception as error:
        return render_template(
            'index.html',
            rfm_options=rfm_options,
            error=str(error)
        )


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
