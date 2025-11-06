import joblib
import re
from nltk.corpus import stopwords
import nltk
from flask import Flask, render_template, request

# Initialize Flask app
app = Flask(__name__)

# Download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Load models and vectorizer
nb_model = joblib.load('models/naive_bayes_model.pkl')
lr_model = joblib.load('models/logistic_regression_model.pkl')
rf_model = joblib.load('models/random_forest_model.pkl')
vectorizer = joblib.load('models/tfidf_vectorizer.pkl')

# Function to clean text
def clean_text(text):
    text = re.sub(r'\W', ' ', text)
    text = text.lower()
    text = text.split()
    text = [word for word in text if word not in stop_words]
    return ' '.join(text)

# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Form page
@app.route('/form', methods=['GET', 'POST'])
def form():
    if request.method == 'POST':
        message = request.form.get('message')
        label = "Spam" if "offer" in message.lower() else "Not Spam"
        return render_template('form.html', message=message, label=label)
    return render_template('form.html')

# About Us page
@app.route('/aboutus')
def aboutus():
    return render_template('aboutus.html')

# Contact Us page
@app.route('/contactus')
def contactus():
    return render_template('contactus.html')

# Predict route
@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    cleaned_message = clean_text(message)
    data = vectorizer.transform([cleaned_message])

    # Predict using each model
    prediction_nb = nb_model.predict(data)
    result_nb = 'Spam' if prediction_nb[0] == 1 else 'Not Spam'

    prediction_lr = lr_model.predict(data)
    result_lr = 'Spam' if prediction_lr[0] == 1 else 'Not Spam'

    prediction_rf = rf_model.predict(data)
    result_rf = 'Spam' if prediction_rf[0] == 1 else 'Not Spam'

    # Combine model results
    result = {
        'Naive Bayes': result_nb,
        'Logistic Regression': result_lr,
        'Random Forest': result_rf
    }

    # Calculate overall verdict (majority voting)
    spam_count = list(result.values()).count('Spam')
    total_models = len(result)
    final_result = 'Spam' if spam_count > (total_models / 2) else 'Not Spam'

    # Render results page
    return render_template('result.html', message=message, result=result, final_result=final_result)

# Run app
if __name__ == '__main__':
    app.run(debug=True, port=5065)
