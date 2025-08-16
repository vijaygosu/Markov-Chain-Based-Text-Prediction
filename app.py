from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

def load_model(filename):
    with open(filename, 'rb') as model_file:
        return pickle.load(model_file)

def predict_next_word(model, current_word):
    if current_word in model:
        likely_words = model[current_word]
        return likely_words.most_common(1)[0][0] if likely_words else ""
    return ""

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    markov_model = load_model('templates\markov__model.pkl')
    current_text = request.form['text']
    last_word = current_text.strip().split()[-1] if current_text.strip() else ''
    suggestion = predict_next_word(markov_model, last_word)
    return suggestion

if __name__ == '__main__':
    app.run(debug=True)
    
