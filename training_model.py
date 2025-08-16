import re
import pickle
from collections import defaultdict, Counter
from sklearn.metrics import precision_score, recall_score, f1_score

def preprocess_text(text):
    
    text = text.lower()
    words = re.findall(r'\b[a-z]+\b', text)
    return words

def train_markov_chain(text):
    words = preprocess_text(text)
    markov_chain = defaultdict(Counter)
    for i in range(len(words) - 2):
        current_bigram = (words[i], words[i + 1])
        next_word = words[i + 2]
        markov_chain[current_bigram][next_word] += 1
    return markov_chain

def save_model(model, filename):
    with open(filename, 'wb') as model_file:
        pickle.dump(model, model_file)

def read_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        return file.read()

def print_markov_chain(markov_chain):
    for bigram, next_words in markov_chain.items():
        print(f"{bigram}:")
        for next_word, count in next_words.items():
            print(f"  {next_word} -> {count}")

def evaluate_markov_chain(markov_chain, text):
    words = preprocess_text(text)
    true_words = []
    predicted_words = []

    for i in range(len(words) - 2):
        current_bigram = (words[i], words[i + 1])
        next_word = words[i + 2]
        true_words.append(next_word)
        if current_bigram in markov_chain and markov_chain[current_bigram]:
            predicted_next_word = markov_chain[current_bigram].most_common(1)[0][0]
            predicted_words.append(predicted_next_word)
        else:
            predicted_words.append(None)

    accuracy = sum(1 for i in range(len(predicted_words)) if predicted_words[i] == true_words[i]) / len(true_words)
    precision = precision_score(true_words, predicted_words, average='macro', zero_division=0)
    recall = recall_score(true_words, predicted_words, average='macro', zero_division=0)
    f1 = f1_score(true_words, predicted_words, average='macro', zero_division=0)

    return accuracy, precision, recall, f1


file_path = 'test_data1.txt'  
text = read_file(file_path)
markov_chain = train_markov_chain(text)
print_markov_chain(markov_chain)  
save_model(markov_chain, 'markov_model.pkl')


accuracy, precision, recall, f1 = evaluate_markov_chain(markov_chain, text)
print(f"Model accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")

print("Model and tokenizer saved successfully!")
