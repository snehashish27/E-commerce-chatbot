import json
import pickle
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC

nltk.download('wordnet')
nltk.download('punkt')
nltk.download('punkt_tab')

with open('intents.json') as file:
    intents = json.load(file)
lemmatizer = WordNetLemmatizer()
def my_tokenizer(text):
    ignore_words = ['?', '!', '.', ',']
    return [lemmatizer.lemmatize(w.lower()) for w in nltk.word_tokenize(text) if w not in ignore_words]

all_patterns = []
all_tags = []


for intent in intents['intents']:
    for pattern in intent['patterns']:
        all_patterns.append(pattern)
        all_tags.append(intent['tag'])

vect = TfidfVectorizer(
    tokenizer=my_tokenizer,
    stop_words='english',
    max_features=1000
)


X = vect.fit_transform(all_patterns)
Y = all_tags
model = SVC(kernel='linear', probability=True)
model.fit(X, Y)


pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(vect, open('vectorizer.pkl', 'wb'))
pickle.dump(list(set(Y)), open('classes.pkl', 'wb'))

print("training done")
