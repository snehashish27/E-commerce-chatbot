# 🛒 SAATHI:AI-Powered E-Commerce Chatbot

A machine learning-based customer support chatbot designed to automate interactions for e-commerce platforms. Built with **Python**, **Scikit-Learn**, and **NLTK**, this bot uses Natural Language Processing (NLP) to classify user intents and provide context-aware responses.

## 🧠 How It Works (Technical approach)

Unlike basic rule-based bots, this project utilizes a supervised machine learning pipeline:

1.  **Text Preprocessing:** Uses `NLTK` for tokenization and lemmatization (reducing words to their base roots).
2.  **Feature Extraction:** Implements **TF-IDF (Term Frequency-Inverse Document Frequency)** to convert text data into numerical vectors.
3.  **Classification:** a **Support Vector Classifier (SVC)** with a linear kernel is trained to categorize user queries into specific intents.
4.  **Prediction:** The model predicts the intent tag (e.g., `track_order`, `returns`) and retrieves a randomized response from the JSON dataset.

## 🚀 Key Features

The chatbot is currently trained to handle the following customer scenarios:
* **📦 Order Tracking:** Checks status and asks for order numbers.
* **🔍 Product Search:** Assists users in finding specific items (electronics, sneakers, etc.).
* **↩️ Returns & Refunds:** Explains policies and initiates return processes.
* **💳 Payment Support:** Troubleshoots declined cards and payment issues.
* **🚚 Delivery Info:** Provides shipping estimates and delivery timeframes.
* **📞 Live Agent Handoff:** Recognizes when a user needs human assistance.

## 🛠️ Tech Stack

* **Language:** Python 3.x
* **Machine Learning:** Scikit-Learn (SVC, TfidfVectorizer)
* **NLP:** NLTK (WordNetLemmatizer, Punkt)
* **Data Structure:** JSON (for intent storage)
* **Serialization:** Pickle (to save/load trained models)

## 📂 Project Structure

```text
├── app.py             # Main application script to run the bot
├── training.py        # ML pipeline: loads data, trains SVC model, saves .pkl files
├── intents.json       # Dataset containing patterns and responses
├── requirements.txt   # List of python dependencies
├── model.pkl          # Trained SVC model (generated)
├── vectorizer.pkl     # Fitted TF-IDF vectorizer (generated)
└── classes.pkl        # List of unique intent tags (generated)

```

## 🔧 Installation & Setup

### 1. Clone the Repository

```bash
git clone [https://github.com/YOUR_USERNAME/ecommerce-chatbot.git](https://github.com/YOUR_USERNAME/ecommerce-chatbot.git)
cd ecommerce-chatbot

```

### 2. Create Virtual Environment

```bash
# Windows
python -m venv myenv
myenv\Scripts\activate

# Mac/Linux
python3 -m venv myenv
source myenv/bin/activate

```

### 3. Install Dependencies

```bash
pip install -r requirements.txt

```

### 4. Train the Model

If you modify `intents.json`, you must run the training script to update the model.

```bash
python training.py

```

*Output: "training done"*

### 5. Run the Chatbot

```bash
python app.py

```

## 📝 Customization

You can easily teach the bot new tricks by editing `intents.json`.

**Example:** To add a "Store Hours" feature, add this object to the JSON list:

```json
{
  "tag": "hours",
  "patterns": ["When are you open?", "What are your store hours?", "Closing time"],
  "responses": ["We are open Monday to Friday, 9am to 6pm EST."]
}

```

*Note: Always run `python training.py` after saving changes to the JSON file.*

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

## 📄 License

[MIT](https://choosealicense.com/licenses/mit/)

```

```
