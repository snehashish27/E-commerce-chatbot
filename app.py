import streamlit as st
import json
import pickle
import nltk
from nltk.stem import WordNetLemmatizer
import random
import re
from sklearn.feature_extraction.text import TfidfVectorizer


def my_tokenizer(text):
    lemmatizer = WordNetLemmatizer()
    ignore_words = ['?', '!', '.', ',']
    return [lemmatizer.lemmatize(w.lower()) for w in nltk.word_tokenize(text) if w not in ignore_words]


try:
    model = pickle.load(open('model.pkl', 'rb'))
    vect = pickle.load(open('vectorizer.pkl', 'rb'))
    classes = pickle.load(open('classes.pkl', 'rb'))
    with open('intents.json') as f:
        intents = json.load(f)
except (FileNotFoundError, AttributeError) as e:
    st.error(f"Error loading model files: {e}. Please ensure 'training.py' was run successfully and you have the correct file names.")
    st.stop()

def predict_intent(sentence):
    vector = vect.transform([sentence])
    result = model.predict(vector)[0]
    return result

def get_responses(intent_tag, sentence):
    for intent in intents['intents']:
        if intent['tag'] == intent_tag:
            return random.choice(intent['responses'])
    return "Sorry, I don't understand."

st.set_page_config(page_title="SAARTHI - E-Commerce Chatbot", page_icon="🛍️", layout="centered")
with st.sidebar:
    st.markdown("<h1 style='color:#4CAF50;'>🛍️ SAARTHI</h1>", unsafe_allow_html=True)
    st.markdown("Your Personal E-Commerce Support Assistant")
st.title("SAARTHI")
st.markdown("## Your personal E-commerce support")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("What can I help you with?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            
            if 'awaiting_return_details' not in st.session_state:
                st.session_state.awaiting_return_details = False
            
            bot_response = ""
            
            if st.session_state.awaiting_return_details:
                bot_response = "Thank you. Your return request has been submitted. You will receive an email shortly with return instructions."
                st.session_state.awaiting_return_details = False
            
            else:
                intent_tag = predict_intent(prompt)
                
                if intent_tag == 'track_order':
                    order_number_match = re.search(r'#(\d+)', prompt)
                    if order_number_match:
                        order_number = order_number_match.group(1)
                        bot_response = f"Checking on your order #{order_number}... It is currently in transit."
                    else:
                        bot_response = "Please provide a valid order number so I can check for you."
                
                elif intent_tag == 'product_search':
                    search_term_match = re.search(r'(phone|sneakers|laptop|headphones|mouse)', prompt, re.IGNORECASE)
                    if search_term_match:
                        search_term = search_term_match.group(1)
                        st.markdown(f"I can help with that! Here are some of our latest {search_term} models:")
                        st.dataframe({'Name': [f'Product A {search_term}', f'Product B {search_term}'], 'Price': ['$100', '$200']})
                        bot_response = f"Product search for {search_term}"
                    else:
                        bot_response = "What kind of product are you looking for?"

                elif intent_tag == 'customer_service':
                    st.markdown("I'm connecting you to a live agent now.")
                    st.button("Click here to start a live chat")
                    bot_response = "Live chat initiated"

                elif intent_tag == 'returns':
                    bot_response = get_responses(intent_tag, prompt)
                    if "order number" in bot_response:
                        st.session_state.awaiting_return_details = True
                    
                elif intent_tag == 'payment_issues':
                    st.markdown("I'm sorry to hear you're having trouble with your payment. Here are some options:")
                    st.info("1. **Verify your card details** and try again.")
                    st.info("2. **Contact your bank** to approve the transaction.")
                    st.info("3. Try an **alternate payment method.**")
                    st.button("Contact a Live Agent")
                    bot_response = "Provided payment issue resolution steps."

                elif intent_tag == 'delivery_time':
                    if "faster" in prompt.lower() or "expedited" in prompt.lower():
                        bot_response = "Expedited shipping options are available at checkout. Standard shipping is 3-5 business days."
                    else:
                        bot_response = "Our standard shipping takes 3-5 business days. You can also check the estimated delivery date on your order page."
                
                else:
                    bot_response = get_responses(intent_tag, prompt)

            if bot_response and not bot_response.startswith(("Product search", "Live chat initiated", "Provided payment issue resolution", "Awaiting return")):
                st.markdown(bot_response)

    st.session_state.messages.append({"role": "assistant", "content": bot_response})
