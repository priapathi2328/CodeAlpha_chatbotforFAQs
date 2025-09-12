# Install required libraries
!pip install nltk scikit-learn numpy pandas
import nltk
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import re
import string

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')
# Sample FAQ dataset - you can replace this with your own FAQs
faq_data = {
    "questions": [
        "What is your return policy?",
        "How long does shipping take?",
        "Do you offer international shipping?",
        "How can I track my order?",
        "What payment methods do you accept?",
        "How do I create an account?",
        "Can I change my order after placing it?",
        "What should I do if I receive a damaged product?",
        "Do you have a physical store?",
        "How can I contact customer service?"
    ],
    "answers": [
        "We offer a 30-day return policy on all unused items with original packaging.",
        "Standard shipping takes 3-5 business days. Express shipping is available for 1-2 day delivery.",
        "Yes, we ship to over 50 countries worldwide. International shipping rates apply.",
        "You can track your order using the tracking number sent to your email after shipment.",
        "We accept credit cards, PayPal, Apple Pay, and Google Pay.",
        "Click on 'Sign Up' at the top right corner and follow the registration process.",
        "Orders can be modified within 1 hour of placement by contacting our support team.",
        "Please contact us within 48 hours with photos of the damaged product for a replacement or refund.",
        "We are an online-only retailer but have partner stores in major cities. Check our store locator.",
        "You can reach us via email at support@company.com or call our helpline at 1-800-123-4567."
    ]
}

# Create a DataFrame
faq_df = pd.DataFrame(faq_data)
print("FAQ Dataset:")
print(faq_df)

def preprocess_text(text):
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    # Stemming
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(word) for word in tokens]
    
    # Join tokens back to string
    return ' '.join(tokens)

# Preprocess all questions
faq_df['processed_questions'] = faq_df['questions'].apply(preprocess_text)
print("\nProcessed Questions:")
print(faq_df[['questions', 'processed_questions']])

# Initialize TF-IDF Vectorizer
vectorizer = TfidfVectorizer()

# Fit and transform the processed questions
tfidf_matrix = vectorizer.fit_transform(faq_df['processed_questions'])
print(f"\nTF-IDF Matrix Shape: {tfidf_matrix.shape}")

def find_best_match(user_question):
    # Preprocess the user's question
    processed_question = preprocess_text(user_question)
    
    # Transform the user's question using the fitted vectorizer
    user_tfidf = vectorizer.transform([processed_question])
    
    # Calculate cosine similarity
    similarities = cosine_similarity(user_tfidf, tfidf_matrix)
    
    # Get the index of the most similar question
    best_match_index = np.argmax(similarities)
    best_match_score = similarities[0, best_match_index]
    
    # Return the best match and its similarity score
    return best_match_index, best_match_score

# Test the function
test_question = "How can I return a product?"
match_index, match_score = find_best_match(test_question)
print(f"\nTest Question: '{test_question}'")
print(f"Best Match: '{faq_df['questions'][match_index]}'")
print(f"Similarity Score: {match_score:.4f}")
print(f"Answer: {faq_df['answers'][match_index]}")

def faq_chatbot():
    print("FAQ Chatbot: Hello! I can answer questions about our products and services.")
    print("Type 'quit' to exit the chat.\n")
    
    while True:
        user_input = input("You: ")
        
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("FAQ Chatbot: Goodbye! Have a great day!")
            break
        
        if user_input.strip() == "":
            print("FAQ Chatbot: Please ask a question.")
            continue
        
        # Find the best matching FAQ
        match_index, match_score = find_best_match(user_input)
        
        # Set a threshold for similarity score
        if match_score > 0.2:  # You can adjust this threshold
            print(f"FAQ Chatbot: {faq_df['answers'][match_index]}")
            print(f"(Similarity score: {match_score:.4f})")
        else:
            print("FAQ Chatbot: I'm sorry, I don't have an answer for that question.")
            print("Please contact our customer support for further assistance.")
        
        print()  # Empty line for better readability

# Run the chatbot
faq_chatbot()

def advanced_faq_chatbot():
    print("Advanced FAQ Chatbot: Hello! How can I help you today?")
    print("Type 'quit' to exit the chat.\n")
    
    while True:
        user_input = input("You: ")
        
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("Advanced FAQ Chatbot: Thank you for chatting with us. Goodbye!")
            break
        
        if user_input.strip() == "":
            print("Advanced FAQ Chatbot: Please ask a question.")
            continue
        
        # Find the best matching FAQ
        match_index, match_score = find_best_match(user_input)
        
        # Different responses based on confidence level
        if match_score > 0.6:
            print(f"Advanced FAQ Chatbot: {faq_df['answers'][match_index]}")
        elif match_score > 0.3:
            print(f"Advanced FAQ Chatbot: I think you're asking about: {faq_df['questions'][match_index]}")
            print(f"Answer: {faq_df['answers'][match_index]}")
        elif match_score > 0.2:
            print(f"Advanced FAQ Chatbot: I'm not entirely sure, but this might help:")
            print(f"Question: {faq_df['questions'][match_index]}")
            print(f"Answer: {faq_df['answers'][match_index]}")
        else:
            print("Advanced FAQ Chatbot: I'm sorry, I don't have information about that.")
            print("Please contact our customer support at support@company.com for assistance.")
        
        print(f"(Confidence: {match_score:.4f})")
        print()  # Empty line for better readability

# Run the advanced chatbot
advanced_faq_chatbot()

import pickle
import joblib

# Save the vectorizer and FAQ data
def save_model():
    model_data = {
        'vectorizer': vectorizer,
        'faq_df': faq_df
    }
    joblib.dump(model_data, 'faq_model.pkl')
    print("Model saved successfully!")

# Load the model
def load_model():
    try:
        model_data = joblib.load('faq_model.pkl')
        return model_data['vectorizer'], model_data['faq_df']
    except:
        print("No saved model found. Using current model.")
        return vectorizer, faq_df

# Save the model
save_model()

# Load the model (for demonstration)
loaded_vectorizer, loaded_faq_df = load_model()
print("Model loaded successfully!")

# Test with various questions
test_questions = [
    "How do I return something?",
    "What's your shipping policy?",
    "Do you ship to other countries?",
    "Where is my order?",
    "How can I pay?",
    "I need to create an account",
    "I want to change my order",
    "The product arrived broken",
    "Do you have a store I can visit?",
    "I need to talk to someone"
]

print("Testing various questions:\n")
for question in test_questions:
    match_index, match_score = find_best_match(question)
    print(f"Q: {question}")
    print(f"A: {faq_df['answers'][match_index]}")
    print(f"Score: {match_score:.4f}\n")
