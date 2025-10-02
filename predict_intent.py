import json
import requests
import torch
from datetime import datetime
import re
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# -----------------
# Paths to model/data
# -----------------
MODEL_PATH = "../models/intent_model"
INTENTS_PATH = "intents.json"
LABEL_MAP_PATH = "../models/intent_model/label_map.json"

# -----------------
# Load model/tokenizer
# -----------------
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)

with open(LABEL_MAP_PATH) as f:
    label_map = json.load(f)
label_map = {int(k): v for k, v in label_map.items()}

with open(INTENTS_PATH) as f:
    intents = json.load(f)
intent_responses = {intent["tag"]: intent["responses"] for intent in intents["intents"]}

# -----------------
# API Keys
# -----------------
NEWS_API_KEY = "436ffa9278fd47e4b8329bbd0e31deec"
WEATHER_API_KEY = "0f06b840d97547b1bf0190620252909"

# -----------------
# Helper functions
# -----------------
def get_weather(city="London"):
    WEATHER_API_KEY = "0f06b840d97547b1bf0190620252909"
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}&units=metric"
    response = requests.get(url).json()
    if response.get("cod") != 200:
        return "Sorry, I couldn't get the weather right now."
    weather_desc = response["weather"][0]["description"]
    temp = response["main"]["temp"]
    return f"The current weather in {city} is {weather_desc} with a temperature of {temp}°C."

def get_news(country="us", num=5): 
    NEWS_API_KEY = "436ffa9278fd47e4b8329bbd0e31deec"
    url = f"https://newsapi.org/v2/top-headlines?country={country}&apiKey={NEWS_API_KEY}"
    response = requests.get(url).json()
    if response.get("status") != "ok":
        return "Sorry, I couldn't fetch the news right now."
    articles = response["articles"][:num]
    return "\n".join([f"{i+1}. {a['title']}" for i, a in enumerate(articles)])

def get_time(city=None):
    now = datetime.now()
    return f"The current time is {now.strftime('%H:%M:%S')}."

def get_joke():
    url = "https://official-joke-api.appspot.com/random_joke"
    try:
        response = requests.get(url).json()
        return f"{response['setup']} ... {response['punchline']}"
    except:
        return "I couldn’t fetch a joke right now."

def calculate_expression(expression):
    try:
        # Extract only numbers and operators
        expression = re.sub(r"[^0-9+\-*/().]", "", expression)
        result = eval(expression)
        return f"The result is {result}"
    except:
        return "Sorry, I couldn’t calculate that."

# -----------------
# Main intent predictor
# -----------------
def predict_intent(user_input):
    inputs = tokenizer(user_input, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    predicted_class_idx = torch.argmax(outputs.logits, dim=1).item()
    predicted_intent = label_map[predicted_class_idx]

    confidence = torch.softmax(outputs.logits, dim=1)[0][predicted_class_idx].item()

    # Handle intents
    if predicted_intent == "weather_query":
        return predicted_intent, confidence, get_weather("Mumbai")  # later → extract city dynamically
    elif predicted_intent == "news_query":
        return predicted_intent, confidence, get_news()
    elif predicted_intent == "time_query":
        return predicted_intent, confidence, get_time()
    elif predicted_intent == "joke_query":
        return predicted_intent, confidence, get_joke()
    elif predicted_intent == "calculate":
        return predicted_intent, confidence, calculate_expression(user_input)
    else:
        responses = intent_responses.get(predicted_intent, ["I don't understand."])
        return predicted_intent, confidence, responses[0]

# -----------------
# Chat Loop
# -----------------
print("Dynamic AI Chatbot (type 'quit' to exit)")
while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break
    intent, conf, response = predict_intent(user_input)
    print(f"Chatbot ({intent}, confidence={conf:.2f}): {response}")
