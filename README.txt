==============================
Dynamic AI Chatbot Setup Guide
==============================

1️⃣ Project Structure

dynamic-chatbot/
│
├─ src/
│   ├─ train_intents.py         # Script to train or retrain your chatbot model
│   ├─ predict_intent.py        # Script to run the chatbot
│   ├─ intents.json             # Your intents file (patterns, responses, tags)
│
├─ models/
│   └─ intent_model/            # Trained model and tokenizer will be saved here
│
├─ requirements.txt             # All required Python packages
└─ README.txt                   # This file

---

2️⃣ Step 1: Setup Python Environment

# Open terminal / PowerShell in the project folder
python -m venv venv
# Activate virtual environment
# Windows
.\venv\Scripts\activate
# Mac/Linux
source venv/bin/activate

---

3️⃣ Step 2: Install Required Packages

pip install --upgrade pip
pip install -r requirements.txt

---

4️⃣ Step 3: Prepare Intents

# Edit src/intents.json to add your intents
# Example format:
{
  "intents": [
    {
      "tag": "greet",
      "patterns": ["hello", "hi", "hey"],
      "responses": ["Hi there!", "Hello!", "Hey!"]
    },
    {
      "tag": "weather_query",
      "patterns": ["what's the weather", "weather today", "weather in London"],
      "responses": ["Checking the weather for you..."]
    },
    {
      "tag": "news_query",
      "patterns": ["news", "latest news", "tell me the news"],
      "responses": ["Here’s the latest news..."]
    }
  ]
}

---

5️⃣ Step 4: Train the Model

# Run the training script
cd src
python train_intents.py

# ✅ This will:
# - Tokenize your patterns
# - Train DistilBERT for intent classification
# - Save model + tokenizer to ../models/intent_model
# - Save label_map.json to ../models/intent_model

---

6️⃣ Step 5: Run the Chatbot

# Make sure your trained model exists in ../models/intent_model
python predict_intent.py

# Example interaction:
You: hello
Chatbot (greet, confidence=0.85): Hi there!

You: what's the weather in Mumbai?
Chatbot (weather_query, confidence=0.62): The current weather in Mumbai is clear sky with temperature 32°C.

You: news
Chatbot (news_query, confidence=0.60): 1. Headline 1
2. Headline 2
3. Headline 3

# Type 'quit' to exit

---

7️⃣ Step 6: Adding New Intents

1. Open `intents.json` and add new intent objects.
2. Retrain the model using `train_intents.py`.
3. Run chatbot again.

---

8️⃣ Notes:

- For live weather updates, replace `WEATHER_API_KEY` in `predict_intent.py` with your OpenWeatherMap API key.
- For live news updates, replace `NEWS_API_KEY` with your NewsAPI key.
- Ensure internet connection is active for live APIs.
- You can expand `predict_intent.py` to handle APIs like jokes, stocks, or quotes similarly.

---

9️⃣ Recommended Next Steps:

- Expand intents.json with more patterns and responses.
- Add external APIs (jokes, stocks, quotes, etc.).
- Optionally deploy on Streamlit / Flask for a web interface.
