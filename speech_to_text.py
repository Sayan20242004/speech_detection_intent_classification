import whisper
import pickle

# Load Speech-to-Text model
speech_model = whisper.load_model("base")

# Load Intent Classification model
with open("intent_model.pkl", "rb") as f:
    intent_model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Convert speech to text
result = speech_model.transcribe("cab.mpeg")
text = result["text"]

# Predict intent
X = vectorizer.transform([text])
intent = intent_model.predict(X)[0]

print("Recognized Text:", text)
print("Predicted Intent:", intent)
