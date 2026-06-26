import whisper
import pickle
import sounddevice as sd
from scipy.io.wavfile import write
import time

# Load models
speech_model = whisper.load_model("base")

with open("intent_model.pkl", "rb") as f:
    intent_model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

fs = 16000
seconds = 4

print("Voice assistant started. Speak anytime...")

while True:

    print("\nListening...")

    audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1)
    sd.wait()

    write("temp.wav", fs, audio)

    # Speech to text
    result = speech_model.transcribe("temp.wav")
    text = result["text"]

    if text.strip() == "":
        continue

    print("Recognized Text:", text)

    # Intent prediction
    X = vectorizer.transform([text])
    intent = intent_model.predict(X)[0]

    print("Predicted Intent:", intent)

    time.sleep(1)