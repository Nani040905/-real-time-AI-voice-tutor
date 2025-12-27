import tkinter as tk
import threading
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
import tempfile
import os
from dotenv import load_dotenv
import speech_recognition as sr
import pyttsx3
from google import genai
from prompts import ROLEPLAY_PROMPTS

# Load env
load_dotenv()

# Gemini
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# TTS
tts = pyttsx3.init()
tts.setProperty("rate", 165)

# Speech recognizer
recognizer = sr.Recognizer()

# GUI
root = tk.Tk()
root.title("AI Voice Tutor (Python)")
root.geometry("420x320")

mode_var = tk.StringVar(value="Chat")
status_var = tk.StringVar(value="Idle")
roleplay_var = tk.StringVar(value="Teacher")

def speak(text):
    tts.say(text)
    tts.runAndWait()

def record_audio(seconds=4, fs=16000):
    status_var.set("Recording...")
    audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype="int16")
    sd.wait()
    return audio, fs

def listen_and_respond():
    try:
        audio, fs = record_audio()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            wav.write(f.name, fs, audio)
            audio_path = f.name

        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
            user_text = recognizer.recognize_google(audio_data)

        status_var.set(f"You said: {user_text}")

        if mode_var.get() == "Roleplay":
            system_prompt = ROLEPLAY_PROMPTS.get(
                roleplay_var.get(), "You are an AI."
            )
        else:
            system_prompt = "You are a helpful AI tutor."

        prompt = f"""
SYSTEM:
{system_prompt}

USER:
{user_text}
"""

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        ai_text = response.text
        status_var.set("AI speaking...")
        speak(ai_text)
        status_var.set("Idle")

    except Exception as e:
        status_var.set(f"Error: {e}")

def start():
    threading.Thread(target=listen_and_respond, daemon=True).start()

# UI
tk.Label(root, text="AI Voice Tutor", font=("Arial", 14)).pack(pady=10)

tk.Radiobutton(root, text="Free Chat", variable=mode_var, value="Chat").pack()
tk.Radiobutton(root, text="Roleplay", variable=mode_var, value="Roleplay").pack()

tk.OptionMenu(root, roleplay_var, *ROLEPLAY_PROMPTS.keys()).pack(pady=5)

tk.Button(root, text="🎤 Speak (4 sec)", command=start, height=2).pack(pady=10)

tk.Label(root, textvariable=status_var, wraplength=380).pack(pady=10)

root.mainloop()
