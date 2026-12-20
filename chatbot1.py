import datetime
import difflib
import json
import os
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd
import speech_recognition as sr

# ==========================================================
# 1. SETTINGS (Edit these anytime in VS Code!)
# ==========================================================
KNOWLEDGE_FILE = Path(__file__).with_name("belbari_knowledge.json")
TEXT_MODE = False          # Set True to type questions in terminal instead of using mic
SILENCE_THRESHOLD = 150    # Skip Google API if mic audio RMS is below this (saves latency)
OUTPUT_DEVICE_NAME = "TS-012"  # Bluetooth speaker name (or None for Windows default)
SPEECH_RATE = 0            # Windows TTS speed (-10 slow to 10 fast, 0 is normal)

# Optional Arduino USB Serial Port (e.g., "COM3"). Leave as None if not using serial LEDs/servo.
ARDUINO_PORT = None
ARDUINO_BAUD = 9600

STOPWORDS = {
    "a", "an", "and", "are", "about", "can", "do", "for", "how", "i",
    "in", "is", "it", "me", "my", "of", "on", "please", "tell", "the",
    "to", "what", "where", "which", "who", "you", "your",
}


# ==========================================================
# 2. KNOWLEDGE BASE INDEXER (Single Source: belbari_knowledge.json)
# ==========================================================
def _tokenize(text):
    """Extract lowercase alphanumeric tokens excluding common stopwords."""
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    filtered = tokens - STOPWORDS
    return filtered or tokens


class KnowledgeBase:
    """Loads, indexes, and searches belbari_knowledge.json."""

    def __init__(self, path):
        self.path = Path(path)
        self.location = "Belbari 11, Laxmimarga, Morang, Koshi Province, Nepal."
        self.mayors = {}
        self.ward_chiefs = {}
        self.index = []
        self.reload()

    def reload(self):
        """Load JSON data and pre-tokenize entries for fast matching."""
        if not self.path.exists():
            print(f"Warning: {self.path.name} not found.")
            return False

        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"Warning: Could not parse {self.path.name}: {exc}")
            return False

        self.location = data.get("location", {}).get("current", self.location)
        self.mayors = {k.lower(): v for k, v in data.get("mayors", {}).items()}
        self.ward_chiefs = {str(k): v for k, v in data.get("ward_chiefs", {}).items()}

        self.index = []
        for entry in data.get("entries", []):
            answer = entry.get("answer", "").strip()
            if not answer:
                continue
            tags = [
                (tag.lower().strip(), _tokenize(tag))
                for tag in entry.get("tags", [])
                if tag.strip()
            ]
            self.index.append((tags, _tokenize(answer), answer))
        return True

    def search(self, query):
        """Return best matching answer from indexed entries, or None."""
        query_clean = query.lower().strip()
        query_tokens = _tokenize(query_clean)
        if not query_tokens:
            return None

        best_score = 0.0
        best_answer = None

        for tags, ans_tokens, answer in self.index:
            entry_score = 0.0

            for tag_lower, tag_tokens in tags:
                if tag_lower in query_clean:
                    entry_score = max(entry_score, 0.78 + min(len(tag_lower) / 45.0, 0.22))
                elif tag_tokens:
                    overlap = len(query_tokens & tag_tokens) / len(tag_tokens)
                    fuzzy = difflib.SequenceMatcher(None, query_clean, tag_lower).ratio()
                    entry_score = max(entry_score, overlap * 0.72 + fuzzy * 0.28)

            if ans_tokens:
                ans_overlap = len(query_tokens & ans_tokens) / len(query_tokens)
                entry_score = max(entry_score, ans_overlap * 0.60)

            if entry_score > best_score:
                best_score = entry_score
                best_answer = answer

        return best_answer if best_score >= 0.45 else None


# ==========================================================
# 3. OPTIONAL ARDUINO SERIAL SYNC (LED / Servo Robot Face)
# ==========================================================
class ArduinoLink:
    """Optional USB serial helper to drive Arduino LEDs/servo."""

    def __init__(self, port, baud):
        self.conn = None
        if not port:
            return
        try:
            import serial  # pip install pyserial

            self.conn = serial.Serial(port, baud, timeout=1)
            print(f"Connected to Arduino on {port}")
        except Exception as exc:
            print(f"Arduino serial not connected ({exc}). Continuing without Arduino.")

    def send(self, state):
        if self.conn is not None:
            try:
                self.conn.write(f"{state}\n".encode("utf-8"))
            except Exception:
                pass

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass


# ==========================================================
# 4. VOICE ENGINE (Bluetooth Speaker + Microphone)
# ==========================================================
kb = KnowledgeBase(KNOWLEDGE_FILE)
arduino = ArduinoLink(ARDUINO_PORT, ARDUINO_BAUD)
recognizer = sr.Recognizer()


def _find_output_device(name_hint):
    """Find matching output device index (prefers MME/DirectSound over WDM-KS)."""
    if not name_hint:
        return None
    hint = name_hint.lower()
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0 and hint in dev["name"].lower():
            return idx
    return None


OUTPUT_DEVICE_ID = _find_output_device(OUTPUT_DEVICE_NAME)


def _synthesize_to_wav(text, wav_path):
    """Use built-in Windows SpeechSynthesizer to render text to a WAV file."""
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Rate = [int]$env:CHATBOT_RATE; "
        "$s.SetOutputToWaveFile($env:CHATBOT_WAV); "
        "$s.Speak($env:CHATBOT_TEXT); "
        "$s.Dispose()"
    )
    env = os.environ.copy()
    env["CHATBOT_TEXT"] = text
    env["CHATBOT_WAV"] = wav_path
    env["CHATBOT_RATE"] = str(SPEECH_RATE)
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], env=env, check=True)


def speak(text):
    print(f"Chatbot: {text}")
    arduino.send("SPEAK")
    wav_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name
        _synthesize_to_wav(text, wav_path)
        with wave.open(wav_path, "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            audio = np.frombuffer(frames, dtype=np.int16)
            channels = wf.getnchannels()
            if channels > 1:
                audio = audio.reshape(-1, channels)
            sd.play(audio, wf.getframerate(), device=OUTPUT_DEVICE_ID)
            sd.wait()
    except Exception as exc:
        print(f"Speaker error: {exc}")
    finally:
        if wav_path and os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except OSError:
                pass
        arduino.send("IDLE")


def listen(duration=4, fs=16000):
    if TEXT_MODE:
        return input("\nYou (type): ").strip().lower()

    print("\nListening... (Speak now)")
    arduino.send("LISTEN")
    try:
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="int16")
        sd.wait()
    except Exception as exc:
        arduino.send("IDLE")
        print(f"Microphone error: {exc}")
        return ""

    arduino.send("IDLE")

    # Skip network call if recording is silent
    rms = float(np.sqrt(np.mean(recording.astype(np.float32) ** 2)))
    if rms < SILENCE_THRESHOLD:
        return ""

    audio_data = sr.AudioData(recording.tobytes(), fs, 2)
    try:
        text = recognizer.recognize_google(audio_data)
        print(f"You said: {text}")
        return text.lower()
    except sr.UnknownValueError:
        return ""
    except sr.RequestError:
        print("Internet needed for Google speech recognition.")
        return ""


# ==========================================================
# 5. QUESTION & ANSWER LOGIC
# ==========================================================
def get_reply(query):
    if any(word in query for word in ("stop", "bye", "exit", "shutdown")):
        return "EXIT"

    if "reload" in query and any(w in query for w in ("data", "knowledge", "file", "json")):
        return "Knowledge base reloaded!" if kb.reload() else "Failed to reload knowledge base."

    if "time" in query:
        return f"The current time is {datetime.datetime.now().strftime('%I:%M %p')}."

    if "date" in query or "today" in query:
        return f"Today's date is {datetime.datetime.now().strftime('%A, %B %d, %Y')}."

    if any(k in query for k in ("ward chief", "ward chairman", "ward president", "ward chair", "wada adakshya")):
        match = re.search(r"\b(1[01]|[1-9])\b", query)
        ward_num = match.group(1) if match else "11"
        if ward_num in kb.ward_chiefs:
            return kb.ward_chiefs[ward_num]

    if "mayor" in query or "nagar" in query:
        for city, answer in kb.mayors.items():
            if city in query:
                return answer
        if "morang" in query and kb.mayors:
            cities = ", ".join(c.title() for c in kb.mayors)
            return f"Morang has {len(kb.mayors)} municipalities: {cities}. Ask me the mayor of any of them."
        if "belbari" in kb.mayors:
            return kb.mayors["belbari"]

    if any(k in query for k in ("where are we", "my location", "current location", "this place")):
        return f"We are currently in {kb.location}"

    kb_answer = kb.search(query)
    if kb_answer:
        return kb_answer

    if any(word in query for word in ("hello", "hi", "namaste")):
        return (
            "Namaste! I am your Belbari 11 assistant. Ask me about Belbari, "
            "Betana wetland, schools, ward chiefs, Morang mayors, teachers, time, or date."
        )

    return "Sorry, I did not find that in my Belbari knowledge base. You can add it to belbari_knowledge.json!"


# ==========================================================
# 6. MAIN LOOP
# ==========================================================
if __name__ == "__main__":
    try:
        speak("Namaste! I am ready. Ask me anything about Belbari 11.")
        while True:
            command = listen()
            if not command:
                continue
            reply = get_reply(command)
            if reply == "EXIT":
                speak("Goodbye!")
                break
            speak(reply)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        arduino.close()
