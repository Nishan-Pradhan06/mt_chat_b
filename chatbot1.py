import datetime
import difflib
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import wave
from pathlib import Path

from gtts import gTTS
import miniaudio
import numpy as np
import requests
import sounddevice as sd
import speech_recognition as sr

# ==========================================================
# 1. SETTINGS (Edit these anytime in VS Code!)
# ==========================================================
LANGUAGE = "ne"                # "ne" for Nepali, "en" for English
KNOWLEDGE_FILE = Path(__file__).with_name("belbari_knowledge.json")
ENV_FILE = Path(__file__).with_name(".env")


def _load_env_file(path):
    """Load simple KEY=VALUE pairs from .env into os.environ if not already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env_file(ENV_FILE)

# ElevenLabs TTS (used for Nepali if both API key and Voice ID are set; otherwise falls back to gTTS)
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "")
ELEVENLABS_MODEL = "eleven_v3"
TTS_CACHE_DIR = Path(__file__).with_name(".tts_cache")

TEXT_MODE = False              # Set True to type questions in terminal instead of using mic
SILENCE_THRESHOLD = 40         # Skip Google API only if AC mic RMS is below this
END_SILENCE_SEC = 1.2          # Auto-stop recording this long after user stops speaking
MIN_SPEECH_SEC = 1.5           # Minimum recording length once speech starts
MAX_RECORD_SEC = 6.0           # Maximum seconds to record a single question
OUTPUT_DEVICE_NAME = "TS-012"  # Bluetooth speaker name (or None for Windows default)
SPEECH_RATE = 0                # English Windows TTS speed (-10 to 10)

# Optional Arduino USB Serial Port (e.g., "COM3"). Leave as None if not using serial LEDs/servo.
ARDUINO_PORT = None
ARDUINO_BAUD = 9600

STOPWORDS = {
    "a", "an", "and", "are", "about", "can", "do", "for", "how", "i",
    "in", "is", "it", "me", "my", "of", "on", "please", "tell", "the",
    "to", "what", "where", "which", "who", "you", "your",
    "को", "हो", "के", "छ", "छन्", "कहाँ", "कति", "भन", "भन्नुहोस्", "बारे", "मा", "र", "मलाई",
}

NEPALI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


# ==========================================================
# 2. KNOWLEDGE BASE INDEXER (Single Source: belbari_knowledge.json)
# ==========================================================
def _tokenize(text):
    """Extract lowercase Unicode tokens (supports both Nepali Devanagari & English)."""
    tokens = set(re.findall(r"[^\W_]+", text.lower()))
    filtered = tokens - STOPWORDS
    return filtered or tokens


class KnowledgeBase:
    """Loads, indexes, and searches belbari_knowledge.json."""

    def __init__(self, path):
        self.path = Path(path)
        self.location = {}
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

        self.location = data.get("location", {})
        self.mayors = data.get("mayors", {})
        self.ward_chiefs = {str(k): v for k, v in data.get("ward_chiefs", {}).items()}

        self.index = []
        for entry in data.get("entries", []):
            answer = entry.get("answer_ne" if LANGUAGE == "ne" else "answer", "").strip()
            if not answer:
                answer = entry.get("answer", "").strip()
            if not answer:
                continue
            priority = entry.get("priority", 2)
            tags = [
                (tag.lower().strip(), _tokenize(tag))
                for tag in entry.get("tags", [])
                if tag.strip()
            ]
            self.index.append((priority, tags, answer))
        return True

    def search(self, query):
        """Return best matching answer using specificity priority + Nepali/English tag matching."""
        query_clean = query.lower().strip()
        query_tokens = _tokenize(query_clean)
        if not query_tokens:
            return None

        best_score = 0.0
        best_answer = None

        for priority, tags, answer in self.index:
            exact_hits = 0
            best_tag_score = 0.0

            for tag_lower, tag_tokens in tags:
                if tag_lower in query_clean:
                    exact_hits += 1
                    best_tag_score = max(best_tag_score, 1.0 + min(len(tag_lower) / 40.0, 0.25))
                elif tag_tokens:
                    # Prefix/substring check handles Nepali suffixes (e.g., बेतनाको -> बेतना)
                    matched = sum(
                        1 for t in tag_tokens
                        if any(t in q or q in t for q in query_tokens if len(q) >= 3 and len(t) >= 3)
                    )
                    overlap = matched / len(tag_tokens)
                    if overlap >= 0.6:
                        best_tag_score = max(best_tag_score, 0.72 + overlap * 0.25)
                    else:
                        fuzzy = difflib.SequenceMatcher(None, query_clean, tag_lower).ratio()
                        if fuzzy >= 0.80:
                            best_tag_score = max(best_tag_score, fuzzy * 0.90)

            if best_tag_score >= 0.72:
                # Priority ensures specific entries (priority=3) beat general lists (priority=1)
                total_score = best_tag_score + (priority * 0.20) + min(exact_hits * 0.06, 0.18)
                if total_score > best_score:
                    best_score = total_score
                    best_answer = answer

        return best_answer if best_score >= 0.75 else None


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
http_session = requests.Session()  # Reuses HTTPS/TLS connection to ElevenLabs
_ACTIVE_MIC = None                 # Cached (device_idx, sample_rate)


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


def _elevenlabs_to_bytes(text):
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}/stream"
    headers = {
        "xi-api-key": ELEVENLABS_API_KEY,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    payload = {
        "text": text,
        "model_id": ELEVENLABS_MODEL,
        "language_code": "ne",
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
    }
    resp = http_session.post(
        url,
        params={"output_format": "mp3_22050_32"},
        json=payload,
        headers=headers,
        timeout=20,
    )
    resp.raise_for_status()
    return resp.content


def _gtts_to_bytes(text):
    buf = io.BytesIO()
    gTTS(text=text, lang="ne").write_to_fp(buf)
    return buf.getvalue()


def _play_mp3_bytes(mp3_bytes):
    decoded = miniaudio.decode(mp3_bytes, output_format=miniaudio.SampleFormat.SIGNED16)
    audio = np.frombuffer(decoded.samples, dtype=np.int16)
    if decoded.nchannels > 1:
        audio = audio.reshape(-1, decoded.nchannels)
    sd.play(audio, decoded.sample_rate, device=OUTPUT_DEVICE_ID)
    sd.wait()


def _get_cached_mp3(text, use_eleven):
    TTS_CACHE_DIR.mkdir(exist_ok=True)
    key_raw = f"{ELEVENLABS_MODEL}:{ELEVENLABS_VOICE_ID if use_eleven else 'gtts'}:{text}"
    cache_file = TTS_CACHE_DIR / f"{hashlib.sha256(key_raw.encode('utf-8')).hexdigest()[:20]}.mp3"
    if cache_file.exists():
        return cache_file.read_bytes()

    if use_eleven:
        try:
            mp3_bytes = _elevenlabs_to_bytes(text)
            cache_file.write_bytes(mp3_bytes)
            return mp3_bytes
        except Exception as exc:
            print(f"ElevenLabs fallback to gTTS ({exc})")

    mp3_bytes = _gtts_to_bytes(text)
    gtts_key = hashlib.sha256(f"gtts:{text}".encode("utf-8")).hexdigest()[:20]
    (TTS_CACHE_DIR / f"{gtts_key}.mp3").write_bytes(mp3_bytes)
    return mp3_bytes


def _win_tts_to_wav(text, wav_path):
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


def _play_wav(wav_path):
    with wave.open(wav_path, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16)
        if wf.getnchannels() > 1:
            audio = audio.reshape(-1, wf.getnchannels())
        sd.play(audio, wf.getframerate(), device=OUTPUT_DEVICE_ID)
        sd.wait()


def speak(text):
    print(f"Chatbot: {text}")
    arduino.send("SPEAK")
    tmp_path = None
    try:
        if LANGUAGE == "ne":
            use_eleven = (
                bool(ELEVENLABS_API_KEY)
                and bool(ELEVENLABS_VOICE_ID)
                and ELEVENLABS_VOICE_ID != "PASTE_KAANCHI_VOICE_ID_HERE"
            )
            _play_mp3_bytes(_get_cached_mp3(text, use_eleven))
        else:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            _win_tts_to_wav(text, tmp_path)
            _play_wav(tmp_path)
    except Exception as exc:
        print(f"Speaker error: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        arduino.send("IDLE")


def _ac_rms(samples):
    """Compute RMS after removing DC offset so mic hum/bias doesn't skew detection."""
    f = samples.astype(np.float32)
    f -= np.mean(f)
    return float(np.sqrt(np.mean(f * f)))


def _record_vad(dev_idx, rate, max_sec=MAX_RECORD_SEC):
    """Record audio chunks and auto-stop shortly after the user finishes speaking."""
    chunk_sec = 0.1
    chunk_frames = int(rate * chunk_sec)
    max_chunks = int(max_sec / chunk_sec)
    end_silence_chunks = int(END_SILENCE_SEC / chunk_sec)
    min_speech_chunks = int(MIN_SPEECH_SEC / chunk_sec)

    frames = []
    speech_started = False
    speech_chunks = 0
    silent_chunks = 0

    with sd.InputStream(samplerate=rate, channels=1, dtype="int16", device=dev_idx, blocksize=chunk_frames) as stream:
        for _ in range(max_chunks):
            data, _ = stream.read(chunk_frames)
            frames.append(data.copy())
            rms = _ac_rms(data)

            if rms >= SILENCE_THRESHOLD:
                speech_started = True
                speech_chunks += 1
                silent_chunks = 0
            elif speech_started:
                speech_chunks += 1
                silent_chunks += 1
                if speech_chunks >= min_speech_chunks and silent_chunks >= end_silence_chunks:
                    break

    return np.concatenate(frames, axis=0)


def _record_from_any_mic(preferred_fs=16000):
    """Record from cached/default mic, falling back to any working non-dead input device."""
    global _ACTIVE_MIC

    if _ACTIVE_MIC is not None:
        dev_idx, rate = _ACTIVE_MIC
        try:
            rec = _record_vad(dev_idx, rate)
            if int(np.max(np.abs(rec))) > 20:
                return rec, rate
            _ACTIVE_MIC = None
        except Exception:
            _ACTIVE_MIC = None

    devices = sd.query_devices()
    default_in = sd.default.device[0] if sd.default.device else None
    candidates = []
    if default_in is not None and default_in >= 0:
        candidates.append(default_in)
    for idx, dev in enumerate(devices):
        name_l = dev["name"].lower()
        if dev["max_input_channels"] > 0 and "stereo mix" not in name_l and idx not in candidates:
            candidates.append(idx)

    last_exc = None
    fallback_rec = None
    for dev_idx in candidates:
        native_fs = int(devices[dev_idx].get("default_samplerate") or preferred_fs)
        rates = [native_fs] if native_fs == preferred_fs else [native_fs, preferred_fs]

        for rate in rates:
            try:
                rec = _record_vad(dev_idx, rate)
                if int(np.max(np.abs(rec))) > 20:
                    _ACTIVE_MIC = (dev_idx, rate)
                    print(f"[Mic: {devices[dev_idx]['name']} @ {rate}Hz]")
                    return rec, rate
                if fallback_rec is None:
                    fallback_rec = (rec, rate)
            except Exception as exc:
                last_exc = exc

    if fallback_rec is not None:
        return fallback_rec
    raise RuntimeError(last_exc or "No working microphone found.")


def _normalize_audio(recording):
    """Remove DC offset and boost quiet microphone recordings for clear Google STT."""
    f = recording.astype(np.float32)
    f -= np.mean(f)
    peak = float(np.max(np.abs(f)))
    if 20.0 < peak < 18000.0:
        gain = min(24000.0 / peak, 15.0)
        f *= gain
    return np.clip(f, -32768, 32767).astype(np.int16)


def listen(fs=16000):
    if TEXT_MODE:
        return input("\nYou (type): ").strip().lower()

    print("\nListening... (Speak now)" if LANGUAGE == "en" else "\nसुन्दैछु... (बोल्नुहोस्)")
    arduino.send("LISTEN")
    try:
        recording, active_fs = _record_from_any_mic(fs)
    except Exception as exc:
        arduino.send("IDLE")
        print(f"Microphone error: {exc}")
        return ""

    arduino.send("IDLE")

    if _ac_rms(recording) < SILENCE_THRESHOLD:
        return ""

    recording = _normalize_audio(recording)
    audio_data = sr.AudioData(recording.tobytes(), active_fs, 2)
    stt_lang = "ne-NP" if LANGUAGE == "ne" else "en-US"
    try:
        text = recognizer.recognize_google(audio_data, language=stt_lang)
        print(f"You said: {text}")
        return text.lower()
    except sr.UnknownValueError:
        return "__UNCLEAR__"
    except sr.RequestError:
        print("Internet needed for Google speech recognition.")
        return ""


# ==========================================================
# 5. QUESTION & ANSWER LOGIC
# ==========================================================
def get_reply(query):
    query_norm = query.translate(NEPALI_DIGITS)

    if any(word in query_norm for word in ("stop", "bye", "goodbye", "exit", "shutdown", "बन्द", "बाइ", "बाइ बाइ", "अलविदा", "रोक")):
        return "EXIT"

    if "reload" in query_norm or ("फाइल" in query_norm and "रिफ्रेस" in query_norm):
        ok = kb.reload()
        if LANGUAGE == "ne":
            return "डाटा रिफ्रेस भयो।" if ok else "डाटा लोड गर्न सकिएन।"
        return "Knowledge base reloaded!" if ok else "Failed to reload knowledge base."

    if any(w in query_norm for w in ("time", "समय", "बजे", "टाइम")):
        now = datetime.datetime.now().strftime("%I:%M %p")
        return f"अहिलेको समय {now} भएको छ।" if LANGUAGE == "ne" else f"The current time is {now}."

    if any(w in query_norm for w in ("date", "today", "मिति", "आज", "गते")):
        today = datetime.datetime.now().strftime("%A, %B %d, %Y")
        return f"आजको मिति {today} हो।" if LANGUAGE == "ne" else f"Today's date is {today}."

    if any(k in query_norm for k in ("ward chief", "ward chairman", "ward president", "ward chair", "वडा अध्यक्ष", "वडाध्यक्ष", "अध्यक्ष")):
        match = re.search(r"\b(1[01]|[1-9])\b", query_norm)
        ward_num = match.group(1) if match else "11"
        if ward_num in kb.ward_chiefs:
            return kb.ward_chiefs[ward_num].get(LANGUAGE, kb.ward_chiefs[ward_num].get("en", ""))

    if any(k in query_norm for k in ("deputy mayor", "upa mayor", "vice mayor", "उपमेयर", "उपप्रमुख", "उप प्रमुख")):
        kb_answer = kb.search(query_norm)
        if kb_answer:
            return kb_answer

    if any(k in query_norm for k in ("mayor", "nagar", "मेयर", "नगर प्रमुख", "प्रमुख")):
        for city, info in kb.mayors.items():
            aliases = info.get("aliases", [city])
            if any(alias.lower() in query_norm for alias in aliases):
                return info.get(LANGUAGE, info.get("en", ""))
        if ("morang" in query_norm or "मोरङ" in query_norm) and kb.mayors:
            if LANGUAGE == "ne":
                return "मोरङ जिल्लामा ९ वटा नगरपालिका छन्। कुन नगरपालिकाको मेयर जान्न चाहनुहुन्छ?"
            cities = ", ".join(c.title() for c in kb.mayors)
            return f"Morang has {len(kb.mayors)} municipalities: {cities}. Ask me the mayor of any of them."
        if "belbari" in kb.mayors:
            return kb.mayors["belbari"].get(LANGUAGE, kb.mayors["belbari"].get("en", ""))

    if any(k in query_norm for k in ("where are we", "my location", "current location", "this place", "ठाउँ", "ठेगाना", "कहाँ छौं")):
        loc_key = "current_ne" if LANGUAGE == "ne" else "current"
        return kb.location.get(loc_key, kb.location.get("current", ""))

    kb_answer = kb.search(query_norm)
    if kb_answer:
        return kb_answer

    if any(word in query_norm for word in ("hello", "hi", "namaste", "नमस्ते", "नमस्कार", "हेलो")):
        if LANGUAGE == "ne":
            return "नमस्ते! म तपाईंलाई बेलबारी र बेलबारी ११ बारे मद्दत गर्न तयार छु। के जान्न चाहनुहुन्छ?"
        return "Namaste! I am ready to help you with Belbari and Belbari 11. What would you like to know?"

    if LANGUAGE == "ne":
        return "माफ गर्नुहोस्, मलाई यस विषयमा जानकारी छैन। कृपया बेलबारी, बेतना सिमसार, विद्यालय, वा मेयरबारे सोध्नुहोस्।"
    return "Sorry, I do not have information about that yet. Please ask me about Belbari, Betana, schools, or local leaders."


# ==========================================================
# 6. MAIN LOOP
# ==========================================================
if __name__ == "__main__":
    try:
        welcome_msg = (
            "नमस्ते! स्वागत छ। म बेलबारी ११, माउन्ट एभरेस्ट इङ्लिस बोर्डिङ स्कुलको आवाज सहायक हुँ। "
            "तपाईं मलाई बेलबारी, बेतना सिमसार, विद्यालय, मेयर वा वडा अध्यक्षबारे जे पनि सोध्न सक्नुहुन्छ।"
            if LANGUAGE == "ne"
            else "Namaste and welcome! I am the Belbari 11 voice assistant from Mount Everest English Boarding School. "
                 "Ask me anything about Belbari, Betana, schools, or local leaders."
        )
        speak(welcome_msg)
        while True:
            command = listen()
            if not command:
                continue
            if command == "__UNCLEAR__":
                speak(
                    "माफ गर्नुहोस्, तपाईंको आवाज स्पष्ट सुनिएन। कृपया अलि नजिकबाट फेरि बोल्नुहोस्।"
                    if LANGUAGE == "ne"
                    else "Sorry, I could not hear you clearly. Please speak again."
                )
                continue
            reply = get_reply(command)
            if reply == "EXIT":
                speak(
                    "हस, धन्यवाद! फेरि भेटौला, नमस्ते र बाइ!"
                    if LANGUAGE == "ne"
                    else "Thank you for chatting! Goodbye and have a great day!"
                )
                break
            speak(reply)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        arduino.close()
