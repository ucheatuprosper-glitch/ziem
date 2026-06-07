"""
Ziem
--------------------
Ziem is a smart conversational assistant designed to help, entertain, and interact naturally with users. It can answer questions, tell jokes, generate quotes, perform calculations, manage memory, and play simple games — all through both text and voice input. Built to feel friendly, fast, and human-like, Ziem makes everyday interaction with technology simple and engaging.

Sections:
  1. Imports & Constants
  2. Voice Engine
  3. Intent Detection
  4. ── INFO TOOLS    ── weather, time/date, news, search
  5. ── GAMES         ── mad libs, number guess, rock-paper-scissors, trivia
  6. ── ENTERTAINMENT ── jokes, quotes
  7. ── UTILITY       ── calculator, history, name memory
  8. Bot class (dispatcher + main loop)
  9. Entry point
"""

# ═══════════════════════════════════════════════════════════════════════════════
# 1. IMPORTS & CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

import os
import re
import json
import random
import webbrowser
import xml.etree.ElementTree as ET
from datetime import datetime

import requests

try:
    import speech_recognition as sr
    import pyttsx3
    VOICE_AVAILABLE = True
except ImportError:
    VOICE_AVAILABLE = False

# ── URLs ──────────────────────────────────────────────────────────────────────
QUOTE_URL    = "https://zenquotes.io/api/random"
JOKE_URL     = "https://official-joke-api.appspot.com/random_joke"
WEATHER_URL  = "https://wttr.in/{city}?format=3"
NEWS_RSS_URL = "https://feeds.bbci.co.uk/news/rss.xml"
CLAUDE_URL   = "https://api.anthropic.com/v1/messages"
CLAUDE_MODEL = "claude-haiku-4-5-20251001"

# ── Files ─────────────────────────────────────────────────────────────────────
HISTORY_FILE = "chat_history.json"
MEMORY_FILE  = "user_memory.json"

# ── UI ────────────────────────────────────────────────────────────────────────
HELP_TEXT = """
Bot: Just talk to me naturally! Here's what I can do:

  🌤️  INFO TOOLS
      "weather in Lagos"        → current weather
      "what time is it?"        → time & date
      "what's the news today?"  → latest headlines
      "search for Python tips"  → opens Google

  🎮  GAMES
      "play mad libs"           → fill-in-the-blank story
      "guess a number"          → number guessing game
      "rock paper scissors"     → best of 3 rounds
      "quiz me"                 → trivia questions

  😂  ENTERTAINMENT
      "tell me a joke"          → random joke
      "inspire me"              → motivational quote

  🧠  UTILITY
      "calculate 5 times 12"    → calculator
      "show history"            → session history
      "my name is Alex"         → remember your name
      "again"                   → repeat last action

  ❓  "help"  |  🚪  "bye" / "exit" / "quit"
"""

FALLBACK_RESPONSES = [
    "Hmm, I'm not sure about that one. Try asking differently?",
    "I didn't quite catch that — want a joke or a quote instead?",
    "Not sure what you mean, but I'm here if you need me!",
    "Can you rephrase that? I want to help.",
]

VALID_INTENTS = {
    # Info tools
    "weather", "datetime", "news", "search",
    # Games
    "madlibs", "guess", "rps", "trivia",
    # Entertainment
    "joke", "quote",
    # Utility
    "calc", "history", "name_set", "name_get",
    # Meta
    "again", "help", "exit", "mood", "unknown",
}


# ═══════════════════════════════════════════════════════════════════════════════
# 2. VOICE ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

class VoiceEngine:
    """
    Handles speaker output (pyttsx3) and optional mic input (speech_recognition).
    mic_enabled   — False if pyaudio missing or mic fails; falls back to keyboard.
    speak_enabled — False only if pyttsx3 itself fails to init.
    """

    def __init__(self) -> None:
        self.mic_enabled   = False
        self.speak_enabled = False

        if not VOICE_AVAILABLE:
            print("⚠️  Voice libraries not found — running in text mode.")
            return

        # TTS — init separately so mic failure doesn't kill speech
        try:
            self.tts = pyttsx3.init()
            self.tts.setProperty("rate",   165)
            self.tts.setProperty("volume", 1.0)
            voices = self.tts.getProperty("voices")
            if voices:
                en_voice = next(
                    (v for v in voices if "en" in v.id.lower()), voices[0]
                )
                self.tts.setProperty("voice", en_voice.id)
            self.speak_enabled = True
            print("🔊 Voice output ready.")
        except Exception as e:
            print(f"⚠️  Speaker init failed: {e}")

        # Microphone — failure just means keyboard input
        try:
            self.recognizer = sr.Recognizer()
            self.recognizer.pause_threshold         = 0.8
            self.recognizer.dynamic_energy_threshold = True
            with sr.Microphone():
                pass
            self.mic_enabled = True
            print("🎤 Microphone ready.")
        except Exception as e:
            print(f"⚠️  Microphone not available ({e})")
            print("💡 Running with TEXT INPUT + voice output.")

    @property
    def enabled(self) -> bool:
        return self.speak_enabled

    def listen(self) -> str | None:
        try:
            with sr.Microphone() as source:
                print("🎤 Listening...")
                self.recognizer.adjust_for_ambient_noise(source, duration=0.3)
                audio = self.recognizer.listen(source, timeout=6, phrase_time_limit=10)
                text  = self.recognizer.recognize_google(audio)
                print(f"You (voice): {text}")
                return text
        except sr.WaitTimeoutError:
            print("⏱️  No speech detected.")
            return None
        except sr.UnknownValueError:
            print("❓ Couldn't understand — please try again.")
            return None
        except Exception as e:
            print(f"⚠️  Mic error: {e} — switching to text.")
            self.mic_enabled = False
            return None

    def speak(self, text: str) -> None:
        clean = re.sub(r'[^\x00-\x7F]+', '', text).strip()
        if clean:
            self.tts.say(clean)
            self.tts.runAndWait()


# ═══════════════════════════════════════════════════════════════════════════════
# 3. INTENT DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

def detect_intent(text: str, last_topic: str = "") -> tuple[str, re.Match | None]:
    """
    Primary  : Claude API — understands natural language, slang, context.
    Fallback : get_intent_scores() — keyword scoring when API unavailable.
    """
    context = f'The user last asked for: "{last_topic}".' if last_topic else ""

    system_prompt = f"""You are an intent classifier for a chatbot. {context}
Classify the user message into exactly ONE of these intents:

INFO TOOLS:
- weather   → wants weather for a city
- datetime  → wants current time, date, or day
- news      → wants latest news or headlines
- search    → wants to search the web

GAMES:
- madlibs   → wants to play mad libs or a word game
- guess     → wants to play number guessing game
- rps       → wants to play rock paper scissors
- trivia    → wants a quiz or trivia questions

ENTERTAINMENT:
- joke      → wants a joke, is bored, wants to laugh
- quote     → wants inspiration, wisdom, a motivational quote

UTILITY:
- calc      → wants to do maths or arithmetic
- history   → wants to see past session history
- name_set  → is telling the bot their name
- name_get  → is asking what their name is

META:
- again     → wants to repeat the last thing
- help      → wants to see what the bot can do
- exit      → wants to leave or say goodbye
- mood      → expressing an emotion (sad, happy, stressed)
- unknown   → none of the above

Reply with ONLY a JSON object like: {{"intent": "joke"}}
No explanation, no extra text."""

    try:
        response = requests.post(
            CLAUDE_URL,
            headers={
                "Content-Type":    "application/json",
                "x-api-key":       os.environ.get("ANTHROPIC_API_KEY", ""),
                "anthropic-version": "2023-06-01",
            },
            json={
                "model":      CLAUDE_MODEL,
                "max_tokens": 50,
                "system":     system_prompt,
                "messages":   [{"role": "user", "content": text}],
            },
            timeout=8,
        )
        response.raise_for_status()
        raw    = response.json()["content"][0]["text"].strip()
        intent = json.loads(raw).get("intent", "unknown")
        if intent not in VALID_INTENTS:
            intent = "unknown"

    except Exception:
        scores     = get_intent_scores(text)
        best       = max(scores, key=scores.get)
        raw_intent = best if scores[best] > 0 else "unknown"
        if raw_intent == "name":
            raw_intent = "name_set" if "my name is" in text.lower() else "name_get"
        intent = raw_intent

    name_match = re.search(r"my name is (.+)", text, re.IGNORECASE)
    match      = name_match if intent == "name_set" else None
    return intent, match


def get_intent_scores(text: str) -> dict:
    """Keyword scoring — offline fallback for detect_intent."""
    t = text.lower()
    scores = {k: 0 for k in VALID_INTENTS}

    # ── Info tools ────────────────────────────────────────────────────────────
    if any(w in t for w in ["weather", "temperature", "forecast", "hot outside",
                             "cold outside", "raining", "sunny"]):
        scores["weather"]  += 6
    if any(w in t for w in ["time", "date", "day", "today", "clock", "what day",
                             "what time", "current time"]):
        scores["datetime"] += 5
    if any(w in t for w in ["news", "headlines", "latest", "what's happening",
                             "current events", "top stories"]):
        scores["news"]     += 6
    if any(w in t for w in ["search", "google", "look up", "find", "browse",
                             "what is", "who is", "tell me about"]):
        scores["search"]   += 6

    # ── Games ─────────────────────────────────────────────────────────────────
    if any(w in t for w in ["mad libs", "madlibs", "word game", "play a game",
                             "let's play", "play something"]):
        scores["madlibs"]  += 8
    if any(w in t for w in ["game", "play"]):
        scores["madlibs"]  += 4
    if any(w in t for w in ["guess", "number game", "guessing", "pick a number"]):
        scores["guess"]    += 6
    if any(w in t for w in ["rock paper scissors", "rps", "rock", "paper", "scissors"]):
        scores["rps"]      += 6
    if any(w in t for w in ["trivia", "quiz", "quiz me", "ask me", "test me"]):
        scores["trivia"]   += 6

    # ── Entertainment ─────────────────────────────────────────────────────────
    if any(w in t for w in ["joke", "funny", "laugh", "smile", "humor",
                             "something funny", "make me laugh", "i'm bored",
                             "bored", "cheer me up", "entertain me"]):
        scores["joke"]     += 5
    if any(w in t for w in ["quote", "inspire", "motivate", "wisdom", "deep"]):
        scores["quote"]    += 5

    # ── Utility ───────────────────────────────────────────────────────────────
    if any(w in t for w in ["+", "-", "*", "/", "calculate", "math", "times",
                             "divided", "plus", "minus"]):
        scores["calc"]     += 5
    if "history" in t:
        scores["history"]  += 5
    if "my name is"       in t: scores["name_set"] += 6
    if "what is my name"  in t: scores["name_get"] += 6

    # ── Meta ──────────────────────────────────────────────────────────────────
    if any(w in t for w in ["again", "repeat", "one more", "do it again"]):
        scores["again"]    += 4
    if "help" in t:
        scores["help"]     += 5
    if any(w in t for w in ["exit", "quit", "bye", "goodbye", "stop"]):
        scores["exit"]     += 10
    if any(w in t for w in ["feeling", "feel", "sad", "happy", "stressed",
                             "anxious", "depressed", "tired", "lonely",
                             "excited", "angry", "upset", "worried"]):
        scores["mood"]     += 6

    return scores


# ═══════════════════════════════════════════════════════════════════════════════
# 4. INFO TOOLS  —  weather · time/date · news · search
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_weather(city: str) -> str | None:
    try:
        r = requests.get(WEATHER_URL.format(city=city.replace(" ", "+")), timeout=5)
        r.raise_for_status()
        return r.text.strip()
    except requests.RequestException:
        return None


def fetch_news() -> list[str]:
    try:
        r    = requests.get(NEWS_RSS_URL, timeout=5)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        return [
            item.find("title").text
            for item in root.findall(".//item")[:5]
            if item.find("title") is not None
        ]
    except Exception:
        return []


# ═══════════════════════════════════════════════════════════════════════════════
# 5. GAMES  —  mad libs · number guess · rock-paper-scissors · trivia
# ═══════════════════════════════════════════════════════════════════════════════

MAD_LIBS_STORIES = [
    {
        "prompts": [
            ("adjective", "adjective (e.g. fluffy): "),
            ("animal",    "animal (e.g. penguin):   "),
            ("place",     "place (e.g. the moon):   "),
            ("verb",      "verb ending in -ing:      "),
            ("food",      "food (e.g. pizza):        "),
        ],
        "story": lambda w: (
            f"One {w['adjective']} day, a {w['animal']} decided to visit {w['place']}. "
            f"It spent the whole afternoon {w['verb']} and eating {w['food']}. "
            f"Everyone agreed it was the best trip ever!"
        ),
    },
    {
        "prompts": [
            ("name",    "a funny name (e.g. Bob): "),
            ("verb",    "a verb (e.g. jumped):    "),
            ("number",  "a number (e.g. 42):      "),
            ("noun",    "a random noun:            "),
            ("emotion", "an emotion:               "),
        ],
        "story": lambda w: (
            f"{w['name']} {w['verb']} over {w['number']} {w['noun']}s and felt "
            f"completely {w['emotion']}. The crowd went absolutely wild!"
        ),
    },
    {
        "prompts": [
            ("celebrity",   "a celebrity name:          "),
            ("color",       "a color:                   "),
            ("plural_noun", "a plural noun (e.g. cats): "),
            ("country",     "a country:                 "),
            ("adjective",   "an adjective:              "),
        ],
        "story": lambda w: (
            f"Breaking news: {w['celebrity']} was spotted wearing a {w['color']} hat "
            f"while riding {w['plural_noun']} through {w['country']}. "
            f"Witnesses described the scene as truly {w['adjective']}."
        ),
    },
]

TRIVIA_QUESTIONS = [
    {"q": "What is the capital of France?",          "a": "paris"},
    {"q": "How many legs does a spider have?",       "a": "8"},
    {"q": "What planet is closest to the sun?",      "a": "mercury"},
    {"q": "What is the largest ocean on Earth?",     "a": "pacific"},
    {"q": "Who wrote Romeo and Juliet?",             "a": "shakespeare"},
    {"q": "How many sides does a hexagon have?",     "a": "6"},
    {"q": "What gas do plants absorb from the air?", "a": "carbon dioxide"},
    {"q": "What is the fastest land animal?",        "a": "cheetah"},
    {"q": "In what continent is Nigeria located?",   "a": "africa"},
    {"q": "What is the square root of 144?",         "a": "12"},
]


# ═══════════════════════════════════════════════════════════════════════════════
# 6. ENTERTAINMENT  —  jokes · quotes
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_quote() -> str | None:
    try:
        r = requests.get(QUOTE_URL, timeout=5)
        r.raise_for_status()
        d = r.json()
        return f'"{d[0]["q"]}" — {d[0]["a"]}'
    except requests.RequestException:
        return None


def fetch_joke() -> str | None:
    try:
        r = requests.get(JOKE_URL, timeout=5)
        r.raise_for_status()
        d = r.json()
        return f"{d['setup']} ... {d['punchline']}"
    except requests.RequestException:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# 7. UTILITY  —  calculator · history · name memory
# ═══════════════════════════════════════════════════════════════════════════════

_INLINE_MATH = re.compile(
    r"(\d+(?:\.\d+)?)\s*([\+\-\*\/x×÷])\s*(\d+(?:\.\d+)?)"
)
_WORD_OPS = {
    "plus": "+", "add": "+", "added": "+",
    "minus": "-", "subtract": "-", "subtracted": "-",
    "times": "*", "multiplied": "*", "multiply": "*", "x": "*", "×": "*",
    "divided": "/", "divide": "/", "over": "/", "÷": "/",
}


def try_parse_inline_math(text: str) -> tuple[float, str, float] | None:
    normalized = text.lower()
    for word, sym in _WORD_OPS.items():
        normalized = re.sub(rf"\b{word}\b", sym, normalized)
    m = _INLINE_MATH.search(normalized)
    if m:
        return float(m.group(1)), m.group(2), float(m.group(3))
    return None


def calculate(num1: float, op: str, num2: float) -> float | None:
    match op:
        case "+":               return num1 + num2
        case "-":               return num1 - num2
        case "*" | "x" | "×":  return num1 * num2
        case "/" | "÷":         return None if num2 == 0 else num1 / num2
        case _:                 return None


def save_history_to_file(history: list[str], filename: str = HISTORY_FILE) -> bool:
    try:
        existing = []
        if os.path.exists(filename):
            with open(filename, "r") as f:
                existing = json.load(f)
        existing.append({
            "date":    datetime.now().strftime("%Y-%m-%d %H:%M"),
            "entries": history,
        })
        with open(filename, "w") as f:
            json.dump(existing, f, indent=2)
        return True
    except Exception:
        return False


def load_history_from_file(filename: str = HISTORY_FILE) -> list[dict]:
    try:
        if os.path.exists(filename):
            with open(filename, "r") as f:
                return json.load(f)
    except Exception:
        pass
    return []


def save_memory(data: dict, filename: str = MEMORY_FILE) -> None:
    try:
        with open(filename, "w") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


def load_memory(filename: str = MEMORY_FILE) -> dict:
    try:
        if os.path.exists(filename):
            with open(filename, "r") as f:
                return json.load(f)
    except Exception:
        pass
    return {}


# ═══════════════════════════════════════════════════════════════════════════════
# 8. BOT CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class SmartChatBot:

    def __init__(self, voice: VoiceEngine) -> None:
        self.voice      = voice
        self.history:   list[str] = []
        self.last_topic: str      = ""
        self._memory    = load_memory()
        self.user_name  = self._memory.get("name", "")

    # ── Output helpers ────────────────────────────────────────────────────────

    def _say(self, msg: str) -> None:
        print(f"Bot: {msg}")
        if self.voice.enabled:
            self.voice.speak(msg)

    def _record(self, entry: str) -> None:
        self.history.append(entry)

    # ── 🌤️  INFO TOOLS ───────────────────────────────────────────────────────

    def _handle_weather(self, user_text: str) -> None:
        match = re.search(
            r"(?:weather|temperature|forecast)(?:\s+in|\s+for|\s+at)?\s+"
            r"([a-zA-Z\s]+?)(?:\?|$|\.)",
            user_text, re.IGNORECASE
        )
        city = match.group(1).strip() if match else input("Bot: Which city? ").strip()
        if not city:
            self._say("I need a city name to check the weather.")
            return
        self._say(f"Checking weather for {city.title()}...")
        result = fetch_weather(city)
        if result:
            self._say(result)
            self._record(f"Weather: {result}")
            self.last_topic = "weather"
        else:
            self._say("Couldn't fetch the weather. Check your connection.")

    def _handle_datetime(self) -> None:
        now  = datetime.now()
        time = now.strftime("%I:%M %p")
        date = now.strftime("%A, %B %d %Y")
        self._say(f"It is {time} on {date}.")
        self._record(f"DateTime: {time}, {date}")
        self.last_topic = "datetime"

    def _handle_news(self) -> None:
        self._say("Fetching the latest headlines...")
        headlines = fetch_news()
        if headlines:
            self._say("Here are the latest BBC headlines:")
            for i, h in enumerate(headlines, 1):
                print(f"     {i}. {h}")
                if self.voice.enabled:
                    self.voice.speak(f"{i}. {h}")
            self._record(f"News: fetched {len(headlines)} headlines")
            self.last_topic = "news"
        else:
            self._say("Couldn't fetch news. Check your connection.")

    def _handle_search(self, user_text: str) -> None:
        query = re.sub(
            r"^(search(\s+for)?|google|look\s+up|find|browse|"
            r"tell\s+me\s+about|what\s+is|who\s+is)\s+",
            "", user_text, flags=re.IGNORECASE
        ).strip(" ?.")
        if not query:
            query = input("Bot: What do you want to search for? ").strip()
        if not query:
            self._say("I need something to search for.")
            return
        url = f"https://www.google.com/search?q={query.replace(' ', '+')}"
        self._say(f'Searching for "{query}" — opening in your browser...')
        try:
            webbrowser.open(url)
            self._record(f"Search: {query}")
            self.last_topic = "search"
        except Exception:
            self._say(f"Couldn't open the browser. Try: {url}")

    # ── 🎮  GAMES ─────────────────────────────────────────────────────────────

    def _handle_madlibs(self) -> None:
        self._say("Let's play Mad Libs! Fill in the blanks and I'll tell you a story.")
        story = random.choice(MAD_LIBS_STORIES)
        words = {}
        for key, prompt in story["prompts"]:
            while True:
                val = input(f"  Enter {prompt}").strip()
                if val:
                    words[key] = val
                    break
                print("  (please enter something!)")
        result = story["story"](words)
        print()
        self._say("Here's your story:")
        self._say(result)
        self._record(f"Mad Libs: {result}")
        self.last_topic = "madlibs"

    def _handle_guess(self) -> None:
        secret    = random.randint(1, 100)
        tries     = 0
        max_tries = 7
        self._say(f"I'm thinking of a number between 1 and 100. You have {max_tries} tries!")
        while tries < max_tries:
            try:
                guess = int(input("Your guess: ").strip())
            except ValueError:
                self._say("Please enter a valid number.")
                continue
            tries    += 1
            remaining = max_tries - tries
            if guess < secret:
                self._say(f"Too low!  {remaining} tries left." if remaining else "Too low!")
            elif guess > secret:
                self._say(f"Too high! {remaining} tries left." if remaining else "Too high!")
            else:
                self._say(f"Correct! You got it in {tries} tries! 🎉")
                self._record(f"Guess: won in {tries} tries")
                self.last_topic = "guess"
                return
        self._say(f"Out of tries! The number was {secret}. Better luck next time!")
        self._record(f"Guess: lost — answer was {secret}")
        self.last_topic = "guess"

    def _handle_rps(self) -> None:
        choices   = ["rock", "paper", "scissors"]
        wins      = {"rock": "scissors", "paper": "rock", "scissors": "paper"}
        score_me  = 0
        score_bot = 0
        rounds    = 3
        self._say(f"Rock Paper Scissors — best of {rounds}! Type rock, paper, or scissors.")
        for r in range(1, rounds + 1):
            while True:
                user_pick = input(f"Round {r} — Your pick: ").strip().lower()
                if user_pick in choices:
                    break
                self._say("Please type rock, paper, or scissors.")
            bot_pick = random.choice(choices)
            self._say(f"I chose {bot_pick}!")
            if user_pick == bot_pick:
                self._say("It's a tie!")
            elif wins[user_pick] == bot_pick:
                score_me  += 1
                self._say(f"You win this round! ({score_me}-{score_bot})")
            else:
                score_bot += 1
                self._say(f"I win this round! ({score_me}-{score_bot})")
        if score_me > score_bot:
            self._say(f"You win the match {score_me}-{score_bot}! Well played! 🏆")
        elif score_bot > score_me:
            self._say(f"I win the match {score_bot}-{score_me}! Better luck next time!")
        else:
            self._say(f"It's a draw {score_me}-{score_bot}! Evenly matched!")
        self._record(f"RPS: you {score_me} — bot {score_bot}")
        self.last_topic = "rps"

    def _handle_trivia(self) -> None:
        selected = random.sample(TRIVIA_QUESTIONS, min(5, len(TRIVIA_QUESTIONS)))
        score    = 0
        self._say(f"Trivia time! {len(selected)} questions — type your answer after each.")
        for i, item in enumerate(selected, 1):
            self._say(f"Q{i}: {item['q']}")
            answer = input("Your answer: ").strip().lower()
            if item["a"] in answer or answer in item["a"]:
                self._say("Correct! ✅")
                score += 1
            else:
                self._say(f"Not quite — the answer is: {item['a'].title()}")
        total = len(selected)
        self._say(f"You scored {score}/{total}!")
        if score == total:       self._say("Perfect score! You're a genius! 🧠")
        elif score >= total // 2: self._say("Good job! Keep it up!")
        else:                     self._say("Not bad — practice makes perfect!")
        self._record(f"Trivia: {score}/{total}")
        self.last_topic = "trivia"

    # ── 😂  ENTERTAINMENT ─────────────────────────────────────────────────────

    def _handle_joke(self) -> None:
        self._say("Okay, here we go!")
        result = fetch_joke()
        if result:
            self._say(result)
            self._record(f"Joke: {result}")
            self.last_topic = "joke"
        else:
            self._say("Couldn't fetch a joke right now. Check your connection.")

    def _handle_quote(self) -> None:
        self._say("Let me find something inspiring...")
        result = fetch_quote()
        if result:
            self._say(result)
            self._record(f"Quote: {result}")
            self.last_topic = "quote"
        else:
            self._say("Couldn't reach the quote service. Check your connection.")

    # ── 🧠  UTILITY ───────────────────────────────────────────────────────────

    def _handle_calc(self, user_text: str) -> None:
        parsed = try_parse_inline_math(user_text)
        if parsed:
            num1, op, num2 = parsed
        else:
            try:
                num1 = float(input("Bot: First number:       "))
                op   =       input("Bot: Operator (+,-,*,/): ").strip()
                num2 = float(input("Bot: Second number:      "))
            except ValueError:
                self._say("That doesn't look like a valid number. Try again.")
                return
        result = calculate(num1, op, num2)
        if result is None:
            self._say("Can't do that — invalid operator or division by zero.")
        else:
            self._say(f"{num1} {op} {num2} = {result}")
            self._record(f"Calc: {num1} {op} {num2} = {result}")
            self.last_topic = "calc"

    def _handle_history(self) -> None:
        if not self.history:
            self._say("Nothing recorded yet — try asking for a joke or quote!")
            return
        print("Bot: ── Session History ──────────────────")
        for item in self.history:
            print(f"     • {item}")

    def _handle_name_set(self, match: re.Match) -> None:
        self.user_name        = match.group(1).strip().title()
        self._memory["name"]  = self.user_name
        save_memory(self._memory)
        self._say(f"Nice to meet you, {self.user_name}! I'll remember you next time too.")

    def _handle_name_get(self) -> None:
        if self.user_name:
            self._say(f"Your name is {self.user_name}!")
        else:
            self._say("I don't know your name yet — tell me with 'my name is ...'")

    # ── Meta handlers ─────────────────────────────────────────────────────────

    def _handle_again(self) -> None:
        handlers = {
            "quote": self._handle_quote,
            "joke":  self._handle_joke,
            "news":  self._handle_news,
            "trivia": self._handle_trivia,
            "guess": self._handle_guess,
            "rps":   self._handle_rps,
        }
        if self.last_topic in handlers:
            handlers[self.last_topic]()
        elif self.last_topic == "calc":
            self._say("Sure! Give me the numbers again.")
        else:
            self._say("Nothing to repeat yet — try a joke, quote, or game first!")

    def _handle_mood(self, user_text: str) -> None:
        t = user_text.lower()
        if any(w in t for w in ["sad", "depressed", "down", "lonely", "hurt", "cry"]):
            responses = [
                "I'm sorry to hear that. It's okay to feel sad sometimes — want a quote to lift your spirits?",
                "That sounds tough. I'm here for you. Would a joke help cheer you up?",
            ]
        elif any(w in t for w in ["stressed", "anxious", "worried", "overwhelmed", "tired"]):
            responses = [
                "That sounds stressful. Take a deep breath — you've got this. Want a motivational quote?",
                "I hear you. Stress is hard. Maybe a joke could give you a small break?",
            ]
        elif any(w in t for w in ["angry", "mad", "furious", "annoyed", "frustrated", "upset"]):
            responses = [
                "I understand — that sounds really frustrating. Want a joke to take your mind off it?",
                "It's okay to feel angry. Take your time. I'm here whenever you're ready.",
            ]
        elif any(w in t for w in ["happy", "excited", "great", "amazing", "wonderful", "awesome"]):
            name_part = f", {self.user_name}" if self.user_name else ""
            responses = [
                f"That's amazing{name_part}! I love the positive energy! 🎉",
                "Wonderful! Happy to hear that! Want a quote to keep the good vibes going?",
            ]
        else:
            responses = [
                "Thanks for sharing that. How can I help?",
                "I'm here if you want to talk. What would you like to do?",
            ]
        self._say(random.choice(responses))
        self._record("Mood: responded to emotional message")

    def _handle_unknown(self) -> None:
        self._say(random.choice(FALLBACK_RESPONSES))

    # ── Dispatcher ────────────────────────────────────────────────────────────

    def _dispatch(self, intent: str, match: re.Match | None, user: str) -> bool:
        """Route intent to handler. Returns True to exit."""
        match intent:
            # Meta
            case "exit":
                if self.history:
                    save_history_to_file(self.history)
                    self._say(f"Session saved to {HISTORY_FILE}. Goodbye!")
                else:
                    self._say("Goodbye! It was nice chatting.")
                return True
            case "help":    print(HELP_TEXT)
            case "again":   self._handle_again()
            case "mood":    self._handle_mood(user)
            # Info tools
            case "weather":  self._handle_weather(user)
            case "datetime": self._handle_datetime()
            case "news":     self._handle_news()
            case "search":   self._handle_search(user)
            # Games
            case "madlibs":  self._handle_madlibs()
            case "guess":    self._handle_guess()
            case "rps":      self._handle_rps()
            case "trivia":   self._handle_trivia()
            # Entertainment
            case "joke":     self._handle_joke()
            case "quote":    self._handle_quote()
            # Utility
            case "calc":     self._handle_calc(user)
            case "history":  self._handle_history()
            case "name_set": self._handle_name_set(match)
            case "name_get": self._handle_name_get()
            case _:          self._handle_unknown()
        return False

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        speak = "on" if self.voice.speak_enabled else "off"
        mic   = "on" if self.voice.mic_enabled   else "off"

        if self.user_name:
            print(f"\n🤖 Welcome back, {self.user_name}! Good to see you again.")
        else:
            print("\n🤖 Smart Chat Assistant is ready!")

        print(f"   🔊 Voice output: {speak}  |  🎤 Mic input: {mic}")
        if not self.voice.mic_enabled:
            print("   ⌨️  Type your messages — bot will still speak responses.")
        print(HELP_TEXT)

        use_voice = self.voice.mic_enabled

        while True:
            if use_voice:
                user = self.voice.listen()
                if user is None:
                    try:
                        user = input("You (type): ").strip() or None
                    except (EOFError, KeyboardInterrupt):
                        break
            else:
                try:
                    raw  = input("You: ").strip()
                    user = raw if raw else None
                except (EOFError, KeyboardInterrupt):
                    break

            if user is None:
                continue

            if user.lower() == "text":
                use_voice = False
                print("⌨️  Switched to text input.")
                continue
            if user.lower() == "voice":
                if self.voice.mic_enabled:
                    use_voice = True
                    print("🎤 Switched to voice input.")
                else:
                    print("⚠️  Microphone is not available on this device.")
                continue

            intent, match = detect_intent(user, self.last_topic)
            if self._dispatch(intent, match, user):
                break

        print("\nBot: Goodbye 👋")


# ═══════════════════════════════════════════════════════════════════════════════
# 9. ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    SmartChatBot(VoiceEngine()).run()