"""Local language preference and multilingual wake-phrase helpers."""

import re
import unicodedata

SWITCHES = {
    "english": r"switch(?: back)? to english|speak english|reply in english|english mein baat|अंग्रेज़ी में बात",
    "hindi": r"switch to hindi|speak hindi|reply in hindi|hindi mein baat|हिंदी में बात|हिन्दी में बात",
    "hinglish": r"switch to hinglish|speak hinglish|reply in hinglish|hinglish mein baat",
    "auto": r"switch to automatic|detect my language",
}


def preference(text):
    return next((key for key, pattern in SWITCHES.items() if re.search(pattern, text, re.IGNORECASE)), None)


def response_language(text, selected="auto", detected=None):
    if selected != "auto":
        return selected
    if re.search(r"[\u0900-\u097f]", text):
        return "hinglish" if len(re.findall(r"[a-zA-Z]{2,}", text)) >= 2 else "hindi"
    if re.search(r"\b(karo|kardo|gana|gaana|chalao|samjhao|mujhe|dobara|kaunsa|batao|mein)\b",
                 text, re.IGNORECASE):
        return "hinglish"
    return "hindi" if detected in ("hi", "hindi") else "english"


def wake_text(text, options):
    text = unicodedata.normalize("NFC", text)
    phrases = [options.wake_word, options.name, f"hey {options.name}", f"okay {options.name}"]
    if options.name.casefold() == "friday":
        phrases += ["फ्राइडे", "फ़्राइडे", "हे फ्राइडे", "हे फ़्राइडे", "ओके फ्राइडे"]
    pattern = r"^\s*(?:" + "|".join(map(re.escape, sorted(phrases, key=len, reverse=True)))
    match = re.match(pattern + r")(?=$|[\s,.:!?।-])[\s,.:!?।-]*", text, re.IGNORECASE)
    return text[match.end():].strip() if match else None


ACKNOWLEDGEMENTS = {
    "PLAYING": ("गाना चल रहा है।", "Gaana chal raha hai."),
    "PAUSED": ("गाना रुका हुआ है।", "Gaana pause hai."),
    "STOPPED": ("प्लेबैक बंद है।", "Playback band hai."),
    "IDLE": ("अभी कोई गाना नहीं चल रहा।", "Abhi koi gaana nahi chal raha."),
    "ERROR": ("प्लेबैक में समस्या है।", "Playback mein dikkat hai."),
}


def tool_message(name, result, language):
    if language == "english" or not (state := result.get("playback")):
        return result["message"]
    hindi = language == "hindi"
    if name == "list_available_tracks":
        return ", ".join(state["tracks"]) or ("कोई गाना नहीं मिला।" if hindi else "Koi gaana nahi mila.")
    if "volume" in name:
        return f"आवाज़ {state['volume']}% है।" if hindi else f"Volume {state['volume']}% hai."
    if name in ("mute_music", "unmute_music"):
        if state["muted"]:
            return "संगीत म्यूट है।" if hindi else "Music mute hai."
        return "संगीत अनम्यूट है।" if hindi else "Music unmute hai."
    if name in ("next_track", "previous_track") and len(state["tracks"]) == 1:
        return "केवल एक गाना है।" if hindi else "Sirf ek gaana hai."
    message = ACKNOWLEDGEMENTS[state["status"]][0 if hindi else 1]
    return f"{state['track']} — {message}" if state["track"] else message
