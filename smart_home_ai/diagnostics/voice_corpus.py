"""Reusable reference utterances. No recordings or user data are included."""

from unicodedata import normalize

CORPUS = {
    "English": (
        ("Play music and set the volume to forty percent.", "play_music,set_music_volume"),
        ("Pause the music while I answer the phone.", "pause_music"),
        ("Resume music.", "resume_music"),
        ("Stop the song.", "stop_music"),
        ("Play the previous song.", "previous_track"),
        ("Which song is playing?", "get_music_status"),
        ("Why do clouds sometimes make nights warmer?", ""),
        ("Explain the difference between a list and a tuple in Python.", ""),
        ("What is the average of sixty and eighty?", ""),
        ("Give me another example using the same idea.", ""),
    ),
    "Hindi": (
        ("गाना चला दो।", "play_music"),
        ("गाना रोक दो।", "pause_music"),
        ("गाना फिर से चलाओ।", "resume_music"),
        ("गाना बंद कर दो।", "stop_music"),
        ("आवाज़ कम कर दो।", "decrease_music_volume"),
        ("अगला गाना चलाओ।", "next_track"),
        ("बारिश कैसे होती है?", ""),
        ("पायथन में सूची और टपल का अंतर बताओ।", ""),
        ("साठ और अस्सी का औसत कितना है?", ""),
        ("इसे एक उदाहरण से समझाओ।", ""),
    ),
    "Hinglish": (
        ("Music play karo aur volume 40 percent kar do.", "play_music,set_music_volume"),
        ("Music pause kar do.", "pause_music"),
        ("Gana dobara chalao.", "resume_music"),
        ("Music band kar do.", "stop_music"),
        ("Volume kam karo.", "decrease_music_volume"),
        ("Kaunsa gana chal raha hai?", "get_music_status"),
        ("Mujhe machine learning ek example se samjhao.", ""),
        ("Python list aur tuple mein kya difference hai?", ""),
        ("Sixty aur eighty ka average kya hai?", ""),
        ("Isi example ko beginner ke liye explain karo.", ""),
    ),
}


def word_error_rate(reference: str, hypothesis: str) -> float | None:
    def words(text: str):
        text = normalize("NFC", text.casefold())
        return text.translate(str.maketrans("", "", ".,!?;:।")).split()

    expected, observed = words(reference), words(hypothesis)
    if not expected:
        return None
    previous = list(range(len(observed) + 1))
    for index, word in enumerate(expected, 1):
        row = [index]
        for column, actual in enumerate(observed, 1):
            row.append(min(row[-1] + 1, previous[column] + 1, previous[column - 1] + (word != actual)))
        previous = row
    return previous[-1] / len(expected)
