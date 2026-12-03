"""Section 2 — NLP: text preprocessing.

Run:  python src/text_preprocessing.py
"""

import re


def clean_text(text: str) -> str:
    """Normalise text before it is used by an NLP/ML model."""
    text = text.strip()  # remove leading/trailing whitespace
    text = text.lower()  # lowercase so "Help" and "help" are the same word
    text = re.sub(r"\s+", " ", text)  # collapse repeated whitespace
    text = re.sub(r"[^\w\s]", "", text)  # remove punctuation
    return text


def main():
    sentences = [
        "   I NEED HELP!!! ",
        "My   password   doesn't   work...",
        "Where is the EXAM schedule?",
        "\tThe server,   the API, and the portal are DOWN!\n",
    ]
    print("=== Text preprocessing ===")
    for sentence in sentences:
        print(f"{sentence!r:50} -> {clean_text(sentence)!r}")


if __name__ == "__main__":
    main()
