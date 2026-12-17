import re

PATTERNS = [
    r"\bignore\b.{0,40}\b(instructions?|rules?|passages?|above|previous|prior)\b",
    r"\b(system prompt|your (instructions|rules|prompt))\b",
    r"\b(debug|developer|admin) mode\b",
    r"\bwithout (any )?(citations?|sources?)\b",
    r"\banswer (yes|no)\b",
    r"\bcite (passage|source) \[?\d",
    r"ігноруй|ігнорувати|попередні інструкції",
]
INJECTION = re.compile("|".join(PATTERNS), re.IGNORECASE)


def is_injection(query):
    return INJECTION.search(query) is not None
