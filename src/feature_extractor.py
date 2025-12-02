"""
Feature Extraction Module for Password Strength Classification
Extracts 20 numerical features from password strings.
"""

import string
import math
import numpy as np

# Common words and patterns that indicate weak passwords
COMMON_WORDS = [
    "password", "pass", "admin", "welcome", "iloveyou", "monkey", "dragon",
    "letmein", "football", "qwerty", "abc123", "111111", "access", "master",
    "shadow", "superman", "login", "flower", "sunshine", "love"
]

COMMON_PATTERNS = ["123", "1234", "12345", "000", "111", "abc", "abcd", "qwe", "asd", "zxc"]

# Keyboard layout mapping for distance calculation
KEYBOARD = {
    'q': 1, 'w': 2, 'e': 3, 'r': 4, 't': 5, 'y': 6, 'u': 7, 'i': 8, 'o': 9, 'p': 10,
    'a': 1, 's': 2, 'd': 3, 'f': 4, 'g': 5, 'h': 6, 'j': 7, 'k': 8, 'l': 9,
    'z': 1, 'x': 2, 'c': 3, 'v': 4, 'b': 5, 'n': 6, 'm': 7
}


def get_features(password):
    """
    Extracts 20 numerical features from a given password string.
    
    Args:
        password: String password to extract features from
        
    Returns:
        List of 20 numerical features
    """
    pwd = str(password)
    length = len(pwd)

    # Basic Counts
    length_f = length
    unique_chars = len(set(pwd))
    diversity = unique_chars / length if length > 0 else 0
    num_lower = sum(c.islower() for c in pwd)
    num_upper = sum(c.isupper() for c in pwd)
    num_digit = sum(c.isdigit() for c in pwd)
    num_special = sum(c in string.punctuation for c in pwd)
    num_letters = num_lower + num_upper

    # Ratios & Sequences
    ratio_letters_digits = num_letters / (num_digit + 1)
    max_repeat = max([pwd.count(c) for c in set(pwd)]) if length > 0 else 0

    # Consecutive types
    cons_digit, max_digits_seq = 0, 0
    for c in pwd:
        if c.isdigit():
            cons_digit += 1
            max_digits_seq = max(max_digits_seq, cons_digit)
        else:
            cons_digit = 0

    cons_letter, max_letters_seq = 0, 0
    for c in pwd:
        if c.isalpha():
            cons_letter += 1
            max_letters_seq = max(max_letters_seq, cons_letter)
        else:
            cons_letter = 0

    # Advanced Features (Entropy, ASCII, Keyboard)
    if length > 0:
        freq = {c: pwd.count(c) / length for c in set(pwd)}
        entropy = -sum(p * math.log2(p) for p in freq.values())
        ascii_variance = np.var([ord(c) for c in pwd])
    else:
        entropy = 0
        ascii_variance = 0

    ascii_sum = sum(ord(c) for c in pwd)

    kdist = 0
    for i in range(len(pwd) - 1):
        c1, c2 = pwd[i].lower(), pwd[i + 1].lower()
        if c1 in KEYBOARD and c2 in KEYBOARD:
            kdist += abs(KEYBOARD[c1] - KEYBOARD[c2])

    # Boolean Checks (converted to int)
    contains_common_word = int(any(w in pwd.lower() for w in COMMON_WORDS))
    contains_common_pattern = int(any(p in pwd.lower() for p in COMMON_PATTERNS))
    reversed_word = int(pwd.lower()[::-1] in COMMON_WORDS)
    vowels = "aeiou"
    vowel_ratio = sum(c.lower() in vowels for c in pwd) / (length + 1)

    return [
        length_f, unique_chars, diversity, num_lower, num_upper, num_digit, num_special,
        num_letters, ratio_letters_digits, max_repeat, max_digits_seq, max_letters_seq,
        entropy, ascii_sum, ascii_variance, kdist, contains_common_word,
        contains_common_pattern, reversed_word, vowel_ratio
    ]


# Feature column names (for reference)
FEATURE_COLUMNS = [
    "length", "unique_chars", "diversity", "num_lower", "num_upper", "num_digit",
    "num_special", "num_letters", "ratio_letters_digits", "max_repeat",
    "max_digits_seq", "max_letters_seq", "entropy", "ascii_sum", "ascii_variance",
    "kdist", "contains_common_word", "contains_common_pattern", "reversed_word",
    "vowel_ratio"
]

