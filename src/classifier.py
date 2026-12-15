"""
AI Finance Coach - Transaction Classifier
Combines rule-based pattern matching with lightweight NLP keyword scoring
to classify raw bank transaction descriptions into student budget categories.
"""

import re
from typing import Tuple, Dict, List

# Standard Student Budget Categories
CATEGORIES = [
    "Groceries",
    "Dining Out",
    "Books & Supplies",
    "Transportation",
    "Rent & Housing",
    "Utilities",
    "Entertainment",
    "Shopping",
    "Personal Care"
]

# Domain Keyword Map with weights
KEYWORD_DICTIONARY: Dict[str, Dict[str, float]] = {
    "Groceries": {
        "trader joe": 2.5, "trader joes": 2.5, "ralphs": 2.5, "vons": 2.5, "albertsons": 2.5, "whole foods": 2.5,
        "safeway": 2.5, "grocery": 2.0, "market": 1.5, "sprouts": 2.5, "supermarket": 2.0,
        "aldi": 2.5, "costco": 1.8, "target grocery": 2.0, "7-eleven": 1.2, "deli": 1.5
    },
    "Dining Out": {
        "starbucks": 2.5, "chipotle": 2.5, "in-n-out": 2.5, "mcdonald": 2.5, "mcdonalds": 2.5, "panda express": 2.5,
        "burger": 2.0, "coffee": 2.0, "cafe": 2.0, "restaurant": 2.0, "taco": 2.0, "pizza": 2.0,
        "boba": 2.5, "sushi": 2.5, "bar": 1.5, "pub": 1.5, "bakery": 1.8, "doordash": 2.2,
        "ubereats": 2.2, "grubhub": 2.2, "dining": 2.0, "diner": 2.0, "noodle": 2.0
    },
    "Books & Supplies": {
        "bookstore": 2.8, "csulb bookstore": 3.0, "textbook": 2.8, "textbooks": 2.8, "chegg": 2.8, "pearson": 2.5,
        "mcgraw": 2.5, "cengage": 2.5, "course materials": 2.5, "supplies": 1.8, "stationery": 2.0,
        "barnes & noble": 2.5, "campus store": 2.5, "lab manual": 2.5
    },
    "Transportation": {
        "chevron": 2.5, "shell": 2.5, "gas": 2.0, "exxon": 2.5, "mobil": 2.5, "arco": 2.5,
        "uber": 2.0, "lyft": 2.0, "parking": 2.2, "metro": 2.5, "transit": 2.2, "bus": 2.0,
        "evgo": 2.5, "chargepoint": 2.5, "dmv": 2.0, "caltrans": 2.0
    },
    "Rent & Housing": {
        "rent": 3.0, "apartment": 2.8, "leasing": 2.8, "property management": 2.8, "housing": 2.5,
        "landlord": 2.8, "dorm": 2.5, "residence hall": 2.5
    },
    "Utilities": {
        "edison": 2.8, "sce": 2.8, "water": 2.0, "electric": 2.5, "internet": 2.5, "spectrum": 2.8,
        "verizon": 2.5, "att": 2.5, "t-mobile": 2.5, "mint mobile": 2.8, "wifi": 2.2, "utility": 2.5,
        "gas co": 2.5, "waste": 2.0
    },
    "Entertainment": {
        "spotify": 2.8, "netflix": 2.8, "hulu": 2.8, "amc": 2.8, "regal": 2.8, "cinemark": 2.8,
        "steam": 2.8, "playstation": 2.8, "xbox": 2.8, "nintendo": 2.8, "concert": 2.5,
        "ticketmaster": 2.8, "theatre": 2.0, "disney+": 2.8, "apple music": 2.8
    },
    "Shopping": {
        "amazon": 1.8, "target": 1.8, "walmart": 1.8, "clothing": 2.0, "nike": 2.5, "adidas": 2.5,
        "zara": 2.5, "h&m": 2.5, "uniqlo": 2.5, "shoes": 2.0, "apparel": 2.0, "mall": 1.8,
        "best buy": 2.2, "apple com": 2.0
    },
    "Personal Care": {
        "cvs": 2.2, "walgreens": 2.2, "pharmacy": 2.5, "gym": 2.5, "fitness": 2.2, "salon": 2.5,
        "barber": 2.5, "hair": 2.0, "skincare": 2.2, "sephora": 2.5, "ulta": 2.5
    }
}


def clean_text(raw_text: str) -> str:
    """Cleans merchant description string for NLP matching while preserving intra-word hyphens."""
    text = raw_text.lower()
    # Remove store numbers, transaction IDs, trailing asterisks
    text = re.sub(r"#[0-9]+|\b\d{4,}\b|\*+", " ", text)
    text = re.sub(r"[^a-z0-9\s&+\-]", " ", text)
    return " ".join(text.split())


def classify_transaction(raw_description: str) -> Tuple[str, float, str]:
    """
    Classifies a transaction description into a category.
    Returns: (predicted_category, confidence_score, explanation)
    """
    normalized = clean_text(raw_description)
    scores: Dict[str, float] = {cat: 0.0 for cat in CATEGORIES}
    matched_clues: Dict[str, List[str]] = {cat: [] for cat in CATEGORIES}

    for category, keywords in KEYWORD_DICTIONARY.items():
        for kw, weight in keywords.items():
            # Word-boundary matching prevents false substrings (e.g. 'bar' in 'barber', 'gas' in 'vegas')
            if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", normalized):
                scores[category] += weight
                matched_clues[category].append(kw)

    best_category = max(scores, key=lambda c: scores[c])
    highest_score = scores[best_category]

    if highest_score <= 0.0:
        # Fallback category when no patterns match
        return ("Shopping", 0.40, "No strong keyword matches; classified under general Shopping / Discretionary")

    # Normalize score to confidence range [0.65, 0.99]
    confidence = min(0.99, max(0.65, 0.65 + (highest_score / 5.0) * 0.34))
    clues = ", ".join(f"'{c}'" for c in matched_clues[best_category])
    explanation = f"Matched keywords [{clues}] (weight score: {highest_score:.1f})"

    return (best_category, round(confidence, 2), explanation)


if __name__ == "__main__":
    test_descriptions = [
        "STARBUCKS STORE #0482 LONG BEACH",
        "TRADER JOES GROCERY 12",
        "CSULB BOOKSTORE TEXTBOOKS",
        "CHEVRON GAS STATION 902",
        "SPOTIFY USA MONTHLY SUB",
        "UNKNOWN CORNER HARDWARE"
    ]
    for d in test_descriptions:
        cat, conf, expl = classify_transaction(d)
        print(f"'{d}' -> {cat} (Confidence: {conf}) [{expl}]")
