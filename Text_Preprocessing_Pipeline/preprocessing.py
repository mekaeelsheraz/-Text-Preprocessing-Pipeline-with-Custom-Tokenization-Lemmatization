"""
preprocessing.py
----------------
A modular, reusable text preprocessing pipeline featuring:
    - Text cleaning (lowercasing, punctuation/number/special-char removal)
    - Custom regex-based tokenization (not just a library default)
    - Stopword removal (NLTK list, with a custom fallback)
    - Lemmatization (NLTK WordNetLemmatizer)
    - Stemming (PorterStemmer) for comparison
    - Logging of each pipeline step
"""

import re
import string

import nltk
from nltk.stem import WordNetLemmatizer, PorterStemmer

# ---------------------------------------------------------------------------
# Make sure required NLTK data is available (downloads once, silent after).
# ---------------------------------------------------------------------------
for pkg, category in [("stopwords", "corpora"), ("wordnet", "corpora"),
                       ("omw-1.4", "corpora")]:
    try:
        nltk.data.find(f"{category}/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

from nltk.corpus import stopwords

# A small custom stopword list is kept as a fallback in case NLTK data is
# ever unavailable in the runtime environment (requirement: "own list OR
# NLTK stopwords" — we combine both for robustness).
CUSTOM_STOPWORDS = {
    "is", "the", "and", "a", "in", "of", "to", "it", "on", "for", "with",
    "at", "by", "an", "be", "this", "that", "are", "was", "were", "as",
    "or", "but", "so", "if", "then", "than", "too", "very", "am", "i",
}

try:
    NLTK_STOPWORDS = set(stopwords.words("english"))
except LookupError:
    NLTK_STOPWORDS = set()

STOPWORDS = NLTK_STOPWORDS | CUSTOM_STOPWORDS

LEMMATIZER = WordNetLemmatizer()
STEMMER = PorterStemmer()


def clean_text(text: str, remove_numbers: bool = True, verbose: bool = False) -> str:
    """
    Step 1: Clean raw text.
    - Lowercase
    - Remove punctuation & special characters
    - Optionally remove numbers
    - Collapse extra whitespace
    """
    if text is None:
        text = ""
    original = text
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Remove any remaining special characters (keep letters, digits, spaces)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    if remove_numbers:
        text = re.sub(r"\d+", " ", text)
    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    if verbose:
        print(f"[clean_text] '{original}' -> '{text}'")
    return text


def custom_tokenize(text: str, verbose: bool = False):
    r"""
    Step 2: Custom tokenizer implemented with regex (no library tokenizer).
    Splits on word boundaries: \b\w+\b
    """
    tokens = re.findall(r"\b\w+\b", text)
    if verbose:
        print(f"[custom_tokenize] tokens -> {tokens}")
    return tokens


def remove_stopwords(tokens, verbose: bool = False):
    """Step 3: Remove common stopwords from the token list."""
    filtered = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    if verbose:
        print(f"[remove_stopwords] tokens -> {filtered}")
    return filtered


def lemmatize_tokens(tokens, verbose: bool = False):
    """Step 4: Lemmatize tokens to their dictionary base form."""
    lemmas = [LEMMATIZER.lemmatize(t, pos="v") for t in tokens]
    # Run a second pass as a noun to catch plural nouns the verb-pass misses
    lemmas = [LEMMATIZER.lemmatize(t) for t in lemmas]
    if verbose:
        print(f"[lemmatize_tokens] tokens -> {lemmas}")
    return lemmas


def stem_tokens(tokens, verbose: bool = False):
    """Bonus: Stem tokens with PorterStemmer, for comparison with lemmatization."""
    stems = [STEMMER.stem(t) for t in tokens]
    if verbose:
        print(f"[stem_tokens] tokens -> {stems}")
    return stems


def preprocess(text: str, verbose: bool = False, use_stemming: bool = False):
    """
    Full pipeline (single reusable function):
        clean -> tokenize -> remove stopwords -> lemmatize (or stem)
    Returns a list of processed tokens.
    """
    if not text or not text.strip():
        if verbose:
            print("[preprocess] Empty input received.")
        return []

    cleaned = clean_text(text, verbose=verbose)
    tokens = custom_tokenize(cleaned, verbose=verbose)
    tokens = remove_stopwords(tokens, verbose=verbose)

    if use_stemming:
        tokens = stem_tokens(tokens, verbose=verbose)
    else:
        tokens = lemmatize_tokens(tokens, verbose=verbose)

    return tokens


class TextPreprocessor:
    """
    Class-based interface wrapping the same pipeline, for users who prefer
    an object-oriented API (e.g. for integrating into larger NLP systems).
    """

    def __init__(self, use_stemming: bool = False, verbose: bool = False):
        self.use_stemming = use_stemming
        self.verbose = verbose

    def process(self, text: str):
        return preprocess(text, verbose=self.verbose, use_stemming=self.use_stemming)

    def process_batch(self, texts):
        return [self.process(t) for t in texts]


if __name__ == "__main__":
    sample = "I am loving the new AI tools! They are running amazingly well."
    print("Input :", sample)
    print("Output:", preprocess(sample, verbose=True))
