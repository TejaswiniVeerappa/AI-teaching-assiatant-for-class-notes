from typing import List, Tuple
import math
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocess import split_into_sentences, clean_text


def extract_keywords(text: str, top_k: int = 15, boost_terms: List[str] | None = None) -> List[str]:
    """Extract top keywords via TF-IDF across sentences.
    Boosts provided terms by a factor to encourage presence in top-k.
    """
    sentences = split_into_sentences(clean_text(text))
    if not sentences:
        return []

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english")
    X = vectorizer.fit_transform(sentences)
    tfidf_sum = X.sum(axis=0).A1
    terms = vectorizer.get_feature_names_out()

    scores = {t: s for t, s in zip(terms, tfidf_sum)}

    if boost_terms:
        for bt in boost_terms:
            bt_l = bt.lower().strip()
            if not bt_l:
                continue
            for t in list(scores.keys()):
                if bt_l in t:
                    scores[t] *= 1.5

    # Sort and pick top_k
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    keywords = [t for t, _ in ranked[:top_k]]
    return keywords


def find_highlight_sentences(text: str, keywords: List[str], top_n: int = 5) -> List[str]:
    sentences = split_into_sentences(clean_text(text))
    if not sentences:
        return []

    kw_set = {k.lower() for k in keywords}
    def score_sentence(s: str) -> float:
        tokens = [w.strip('.,:;!?()[]{}"\'').lower() for w in s.split()]
        if not tokens:
            return 0.0
        matches = sum(1 for w in tokens if any(k in w for k in kw_set))
        return matches / math.sqrt(len(tokens))

    scored = sorted(((score_sentence(s), s) for s in sentences), reverse=True)
    return [s for _, s in scored[:top_n]]
