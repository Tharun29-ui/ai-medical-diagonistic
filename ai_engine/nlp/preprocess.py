from __future__ import annotations

from typing import List

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def ensure_nltk_resources() -> None:
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("corpora/stopwords", "stopwords"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("corpora/wordnet", "wordnet"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def _to_wordnet_pos(tag: str) -> str:
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("N"):
        return wordnet.NOUN
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def preprocess_text(text: str) -> List[str]:
    ensure_nltk_resources()

    tokens = word_tokenize(text.lower())
    alpha_tokens = [t for t in tokens if any(ch.isalpha() for ch in t)]

    stop_words = set(stopwords.words("english"))
    filtered = [t for t in alpha_tokens if t not in stop_words]

    tagged = nltk.pos_tag(filtered)
    lemmatizer = WordNetLemmatizer()

    extracted: List[str] = []
    for token, tag in tagged:
        wn_pos = _to_wordnet_pos(tag)
        lemma = lemmatizer.lemmatize(token, wn_pos)
        if tag.startswith("NN") or tag.startswith("JJ"):
            extracted.append(lemma)

    return extracted


if __name__ == "__main__":
    sample = "I have had very high fever and severe headache with body pain for three days."
    print(preprocess_text(sample))
