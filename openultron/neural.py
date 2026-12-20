"""Tiny online intent classifier; pure Python, no pretrained model."""
import math
import re

LABELS = {
    "greeting": ["привет", "здравствуй", "hello", "добрый день"],
    "help": ["помощь", "что ты умеешь", "help", "команды"],
    "time": ["который час", "сколько времени", "дата", "время", "what time"],
    "calculate": ["посчитай", "вычисли", "calculate", "сколько будет"],
}


def features(text):
    words = re.findall(r"[a-zа-яё0-9]+", text.lower())
    result = {"bias": 1.0}
    for word in words:
        result["w:" + word] = result.get("w:" + word, 0.0) + 1.0
    for a, b in zip(words, words[1:]):
        key = "b:" + a + "_" + b
        result[key] = result.get(key, 0.0) + 0.5
    return result


class TinyIntentModel:
    def __init__(self):
        self.weights = {label: {} for label in LABELS}

    def train_defaults(self):
        for label, examples in LABELS.items():
            for text in examples:
                self._learn(text, label, 1.0)
        # Negative examples reduce common false positives.
        for text in ["пока", "не знаю", "расскажи историю", "почему небо синее"]:
            for label in LABELS:
                self._learn(text, label, -0.08)

    def _learn(self, text, label, rate):
        for key, value in features(text).items():
            weights = self.weights[label]
            weights[key] = weights.get(key, 0.0) + rate * value

    def predict(self, text):
        vec = features(text)
        scores = {}
        for label, weights in self.weights.items():
            scores[label] = sum(weights.get(k, 0.0) * v for k, v in vec.items())
        best = max(scores, key=scores.get)
        return best if scores[best] > 0.25 else "unknown"

    def learn_example(self, text, label):
        if label not in self.weights:
            raise ValueError("Неизвестное намерение")
        self._learn(text, label, 0.2)
