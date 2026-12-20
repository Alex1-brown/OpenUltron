"""Tiny trainable intent classifier. Pure Python; weights persist as JSON."""
import json
import re
from pathlib import Path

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
    def __init__(self, weights_path=None):
        self.weights_path = Path(weights_path) if weights_path else Path.home() / ".openultron" / "model_weights.json"
        self.weights = {label: {} for label in LABELS}
        self.load()

    def train_defaults(self):
        if any(self.weights.values()):
            return
        for label, examples in LABELS.items():
            for text in examples:
                self._learn(text, label, 1.0)
        for text in ["пока", "не знаю", "расскажи историю", "почему небо синее"]:
            for label in LABELS:
                self._learn(text, label, -0.08)
        self.save()

    def _learn(self, text, label, rate):
        if label not in self.weights:
            raise ValueError("Неизвестная метка. Допустимые: " + ", ".join(self.weights))
        for key, value in features(text).items():
            weights = self.weights[label]
            weights[key] = weights.get(key, 0.0) + rate * value

    def predict(self, text):
        vec = features(text)
        scores = {
            label: sum(weights.get(k, 0.0) * v for k, v in vec.items())
            for label, weights in self.weights.items()
        }
        best = max(scores, key=scores.get)
        return best if scores[best] > 0.25 else "unknown"

    def learn_example(self, text, label):
        self._learn(text, label, 0.35)
        self.save()

    def save(self):
        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        self.weights_path.write_text(
            json.dumps(self.weights, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load(self):
        if not self.weights_path.exists():
            return
        try:
            data = json.loads(self.weights_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for label in self.weights:
                    values = data.get(label, {})
                    if isinstance(values, dict):
                        self.weights[label] = {
                            str(k): float(v) for k, v in values.items()
                            if isinstance(v, (int, float))
                        }
        except (OSError, ValueError, TypeError):
            # A damaged model file is ignored; defaults can be trained again.
            self.weights = {label: {} for label in LABELS}

    def train_jsonl(self, path):
        count = 0
        for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            text, label = item.get("text"), item.get("label")
            if not isinstance(text, str) or not text.strip() or label not in self.weights:
                raise ValueError(f"Неверная обучающая запись, строка {line_number}")
            self._learn(text, label, 0.35)
            count += 1
        self.save()
        return count
