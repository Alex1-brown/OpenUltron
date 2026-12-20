"""Train OpenUltron's small intent model from a JSONL dataset."""
import sys
from pathlib import Path
from openultron.neural import TinyIntentModel


def main():
    if len(sys.argv) != 2:
        print("Использование: python train_intents.py path/to/examples.jsonl")
        raise SystemExit(2)
    model = TinyIntentModel()
    model.train_defaults()
    count = model.train_jsonl(Path(sys.argv[1]))
    print(f"Добавлено обучающих примеров: {count}")
    print(f"Веса сохранены: {model.weights_path}")


if __name__ == "__main__":
    main()
