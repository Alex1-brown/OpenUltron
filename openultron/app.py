from .brain import OpenUltronBrain
from .memory import Memory


def run():
    memory = Memory()
    brain = OpenUltronBrain(memory)
    print("OpenUltron 0.1 — offline hybrid assistant")
    model_status = "файлы локальной LLM найдены" if brain.local_llm.is_configured else "локальная LLM не установлена"
    print(f"Модель: {model_status}")
    print("Напишите «помощь» для списка возможностей. Выход: exit")
    try:
        while True:
            try:
                message = input("\nВы: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nOpenUltron: завершение.")
                break
            if message.lower() in {"exit", "quit", "выход"}:
                print("OpenUltron: до встречи.")
                break
            if not message:
                continue
            answer = brain.respond(message)
            print(f"OpenUltron: {answer}")
    finally:
        memory.close()
