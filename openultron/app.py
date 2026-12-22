import sys

from .brain import OpenUltronBrain
from .memory import Memory


def _configure_console():
    """Use UTF-8 for Windows terminal and piped input/output."""
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def run():
    _configure_console()
    memory = Memory()
    brain = OpenUltronBrain(memory)
    print("OpenUltron 0.1 — offline hybrid assistant")
    model_status = (
        "файлы локальной LLM найдены"
        if brain.local_llm.is_configured
        else "локальная LLM не установлена"
    )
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
