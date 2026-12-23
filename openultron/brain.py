import ast
import operator
import re
from datetime import datetime
from .neural import TinyIntentModel
from .reasoning import make_plan
from .skills import SkillManager
from .local_llm import LocalLLM
from .developer_mode import DeveloperMode, DeveloperModeError

OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_calculate(expression):
    if not isinstance(expression, str) or len(expression) > 200:
        raise ValueError("Выражение слишком длинное")
    tree = ast.parse(expression, mode="eval")
    def visit(node, depth=0):
        if depth > 20:
            raise ValueError("Слишком сложное выражение")
        if isinstance(node, ast.Expression):
            return visit(node.body, depth + 1)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if abs(node.value) > 1e12:
                raise ValueError("Числовая константа слишком велика")
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = visit(node.left, depth + 1), visit(node.right, depth + 1)
            if abs(left) > 1e50 or abs(right) > 1e50:
                raise ValueError("Операнд слишком велик")
            if isinstance(node.op, ast.Pow) and (abs(right) > 8 or abs(left) > 1e6):
                raise ValueError("Слишком большая степень")
            value = OPS[type(node.op)](left, right)
            if isinstance(value, (int, float)) and abs(value) > 1e100:
                raise ValueError("Результат слишком велик")
            return value
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.operand, depth + 1))
        raise ValueError("Разрешены только числа и операторы + - * / ** %")
    return visit(tree)


class OpenUltronBrain:
    def __init__(self, memory):
        self.memory = memory
        self.model = TinyIntentModel()
        self.skills = SkillManager()
        self.local_llm = LocalLLM()
        self.developer = DeveloperMode()
        self.model.train_defaults()

    def respond(self, message):
        self.memory.remember("user", message)
        intent = self.model.predict(message)
        low = message.lower().strip()
        if low.startswith("dev:"):
            parts = message.strip().split()
            action = parts[1].lower() if len(parts) > 1 else "help"
            try:
                if action == "help":
                    answer = (
                        "Developer Mode: dev: create NAME python|android; dev: files NAME; "
                        "dev: test NAME; dev: approve test NAME; dev: approve compile NAME; "
                        "dev: git-status NAME; dev: git-remote NAME; dev: read NAME PATH; "
                        "dev: write NAME PATH :: TEXT; dev: approve-write NAME PATH :: TEXT; "
                        "dev: generate NAME PATH :: TASK; dev: revise NAME PATH :: TASK; "
                        "dev: approve-revision NAME PATH; "
                        "dev: approve git-init|git-fetch|git-pull|git-push NAME; "
                        "dev: approve android-test NAME; dev: approve android-build NAME; "
                        "dev: open-android-studio NAME. "
                        "Тесты и сборки запускают код проекта и требуют отдельного подтверждения. "
                        "Рабочие папки: ~/.openultron/workspaces."
                    )
                elif action == "create" and len(parts) == 4:
                    answer = self.developer.create_workspace(parts[2], parts[3].lower())
                elif action == "files" and len(parts) == 3:
                    files = self.developer.list_files(parts[2])
                    answer = "\n".join(files) if files else "Файлы пока отсутствуют."
                elif action in {"test", "compile", "git-status", "git-remote", "git-log"} and len(parts) == 3:
                    task = {"test": "python-tests", "compile": "python-compile", "git-status": "git-status", "git-remote": "git-remote", "git-log": "git-log"}[action]
                    answer = self.developer.run_task(parts[2], task)
                elif action == "read" and len(parts) == 4:
                    answer = self.developer.read_file(parts[2], parts[3])
                elif action in {"generate", "revise"} and " :: " in message:
                    header, task_description = message.split(" :: ", 1)
                    request_parts = header.split()
                    if len(request_parts) != 4 or not task_description.strip():
                        answer = "Формат: dev: generate NAME PATH :: описание задачи"
                    else:
                        workspace_name, relative_path = request_parts[2], request_parts[3]
                        if action == "generate":
                            prompt = (
                                "Write a complete, runnable source file for the requested task. "
                                "Return only the file contents, without Markdown fences or explanation. "
                                "Use safe, conventional code and include basic error handling.\n"
                                f"File: {relative_path}\nTask: {task_description}"
                            )
                            generated = self.local_llm.generate(prompt, max_new_tokens=768, history=None).strip()
                            generated = re.sub(r"^```[a-zA-Z0-9_+-]*\s*|\s*```$", "", generated).strip()
                            if not generated:
                                raise DeveloperModeError("Модель вернула пустой файл.")
                            answer = self.developer.write_file(workspace_name, relative_path, generated)
                        else:
                            original = self.developer.read_file(workspace_name, relative_path)
                            proposal_path = relative_path + ".proposal"
                            prompt = (
                                "Revise the complete source file according to the task. "
                                "Preserve existing behavior unless the task requires a change. "
                                "Return only the complete replacement file contents, without Markdown fences or explanation.\n"
                                f"File: {relative_path}\nTask: {task_description}\n"
                                "----- CURRENT FILE -----\n" + original + "\n----- END CURRENT FILE -----"
                            )
                            proposed = self.local_llm.generate(prompt, max_new_tokens=768, history=None).strip()
                            proposed = re.sub(r"^```[a-zA-Z0-9_+-]*\s*|\s*```$", "", proposed).strip()
                            if not proposed:
                                raise DeveloperModeError("Модель вернула пустое предложение изменений.")
                            answer = self.developer.write_file(workspace_name, proposal_path, proposed)
                            answer += "\nОригинал не изменён. Проверь proposal-файл; для применения используй «dev: approve-revision NAME PATH»."
                elif action == "approve-revision" and len(parts) == 4:
                    workspace_name, relative_path = parts[2], parts[3]
                    proposed = self.developer.read_file(workspace_name, relative_path + ".proposal")
                    answer = self.developer.write_file(workspace_name, relative_path, proposed, approved_overwrite=True)
                elif action in {"write", "approve-write"} and " :: " in message:
                    header, content = message.split(" :: ", 1)
                    write_parts = header.split()
                    if len(write_parts) != 4:
                        answer = "Формат: dev: write NAME PATH :: TEXT"
                    else:
                        answer = self.developer.write_file(write_parts[2], write_parts[3], content, approved_overwrite=(action == "approve-write"))
                elif action == "approve" and len(parts) == 4:
                    task = {"test": "python-tests", "compile": "python-compile",
                            "android-test": "android-test", "android-build": "android-build",
                            "git-init": "git-init", "git-fetch": "git-fetch",
                            "git-pull": "git-pull", "git-push": "git-push"}.get(parts[2].lower())
                    if not task:
                        answer = "Неизвестная подтверждаемая задача. Введи «dev: help»."
                    else:
                        answer = self.developer.run_task(parts[3], task, approved=True)
                elif action == "open-android-studio" and len(parts) == 3:
                    answer = self.developer.open_android_studio(parts[2])
                else:
                    answer = "Неверный формат команды. Введи «dev: help»."
            except (DeveloperModeError, OSError, ValueError) as exc:
                answer = f"Developer Mode: {exc}"
        elif low.startswith(("обучить:", "учить:", "train:")):
            try:
                label, example = message.split(":", 1)[1].split("|", 1)
                self.model.learn_example(example.strip(), label.strip().lower())
                answer = f"Пример добавлен к метке «{label.strip()}» и сохранён на диске. Проверка: {self.model.predict(example.strip())}."
            except ValueError as exc:
                answer = f"Формат: обучить: greeting | добрый вечер. {exc}"
        elif low in {"статус", "status"}:
            model_state = (
                "файлы локальной LLM найдены"
                if self.local_llm.is_configured
                else "файлы локальной LLM не найдены"
            )
            answer = (
                "Статус OpenUltron: работает.\n"
                f"Языковая модель: {model_state}.\n"
                "Память: локальная SQLite с полнотекстовым поиском по истории и защитой от нерелевантного контекста.\n"
                "Облачные API: не используются."
            )
        # Help is an explicit command. Do not let the tiny intent classifier
        # turn unrelated questions (for example, "что такое гравитация?") into help.
        elif low in {"help", "помощь", "что ты умеешь"}:
            answer = (
                "Я умею: вычисления (12*(4+3)), время, заметки "
                "(«заметка: текст», «заметки»), планы («план: задача»), "
                "черновики навыков («навык: описание»), Developer Mode («dev: help»), статус («статус») и обучение "
                "(«обучить: greeting | добрый вечер»). "
                "Свободные вопросы обрабатываются локальной языковой моделью, "
                "если она установлена."
            )
        elif low.startswith(("заметка:", "note:")):
            self.memory.add_note(message.split(":", 1)[1].strip())
            answer = "Заметка сохранена локально."
        elif low in {"заметки", "notes"}:
            notes = self.memory.get_notes()
            answer = "\n".join(f"{i+1}. {n}" for i, n in enumerate(notes)) or "Заметок пока нет."
        elif intent == "time" and low in {
            "время", "дата", "который час", "сколько времени", "time", "what time"
        }:
            timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
            answer = f"Локальное время компьютера: {timestamp}"
        elif intent == "calculate":
            expr = re.sub(r"^(посчитай|вычисли|calculate)\s*", "", message, flags=re.I)
            try:
                answer = f"Результат: {safe_calculate(expr)}"
            except Exception as exc:
                answer = f"Не удалось вычислить: {exc}"
        elif low.startswith("план:"):
            answer = "План:\n" + "\n".join(f"{i+1}. {step}" for i, step in enumerate(make_plan(message.split(":", 1)[1])))
        elif low.startswith("навык:"):
            answer = self.skills.propose(message.split(":", 1)[1].strip())
        elif intent == "greeting" and low in {"привет", "здравствуй", "здравствуйте", "hello", "добрый день"}:
            answer = "Здравствуйте. Я работаю локально. Напишите «помощь»."
        else:
            try:
                history = self.memory.get_relevant_history(message, limit=8)
                answer = self.local_llm.generate(message, history=history)
            except FileNotFoundError:
                answer = (
                    "Свободный ответ недоступен: языковая модель ещё не установлена локально. "
                    "Команды, калькулятор, заметки и планировщик доступны. "
                    "Установите комплектную модель в папку models/base."
                )
            except Exception as exc:
                import traceback
                traceback.print_exc()
                answer = (
                    "Локальная языковая модель не запустилась. "
                    f"Ошибка: {type(exc).__name__}: {exc!r}. "
                    "Подробности напечатаны в окне запуска."
                )
        self.memory.remember("assistant", answer)
        return answer
