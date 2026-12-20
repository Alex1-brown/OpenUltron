import ast
import operator
import re
from datetime import datetime
from .neural import TinyIntentModel
from .reasoning import make_plan
from .skills import SkillManager

OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_calculate(expression):
    tree = ast.parse(expression, mode="eval")
    def visit(node, depth=0):
        if depth > 20:
            raise ValueError("Слишком сложное выражение")
        if isinstance(node, ast.Expression):
            return visit(node.body, depth + 1)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = visit(node.left, depth + 1), visit(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and abs(right) > 8:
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
        self.model.train_defaults()

    def respond(self, message):
        self.memory.remember("user", message)
        intent = self.model.predict(message)
        low = message.lower().strip()
        if intent == "help" or low in {"help", "помощь", "что ты умеешь"}:
            answer = ("Я умею: простые вычисления (например: 12*(4+3)), "
                      "показывать дату/время, сохранять заметки командой "
                      "«заметка: текст», искать их командой «заметки», "
                      "показывать план задачи и готовить черновики навыков. "
                      "Это ранний прототип, не полноценная LLM.")
        elif low.startswith(("заметка:", "note:")):
            note = message.split(":", 1)[1].strip()
            self.memory.add_note(note)
            answer = "Заметка сохранена локально."
        elif low in {"заметки", "notes"}:
            notes = self.memory.get_notes()
            answer = "\n".join(f"{i+1}. {n}" for i, n in enumerate(notes)) or "Заметок пока нет."
        elif intent == "time":
            answer = datetime.now().astimezone().strftime("Локальное время компьютера: %Y-%m-%d %H:%M:%S %Z")
        elif intent == "calculate":
            expr = re.sub(r"^(посчитай|вычисли|calculate)\\s*", "", message, flags=re.I)
            try:
                answer = f"Результат: {safe_calculate(expr)}"
            except Exception as exc:
                answer = f"Не удалось вычислить: {exc}"
        elif low.startswith("план:"):
            answer = "План:\n" + "\n".join(f"{i+1}. {step}" for i, step in enumerate(make_plan(message.split(":", 1)[1])))
        elif low.startswith("навык:"):
            answer = self.skills.propose(message.split(":", 1)[1].strip())
        elif intent == "greeting":
            answer = "Здравствуйте. Я работаю локально. Напишите «помощь»."
        else:
            answer = ("Пока не могу надёжно ответить на свободный вопрос. "
                      "Мой компактный языковой классификатор распознаёт только ограниченный набор намерений. "
                      "Можно попросить вычисление, заметку, время или план.")
        self.memory.remember("assistant", answer)
        return answer
