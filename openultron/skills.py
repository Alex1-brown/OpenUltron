"""Guarded skill drafts. Generated Python is never auto-enabled or auto-run."""
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT = Path.home() / ".openultron"
DRAFTS = ROOT / "skill_drafts"
FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "__import__", "open", "input",
    "getattr", "setattr", "delattr", "globals", "locals", "vars",
}
FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "socket", "ctypes", "shutil", "pathlib",
    "builtins", "importlib", "runpy", "multiprocessing", "tempfile",
}


class SkillManager:
    def __init__(self):
        DRAFTS.mkdir(parents=True, exist_ok=True)

    def propose(self, description):
        slug = re.sub(r"[^a-z0-9_]+", "_", description.lower()).strip("_")[:24] or "skill"
        suffix = hashlib.sha256(description.encode("utf-8")).hexdigest()[:8]
        slug = f"{slug}_{suffix}"
        path = DRAFTS / f"{slug}.py"
        if path.exists():
            return f"Черновик уже существует: {path}"
        source = (
            '"""Черновик навыка OpenUltron. Требует ручной проверки."""\n'
            'def run(text):\n'
            f'    # Задача для разработчика: {description[:160]!r}\n'
            '    return {"status": "draft", "message": "Навык ещё не реализован"}\n'
        )
        report = self.check_source(source)
        path.write_text(source, encoding="utf-8")
        (DRAFTS / f"{slug}.json").write_text(
            json.dumps({"description": description, "status": "draft",
                        "static_check": report}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        return f"Создан черновик навыка: {path}\nПроверка: {report}\nОн не активирован и не исполнялся."

    @staticmethod
    def check_source(source):
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            return f"ОШИБКА синтаксиса: {exc}"
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]]
                if any(name in FORBIDDEN_IMPORTS for name in names):
                    return "ОТКЛОНЕНО: запрещённый импорт"
            if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
                return f"ОТКЛОНЕНО: запрещённое имя {node.id}"
            if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_NAMES:
                return f"ОТКЛОНЕНО: запрещённый атрибут {node.attr}"
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                return "ОТКЛОНЕНО: доступ к dunder-атрибуту"
        return "ПРОЙДЕНА базовая статическая проверка (не гарантия безопасности)"
