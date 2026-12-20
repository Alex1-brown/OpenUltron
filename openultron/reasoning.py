def make_plan(task):
    """A transparent heuristic planner; it does not claim deep reasoning."""
    task = task.strip()
    if not task:
        return ["Уточнить цель."]
    return [
        f"Уточнить ожидаемый результат: {task}",
        "Определить входные данные и ограничения.",
        "Разбить работу на небольшие проверяемые шаги.",
        "Выполнить каждый шаг и проверить результат.",
        "Сохранить итог и отметить оставшиеся проблемы.",
    ]
