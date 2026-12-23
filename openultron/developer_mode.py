"""Guarded project workspaces for OpenUltron Developer Mode.

This is a workspace boundary and command allowlist, NOT an OS-level sandbox.
Only use build/test execution on projects you trust.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

MAX_TEXT_BYTES = 1_000_000
NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}$")
ALLOWED_TASKS = {
    "python-tests", "python-compile", "git-status", "git-diff", "git-remote", "git-log",
    "git-init", "git-fetch", "git-pull", "git-push", "android-test", "android-build",
}


class DeveloperModeError(ValueError):
    """A workspace or Developer Mode request was rejected."""


class DeveloperMode:
    def __init__(self, workspace_root: str | Path | None = None):
        self.root = Path(workspace_root or (Path.home() / ".openultron" / "workspaces")).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _name(self, name: str) -> str:
        if not isinstance(name, str) or not NAME_RE.fullmatch(name):
            raise DeveloperModeError("Имя проекта: 1–40 символов, латиница, цифры, _ или -.")
        return name

    def workspace(self, name: str) -> Path:
        path = (self.root / self._name(name)).resolve()
        if path.parent != self.root:
            raise DeveloperModeError("Путь проекта выходит за пределы рабочей области.")
        if not path.is_dir():
            raise DeveloperModeError(f"Рабочая область «{name}» не найдена.")
        return path

    def create_workspace(self, name: str, kind: str = "python") -> str:
        name = self._name(name)
        if kind not in {"python", "android"}:
            raise DeveloperModeError("Тип проекта должен быть python или android.")
        target = self.root / name
        if target.exists():
            raise DeveloperModeError("Такая рабочая область уже существует; перезапись запрещена.")
        target.mkdir(parents=True)
        if kind == "python":
            (target / "src").mkdir()
            (target / "tests").mkdir()
            (target / "src" / "main.py").write_text(
                'def main():\n    print("Hello from OpenUltron")\n\n\nif __name__ == "__main__":\n    main()\n',
                encoding="utf-8",
            )
            (target / "tests" / "test_smoke.py").write_text(
                "import unittest\n\nclass SmokeTest(unittest.TestCase):\n    def test_project_starts(self):\n        self.assertTrue(True)\n\nif __name__ == '__main__':\n    unittest.main()\n",
                encoding="utf-8",
            )
            (target / "README.md").write_text(f"# {name}\n\nPython workspace created by OpenUltron Developer Mode.\n", encoding="utf-8")
        else:
            app_id = "com.openultron.app" + re.sub(r"[^a-z0-9]", "", name.lower())
            (target / "app" / "src" / "main" / "java" / "com" / "openultron" / re.sub(r"[^a-z0-9]", "", name.lower())).mkdir(parents=True)
            (target / "app" / "src" / "main").mkdir(parents=True, exist_ok=True)
            (target / "settings.gradle.kts").write_text(
                f'pluginManagement {{ repositories {{ google(); mavenCentral(); gradlePluginPortal() }} }}\n'
                f'dependencyResolutionManagement {{ repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS); repositories {{ google(); mavenCentral() }} }}\n'
                f'rootProject.name = "{name}"\ninclude(":app")\n',
                encoding="utf-8",
            )
            (target / "build.gradle.kts").write_text(
                'plugins { id("com.android.application") version "8.7.3" apply false }\n',
                encoding="utf-8",
            )
            (target / "app" / "build.gradle.kts").write_text(
                'plugins { id("com.android.application") }\n\n'
                'android {\n'
                f'    namespace = "{app_id}"\n'
                '    compileSdk = 35\n'
                '    defaultConfig {\n'
                f'        applicationId = "{app_id}"\n'
                '        minSdk = 23\n        targetSdk = 35\n'
                '        versionCode = 1\n        versionName = "1.0"\n'
                '    }\n}\n',
                encoding="utf-8",
            )
            (target / "app" / "src" / "main" / "AndroidManifest.xml").write_text(
                '<?xml version="1.0" encoding="utf-8"?>\n'
                '<manifest xmlns:android="http://schemas.android.com/apk/res/android">\n'
                '  <application android:theme="@android:style/Theme.Material.Light.NoActionBar" android:label="' + name + '">\n'
                '    <activity android:name=".MainActivity" android:exported="true">\n'
                '      <intent-filter>\n'
                '        <action android:name="android.intent.action.MAIN" />\n'
                '        <category android:name="android.intent.category.LAUNCHER" />\n'
                '      </intent-filter>\n'
                '    </activity>\n  </application>\n</manifest>\n',
                encoding="utf-8",
            )
            package_dir = target / "app" / "src" / "main" / "java" / "com" / "openultron" / re.sub(r"[^a-z0-9]", "", name.lower())
            package_dir.mkdir(parents=True, exist_ok=True)
            (package_dir / "MainActivity.java").write_text(
                f'package {app_id};\n\n'
                'import android.app.Activity;\nimport android.os.Bundle;\nimport android.widget.TextView;\n\n'
                'public class MainActivity extends Activity {\n'
                '  @Override public void onCreate(Bundle state) {\n'
                '    super.onCreate(state);\n'
                '    TextView view = new TextView(this);\n'
                '    view.setText("Hello from OpenUltron Developer Mode");\n'
                '    view.setTextSize(22);\n'
                '    setContentView(view);\n'
                '  }\n}\n',
                encoding="utf-8",
            )
            (target / "README.md").write_text(
                f"# {name}\n\nAndroid starter project. Open this folder in Android Studio.\n"
                "Requires Android Studio, Android SDK, JDK 17, and Gradle 8.9+ (or a generated Gradle wrapper).\n",
                encoding="utf-8",
            )
        return f"Создан {kind}-проект: {target}"

    def _safe_file(self, name: str, relative_path: str) -> Path:
        root = self.workspace(name)
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise DeveloperModeError("Нужно указать относительный путь к файлу.")
        candidate = (root / relative_path).resolve()
        if candidate != root and root not in candidate.parents:
            raise DeveloperModeError("Доступ за пределами рабочей области запрещён.")
        return candidate

    def list_files(self, name: str, limit: int = 200) -> list[str]:
        root = self.workspace(name)
        found = []
        for path in sorted(root.rglob('*')):
            if path.is_file() and not any(part in {'.git', '.gradle', 'build', '.idea'} for part in path.parts):
                found.append(path.relative_to(root).as_posix())
                if len(found) >= max(1, min(int(limit), 500)):
                    break
        return found

    def read_file(self, name: str, relative_path: str) -> str:
        path = self._safe_file(name, relative_path)
        if not path.is_file():
            raise DeveloperModeError("Файл не найден.")
        if path.stat().st_size > MAX_TEXT_BYTES:
            raise DeveloperModeError("Файл слишком большой для текстового просмотра (лимит 1 МБ).")
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise DeveloperModeError("Файл не является UTF-8 текстом.") from exc

    def write_file(self, name: str, relative_path: str, content: str, approved_overwrite: bool = False) -> str:
        path = self._safe_file(name, relative_path)
        if not isinstance(content, str) or len(content.encode("utf-8")) > MAX_TEXT_BYTES:
            raise DeveloperModeError("Текстовый файл ограничен размером 1 МБ.")
        if path.exists() and not approved_overwrite:
            raise DeveloperModeError("Файл уже существует. Для замены требуется явное подтверждение.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Файл сохранён: {path.relative_to(self.workspace(name))}"

    def _android_command(self, root: Path, task: str) -> list[str]:
        wrapper = root / ("gradlew.bat" if os.name == "nt" else "gradlew")
        gradle = str(wrapper) if wrapper.is_file() else shutil.which("gradle")
        if not gradle:
            raise DeveloperModeError("Gradle не найден. Установи Android Studio/Gradle или добавь Gradle в PATH.")
        if task == "android-test":
            return [gradle, "test"]
        return [gradle, "assembleDebug"]

    def run_task(self, name: str, task: str, approved: bool = False, timeout: int = 600) -> str:
        if task not in ALLOWED_TASKS:
            raise DeveloperModeError(f"Команда «{task}» не разрешена. Доступно: {', '.join(sorted(ALLOWED_TASKS))}.")
        root = self.workspace(name)
        if task in {"python-tests", "python-compile", "git-init", "git-fetch", "git-pull", "git-push", "android-test", "android-build"} and not approved:
            return "ТРЕБУЕТСЯ ПОДТВЕРЖДЕНИЕ: выполнение тестов/сборки запускает код проекта. Повтори команду с явным подтверждением."
        if task == "python-tests":
            if not (root / "tests").is_dir():
                raise DeveloperModeError("В проекте нет папки tests.")
            command = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
        elif task == "python-compile":
            command = [sys.executable, "-m", "compileall", "-q", "."]
        elif task == "git-status":
            command = ["git", "status", "--short", "--branch"]
        elif task == "git-diff":
            command = ["git", "diff", "--"]
        elif task == "git-remote":
            command = ["git", "remote", "-v"]
        elif task == "git-log":
            command = ["git", "log", "-5", "--oneline"]
        elif task == "git-init":
            command = ["git", "init"]
        elif task == "git-fetch":
            command = ["git", "fetch", "--all"]
        elif task == "git-pull":
            command = ["git", "pull", "--ff-only"]
        elif task == "git-push":
            command = ["git", "push"]
        else:
            if not (root / "settings.gradle.kts").is_file() and not (root / "settings.gradle").is_file():
                raise DeveloperModeError("В выбранной папке не найден Gradle Android-проект.")
            command = self._android_command(root, task)
        try:
            result = subprocess.run(
                command, cwd=root, stdin=subprocess.DEVNULL,
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=max(1, min(int(timeout), 900)),
                shell=False, check=False,
            )
        except subprocess.TimeoutExpired:
            return f"ОШИБКА: команда остановлена по тайм-ауту ({timeout} секунд)."
        output = (result.stdout + ("\n" + result.stderr if result.stderr else "")).strip()
        output = output[-12000:] if output else "(нет вывода)"
        return f"Команда: {' '.join(command)}\nКод завершения: {result.returncode}\n{output}"

    def open_android_studio(self, name: str) -> str:
        root = self.workspace(name)
        if os.name != "nt":
            raise DeveloperModeError("Автоматическое открытие Android Studio сейчас поддерживается только в Windows.")
        candidates = [
            os.environ.get("ANDROID_STUDIO"),
            os.path.expandvars(r"%ProgramFiles%\Android\Android Studio\bin\studio64.exe"),
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\Android Studio\bin\studio64.exe"),
        ]
        executable = next((Path(p) for p in candidates if p and Path(p).is_file()), None)
        if executable is None:
            raise DeveloperModeError("Android Studio не найдена. Установи её или задай переменную ANDROID_STUDIO.")
        subprocess.Popen([str(executable), str(root)], cwd=str(root), shell=False)
        return f"Открываю проект в Android Studio: {root}"
