import tempfile
import unittest
from pathlib import Path

from openultron.developer_mode import DeveloperMode, DeveloperModeError


class DeveloperModeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dev = DeveloperMode(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_create_python_workspace(self):
        self.dev.create_workspace("sample", "python")
        self.assertTrue((Path(self.temp.name) / "sample" / "src" / "main.py").is_file())

    def test_create_android_workspace(self):
        self.dev.create_workspace("android_app", "android")
        root = Path(self.temp.name) / "android_app"
        self.assertTrue((root / "settings.gradle.kts").is_file())
        self.assertTrue((root / "app" / "src" / "main" / "AndroidManifest.xml").is_file())
        activity = next(root.rglob("MainActivity.java"))
        self.assertIn("package com.openultron.appandroidapp;", activity.read_text(encoding="utf-8"))
        self.assertEqual(activity.parent.name, "appandroidapp")

    def test_reject_path_traversal(self):
        self.dev.create_workspace("sample")
        with self.assertRaises(DeveloperModeError):
            self.dev.read_file("sample", "../outside.txt")

    def test_write_requires_confirmation_to_overwrite(self):
        self.dev.create_workspace("sample")
        self.dev.write_file("sample", "notes.txt", "first")
        with self.assertRaises(DeveloperModeError):
            self.dev.write_file("sample", "notes.txt", "second")
        self.dev.write_file("sample", "notes.txt", "second", approved_overwrite=True)
        self.assertEqual(self.dev.read_file("sample", "notes.txt"), "second")

    def test_build_requires_approval(self):
        self.dev.create_workspace("sample")
        message = self.dev.run_task("sample", "python-tests")
        self.assertIn("ТРЕБУЕТСЯ ПОДТВЕРЖДЕНИЕ", message)

    def test_unknown_task_rejected(self):
        self.dev.create_workspace("sample")
        with self.assertRaises(DeveloperModeError):
            self.dev.run_task("sample", "powershell")

    def test_invalid_workspace_name_rejected(self):
        with self.assertRaises(DeveloperModeError):
            self.dev.create_workspace("../escape")


if __name__ == "__main__":
    unittest.main()
