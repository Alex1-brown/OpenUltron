import unittest
from unittest.mock import patch
from openultron.app import _configure_console


class WindowsConsoleTests(unittest.TestCase):
    def test_console_uses_utf8_and_replaces_encoding_errors(self):
        class FakeStream:
            def __init__(self):
                self.kwargs = None

            def reconfigure(self, **kwargs):
                self.kwargs = kwargs

        stdout = FakeStream()
        stderr = FakeStream()
        with patch("openultron.app.sys.stdout", stdout), patch("openultron.app.sys.stderr", stderr):
            _configure_console()
        expected = {"encoding": "utf-8", "errors": "replace"}
        self.assertEqual(stdout.kwargs, expected)
        self.assertEqual(stderr.kwargs, expected)


if __name__ == "__main__":
    unittest.main()
