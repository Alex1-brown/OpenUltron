import unittest
from unittest.mock import patch
from openultron.app import _configure_console


class WindowsConsoleTests(unittest.TestCase):
    def test_console_encoding_errors_are_replaced_not_raised(self):
        class FakeStream:
            def __init__(self):
                self.kwargs = None

            def reconfigure(self, **kwargs):
                self.kwargs = kwargs

        stdout = FakeStream()
        stderr = FakeStream()
        with patch("openultron.app.sys.stdout", stdout), patch("openultron.app.sys.stderr", stderr):
            _configure_console()
        self.assertEqual(stdout.kwargs, {"errors": "replace"})
        self.assertEqual(stderr.kwargs, {"errors": "replace"})


if __name__ == "__main__":
    unittest.main()
