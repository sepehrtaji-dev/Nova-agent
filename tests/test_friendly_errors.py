import unittest

from utils.friendly_errors import friendly_error


class FriendlyErrorTests(unittest.TestCase):
    def test_connection_refused_explains_ollama(self):
        message = friendly_error(ConnectionError("[Errno 111] Connection refused"))
        self.assertIn("Ollama", message)
        self.assertIn("installed and running", message)

    def test_timeout_is_explained(self):
        message = friendly_error(TimeoutError("timed out"))
        self.assertIn("timed out", message)
        self.assertIn("try again", message)

    def test_missing_file_is_explained(self):
        message = friendly_error(FileNotFoundError("no such file"))
        self.assertIn("missing", message)

    def test_unknown_error_keeps_detail(self):
        message = friendly_error(ValueError("bad payload"))
        self.assertIn("bad payload", message)

    def test_empty_error_still_names_the_problem(self):
        message = friendly_error(RuntimeError())
        self.assertIn("RuntimeError", message)


if __name__ == "__main__":
    unittest.main()
