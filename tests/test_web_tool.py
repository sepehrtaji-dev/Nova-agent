import unittest
import threading

from agent.verifier import Verifier
from tools.web import WebSearchTool


class WebFetchSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tool = WebSearchTool()

    def test_rejects_non_http_scheme(self):
        with self.assertRaises(ValueError):
            self.tool._validate_public_url("file:///etc/passwd")

    def test_rejects_loopback_ip(self):
        with self.assertRaises(ValueError):
            self.tool._validate_public_url("http://127.0.0.1/")

    def test_rejects_local_hostname(self):
        with self.assertRaises(ValueError):
            self.tool._validate_public_url("http://localhost/")

    def test_rejects_credentials_in_url(self):
        with self.assertRaises(ValueError):
            self.tool._validate_public_url("https://user:pass@example.com/")

    def test_rejects_nonstandard_port(self):
        with self.assertRaises(ValueError):
            self.tool._validate_public_url("https://example.com:444/")

    def test_fetch_returns_clear_error_for_local_url(self):
        result = self.tool.fetch({"url": "http://127.0.0.1/"})
        self.assertTrue(result.startswith("WEB_FETCH_ERROR:"))

    def test_html_extractor_preserves_content_inside_forms(self):
        html = """
            <html><body>
              <form id="aspnetForm">
                <input type="hidden" name="__VIEWSTATE" value="x">
                <h1>Account overview</h1>
                <div>Important WebForms page content</div>
              </form>
            </body></html>
        """
        text = self.tool._extract_html_text(html)
        self.assertIn("Account overview", text)
        self.assertIn("Important WebForms page content", text)

    def test_html_extractor_still_omits_well_formed_navigation(self):
        html = """
            <nav>Navigation links</nav>
            <main><h1>Article title</h1><p>Article body</p></main>
            <aside>Related links</aside>
            <footer>Footer links</footer>
        """
        text = self.tool._extract_html_text(html)
        self.assertNotIn("Navigation links", text)
        self.assertNotIn("Related links", text)
        self.assertNotIn("Footer links", text)
        self.assertIn("Article title", text)
        self.assertIn("Article body", text)

    def test_html_extractor_recovers_content_after_unclosed_navigation(self):
        html = """
            <nav>Broken navigation
            <main><h1>Main page title</h1><p>Visible page content</p></main>
        """
        text = self.tool._extract_html_text(html)
        self.assertIn("Main page title", text)
        self.assertIn("Visible page content", text)

    def test_html_extractor_recovers_content_after_unclosed_aside_and_footer(self):
        for tag in ("aside", "footer"):
            with self.subTest(tag=tag):
                html = f"<{tag}>Broken wrapper <main><p>Page content after {tag}</p></main>"
                text = self.tool._extract_html_text(html)
                self.assertIn(f"Page content after {tag}", text)

    def test_verifier_rejects_empty_or_malformed_fetch_result(self):
        verifier = Verifier(tools=None)
        result = verifier.verify("web_fetch", {"url": "https://example.com"}, "WEB_FETCH_SUCCESS")
        self.assertEqual(result.status, "unverifiable")

    def test_verifier_confirms_structured_fetch_result(self):
        verifier = Verifier(tools=None)
        result = (
            "WEB_FETCH_SUCCESS\n"
            "URL: https://example.com/article\n"
            "Content-Type: text/html\n"
            "Characters: 12\n"
            "BEGIN_PAGE_TEXT\n"
            "Hello webpage\n"
            "END_PAGE_TEXT"
        )
        verification = verifier.verify("web_fetch", {"url": "https://example.com"}, result)
        self.assertTrue(verification.confirmed())

    def test_verifier_rejects_unsafe_fetch_url(self):
        verifier = Verifier(tools=None)
        result = (
            "WEB_FETCH_SUCCESS\n"
            "URL: javascript:alert(1)\n"
            "BEGIN_PAGE_TEXT\n"
            "Hello\n"
            "END_PAGE_TEXT"
        )
        verification = verifier.verify("web_fetch", {}, result)
        self.assertEqual(verification.status, "failed")


if __name__ == "__main__":
    unittest.main()

class WebFetchTransportRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tool = WebSearchTool()

    def test_dns_answer_with_any_private_address_is_rejected(self):
        from unittest.mock import patch
        import socket

        public = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        private = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.10.0.8", 443))
        with patch("tools.web.socket.getaddrinfo", return_value=[public, private]):
            with self.assertRaisesRegex(ValueError, "non-public IP"):
                self.tool._resolve_public_url("https://mixed-answer.example/")

    def test_redirect_handler_refuses_redirect_to_loopback(self):
        from unittest.mock import patch
        from urllib.request import HTTPRedirectHandler
        import socket

        public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

        class RedirectingOpener:
            def __init__(self, handlers):
                redirect_types = [
                    item for item in handlers
                    if isinstance(item, type)
                    and issubclass(item, HTTPRedirectHandler)
                    and item is not HTTPRedirectHandler
                ]
                self.redirect_handler_type = redirect_types[0]

            def open(self, request, timeout):
                handler = self.redirect_handler_type()
                return handler.redirect_request(
                    request, None, 302, "Found", {}, "http://127.0.0.1/private",
                )

        with patch("tools.web.socket.getaddrinfo", return_value=public), patch(
            "tools.web.urllib.request.build_opener",
            side_effect=lambda *handlers: RedirectingOpener(handlers),
        ):
            result = self.tool.fetch({"url": "https://public.example/start"})

        self.assertTrue(result.startswith("WEB_FETCH_ERROR:"), result)
        self.assertIn("non-public IP", result)

    def test_final_response_url_is_validated_even_if_transport_returns_it(self):
        from unittest.mock import patch
        from email.message import Message
        import socket

        public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

        class FakeResponse:
            def __init__(self):
                self.headers = Message()
                self.headers["Content-Type"] = "text/plain; charset=utf-8"

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self, _size=-1):
                return b"unexpected private response"

            def geturl(self):
                return "http://127.0.0.1/internal"

        class FakeOpener:
            def open(self, _request, timeout):
                return FakeResponse()

        with patch("tools.web.socket.getaddrinfo", return_value=public), patch(
            "tools.web.urllib.request.build_opener", return_value=FakeOpener(),
        ):
            result = self.tool.fetch({"url": "https://public.example/start"})

        self.assertTrue(result.startswith("WEB_FETCH_ERROR:"), result)
        self.assertIn("non-public IP", result)

    def test_fetch_closes_blocked_response_when_cancelled(self):
        from email.message import Message
        from unittest.mock import patch
        import socket

        public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        read_started = threading.Event()
        response_closed = threading.Event()
        cancel_event = threading.Event()

        class BlockingResponse:
            def __init__(self):
                self.headers = Message()
                self.headers["Content-Type"] = "text/plain; charset=utf-8"

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                self.close()
                return False

            def read(self, _size=-1):
                read_started.set()
                if not response_closed.wait(2):
                    raise AssertionError("response was not closed after cancellation")
                raise OSError("response closed")

            def close(self):
                response_closed.set()

            def geturl(self):
                return "https://public.example/start"

        response = BlockingResponse()

        class FakeOpener:
            def open(self, _request, timeout):
                return response

        def cancel_after_read_starts():
            self.assertTrue(read_started.wait(1))
            cancel_event.set()

        canceller = threading.Thread(target=cancel_after_read_starts, daemon=True)
        with patch("tools.web.socket.getaddrinfo", return_value=public), patch(
            "tools.web.urllib.request.build_opener", return_value=FakeOpener(),
        ):
            canceller.start()
            from agent.cancellation import GenerationCancelled
            with self.assertRaises(GenerationCancelled):
                self.tool.fetch(
                    {"url": "https://public.example/start"},
                    cancel_event=cancel_event,
                )
        canceller.join(timeout=1)
        self.assertTrue(response_closed.is_set())

    def test_response_size_limit_stops_oversized_pages(self):
        from unittest.mock import patch
        from email.message import Message
        import socket

        public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

        class FakeResponse:
            def __init__(self):
                self.headers = Message()
                self.headers["Content-Type"] = "text/plain; charset=utf-8"
                self.read_size = None

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self, size=-1):
                self.read_size = size
                return b"x" * size

            def geturl(self):
                return "https://public.example/start"

        response = FakeResponse()

        class FakeOpener:
            def open(self, _request, timeout):
                return response

        with patch("tools.web.socket.getaddrinfo", return_value=public), patch(
            "tools.web.urllib.request.build_opener", return_value=FakeOpener(),
        ):
            result = self.tool.fetch({"url": "https://public.example/start"})

        self.assertEqual(response.read_size, 1_000_001)
        self.assertIn("exceeds the 1 MB response limit", result)

