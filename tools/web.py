import base64
import html
import http.client
import ssl
import ipaddress
import socket
import json
import threading
from agent.cancellation import GenerationCancelled, raise_if_cancelled
import re
import urllib.parse
import urllib.error
import urllib.request
import unicodedata
from defusedxml import ElementTree as ET


class WebSearchTool:
    def __init__(self):
        self.user_agent = (
            "Mozilla/5.0 "
            "(Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 "
            "Chrome/145.0 Safari/537.36"
        )

    def _parse_input(self, input_data: str):
        """Extract a query string from a dict, JSON string, or plain text.

        Whitespace-only input normalizes to "" so callers can reject it before
        making any network request.
        """
        if isinstance(input_data, dict):
            for key in ("query", "search", "q", "text"):
                value = input_data.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            return ""

        if not isinstance(input_data, str):
            return ""

        text = input_data.strip()

        if not text:
            return ""

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return text

        if isinstance(data, dict):
            for key in ("query", "search", "q", "text"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            return ""

        if isinstance(data, str):
            return data.strip()

        return text

    def run(self, input_data):
        """Search the public web and return bounded, source-linked results.

        Accepts a string or a dict containing query/search/q. The output keeps
        Nova's existing numbered Title/URL/Snippet contract for its planner and
        verifier. No search results are fabricated when a provider fails.
        """
        from html.parser import HTMLParser

        query = self._parse_input(input_data)
        if not query:
            return "Web search error: Search query is empty."
        query = " ".join(query.split())[:500]

        class SearchResultParser(HTMLParser):
            def __init__(self, provider):
                super().__init__(convert_charrefs=True)
                self.provider = provider
                self.results = []
                self._current = None
                self._capture = None
                self._buffer = []
                self._in_result = False
                self._result_depth = 0

            def handle_starttag(self, tag, attrs):
                attrs = dict(attrs)
                classes = set((attrs.get("class") or "").split())
                if self.provider == "ddg":
                    if tag == "div" and "result" in classes and "result--ad" not in classes:
                        self._in_result = True
                        self._result_depth = 1
                        self._current = {"title": "", "url": "", "snippet": ""}
                    elif self._in_result and tag == "div" and (
                        "result__snippet" in classes or "result__body" in classes
                    ):
                        self._result_depth += 1
                        self._capture = "snippet"
                        self._buffer = []
                    elif self._in_result and tag == "div":
                        self._result_depth += 1
                    elif self._in_result and tag == "a" and "result__a" in classes:
                        self._current["url"] = attrs.get("href", "")
                        self._capture = "title"
                        self._buffer = []
                    elif self._in_result and tag == "a" and "result__snippet" in classes:
                        self._capture = "snippet"
                        self._buffer = []
                else:
                    if tag == "li" and "b_algo" in classes:
                        self._in_result = True
                        self._result_depth = 1
                        self._current = {"title": "", "url": "", "snippet": ""}
                    elif self._in_result and tag == "li":
                        self._result_depth += 1
                    elif self._in_result and tag == "a" and not self._current.get("url"):
                        href = attrs.get("href", "")
                        if href.startswith(("https://", "http://")):
                            self._current["url"] = href
                            self._capture = "title"
                            self._buffer = []
                    elif self._in_result and tag in {"p", "div"} and (
                        tag == "p" or "b_caption" in classes
                    ):
                        self._capture = "snippet"
                        self._buffer = []

            def handle_data(self, data):
                if self._capture:
                    self._buffer.append(data)

            def handle_endtag(self, tag):
                if self._capture and (
                    (self._capture == "title" and tag == "a")
                    or (self._capture == "snippet" and tag in {"a", "div", "p"})
                ):
                    value = " ".join(" ".join(self._buffer).split())
                    if self._current is not None and value:
                        if not self._current.get(self._capture):
                            self._current[self._capture] = value
                    self._capture = None
                    self._buffer = []
                closes_result = (
                    self.provider == "ddg" and tag == "div"
                ) or (
                    self.provider == "bing" and tag == "li"
                )
                if self._in_result and closes_result:
                    self._result_depth -= 1
                    if self._result_depth <= 0:
                        if self._current and self._current.get("url") and self._current.get("title"):
                            self.results.append(self._current)
                        self._current = None
                        self._in_result = False
                        self._result_depth = 0
                        self._capture = None
                        self._buffer = []

        providers = (
            (
                "ddg",
                "https://html.duckduckgo.com/html/",
                {"q": query, "kl": "us-en"},
            ),
            (
                "bing",
                # Without explicit market/locale parameters Bing serves results
                # localized to the caller's IP, which can return pages with no
                # relation to the query at all (observed: government portals for
                # a Minecraft search). setlang/mkt/cc pin the market.
                "https://www.bing.com/search",
                {"q": query, "count": "10", "setlang": "en", "mkt": "en-US", "cc": "US"},
            ),
            ("yahoo_rss", "https://search.yahoo.com/rss", {"p": query}),
        )
        errors = []
        for provider, endpoint, params in providers:
            url = endpoint + "?" + urllib.parse.urlencode(params)
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": self.user_agent,
                    "Accept": "text/html,application/xhtml+xml",
                    "Accept-Language": "en-US,en;q=0.8",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=12) as response:
                    if response.status != 200:
                        errors.append(f"{provider}: HTTP {response.status}")
                        continue
                    raw = response.read(2_000_001)
                if len(raw) > 2_000_000:
                    errors.append(f"{provider}: response exceeded 2 MB")
                    continue
                if provider == "yahoo_rss":
                    parsed_feed = ET.fromstring(raw)
                    feed_results = []
                    for entry in parsed_feed.findall(".//item"):
                        feed_results.append({
                            "title": entry.findtext("title", default=""),
                            "url": entry.findtext("link", default=""),
                            "snippet": entry.findtext("description", default=""),
                        })
                    parser = type("ParsedFeed", (), {"results": feed_results})()
                else:
                    parser = SearchResultParser(provider)
                    parser.feed(raw.decode("utf-8", errors="replace"))
                    parser.close()
                cleaned = []
                seen = set()
                for item in parser.results:
                    result_url = html.unescape(item.get("url", "")).strip()
                    # DuckDuckGo returns protocol-relative redirect links
                    # ("//duckduckgo.com/l/?uddg=<encoded>"). urlsplit gives them
                    # no hostname, so the uddg unwrap used to be skipped and the
                    # result was then discarded by the scheme check -- silently
                    # losing every real hit.
                    if result_url.startswith("//"):
                        result_url = "https:" + result_url
                    if provider == "ddg":
                        parsed_link = urllib.parse.urlsplit(result_url)
                        if (parsed_link.hostname or "").endswith("duckduckgo.com"):
                            target = urllib.parse.parse_qs(parsed_link.query).get("uddg", [""])[0]
                            if target:
                                # parse_qs already percent-decodes uddg; decoding
                                # again corrupts URLs containing %20/%25/...
                                result_url = target
                    if provider == "bing":
                        bparsed = urllib.parse.urlsplit(result_url)
                        if (bparsed.hostname or "").endswith("bing.com") and bparsed.path.startswith("/ck/a"):
                            token = urllib.parse.parse_qs(bparsed.query).get("u", [""])[0]
                            if token.startswith("a1"):
                                try:
                                    body = token[2:]
                                    body += "=" * (-len(body) % 4)
                                    result_url = base64.urlsafe_b64decode(body).decode("utf-8", "replace")
                                except Exception:
                                    pass
                    parsed = urllib.parse.urlsplit(result_url)
                    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                        continue
                    if parsed.username or parsed.password:
                        continue
                    host = parsed.hostname.lower().rstrip(".")
                    if host in {"duckduckgo.com", "www.duckduckgo.com", "bing.com", "www.bing.com"}:
                        continue
                    normalized = urllib.parse.urlunsplit(
                        (parsed.scheme.lower(), parsed.netloc.lower(), parsed.path or "/", parsed.query, "")
                    )
                    if normalized in seen:
                        continue
                    seen.add(normalized)
                    title = self._clean_text(item.get("title", ""), 300)
                    snippet = self._clean_text(item.get("snippet", ""), 1000)
                    if not title:
                        continue
                    cleaned.append((title, normalized[:2000], snippet))
                    if len(cleaned) >= 8:
                        break
                if cleaned:
                    score = self._relevance(cleaned, query)
                    if score == 0.0:
                        # A provider can answer 200 with results unrelated to the
                        # query (geo-localized pages, an interstitial, or a
                        # rewritten SERP). Returning those as if they answered
                        # the question is worse than reporting failure.
                        errors.append(
                            f"{provider}: {len(cleaned)} results but none match the query"
                        )
                        continue
                    return "\n\n".join(
                        f"[{index}]\nTitle: {title}\nURL: {result_url}\nSnippet: {snippet or '(No snippet provided by the search engine.)'}"
                        for index, (title, result_url, snippet) in enumerate(cleaned, start=1)
                    )
                errors.append(f"{provider}: no parseable results")
            except Exception as exc:
                errors.append(f"{provider}: {type(exc).__name__}: {exc}")

        details = "; ".join(errors)[:1200]
        return (
            "Web search error: Search providers returned no usable results. "
            "No results were invented."
            + (f" Details: {details}" if details else "")
        )

    @staticmethod
    def _relevance(cleaned, query):
        """Fraction of query terms appearing across the result set (0.0-1.0).

        Used only to reject a completely off-topic provider response, so the
        threshold is deliberately low: it must never discard real results just
        because the engine phrased them differently.
        """
        terms = {
            term for term in re.split(r"\W+", str(query).casefold())
            if len(term) > 2
        }
        if not terms:
            return 1.0  # nothing meaningful to match on; do not filter
        haystack = " ".join(
            f"{title} {url} {snippet}".casefold()
            for title, url, snippet in cleaned
        )
        hits = sum(1 for term in terms if term in haystack)
        return hits / len(terms)

    @staticmethod
    def _clean_text(value, limit):
        """Normalize scraped text without dropping legitimate international text.

        Search engines return control characters on some pages, and the result
        is later printed to consoles that may be cp1252. Strip control codes and
        collapse whitespace, but keep real Unicode letters intact so non-English
        results remain readable rather than being replaced by '?'.
        """
        if not isinstance(value, str):
            value = str(value or "")
        text = html.unescape(value)
        # Drop C0/C1 control characters except ordinary whitespace.
        text = "".join(
            ch for ch in text
            if ch in "\t\n\r " or unicodedata.category(ch)[0] != "C"
        )
        text = " ".join(text.split())
        return text[:limit]

    @staticmethod
    def _extract_html_text(document):
        """Convert a page to readable text without flattening its structure."""
        from html.parser import HTMLParser

        class Extractor(HTMLParser):
            HIDDEN = {"script", "style", "noscript", "svg"}
            OPTIONAL_HIDDEN = {"nav", "footer", "aside"}
            BLOCK = {"p", "div", "section", "article", "main", "header", "blockquote", "pre"}

            def __init__(self):
                super().__init__(convert_charrefs=True)
                self.parts = []
                self.hidden_depth = 0
                self.optional_hidden_stack = []
                self.optional_hidden_parts = []
                self.links = []

            def handle_starttag(self, tag, attrs):
                attrs = dict(attrs)
                if self.hidden_depth:
                    if tag in self.HIDDEN: self.hidden_depth += 1
                    return
                if tag in self.HIDDEN:
                    self.hidden_depth = 1
                    return
                if self.optional_hidden_stack:
                    if tag in self.OPTIONAL_HIDDEN:
                        self.optional_hidden_stack.append(tag)
                    return
                if tag in self.OPTIONAL_HIDDEN:
                    self.optional_hidden_stack.append(tag)
                    self.optional_hidden_parts = []
                    return
                if tag in self.BLOCK: self.parts.append("\n\n")
                if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                    self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
                elif tag == "li":
                    self.parts.append("\n• ")
                elif tag == "br":
                    self.parts.append("\n")
                elif tag == "img" and attrs.get("alt"):
                    self.parts.append(" [Image: " + attrs["alt"] + "] ")
                elif tag == "a":
                    self.links.append((attrs.get("href", ""), []))

            def handle_data(self, data):
                if self.hidden_depth: return
                if self.optional_hidden_stack:
                    self.optional_hidden_parts.append(data)
                    return
                self.parts.append(data)
                if self.links: self.links[-1][1].append(data)

            def handle_endtag(self, tag):
                if self.hidden_depth:
                    if tag in self.HIDDEN: self.hidden_depth = max(0, self.hidden_depth - 1)
                    return
                if self.optional_hidden_stack:
                    if tag in self.optional_hidden_stack:
                        index = len(self.optional_hidden_stack) - 1 - self.optional_hidden_stack[::-1].index(tag)
                        del self.optional_hidden_stack[index:]
                        if not self.optional_hidden_stack:
                            self.optional_hidden_parts = []
                    return
                if tag == "a" and self.links:
                    href, label_parts = self.links.pop()
                    label = " ".join(" ".join(label_parts).split())
                    if href.startswith(("http://", "https://")) and href not in label:
                        self.parts.append(" (" + href + ")")
                if tag in self.BLOCK or tag == "li": self.parts.append("\n")

        parser = Extractor()
        parser.feed(str(document or ""))
        parser.close()
        # If a navigation/aside/footer element is malformed and never closes,
        # retain its buffered text rather than hiding the rest of the document.
        if parser.optional_hidden_stack:
            parser.parts.extend(parser.optional_hidden_parts)
        lines = [" ".join(line.split()) for line in "".join(parser.parts).splitlines()]
        return "\n".join(line for line in lines if line).strip()

    def _resolve_public_url(self, url):
        """Validate a URL and return its resolved public IPs for connection pinning."""
        parsed = urllib.parse.urlsplit(str(url).strip())
        scheme = parsed.scheme.lower()
        # ValueError, not TypeError: an unsupported scheme is a bad value, and
        # callers catch ValueError. Raising TypeError here escaped fetch()'s
        # handler and crashed instead of returning a clean error.
        if scheme not in {"http", "https"}:
            raise ValueError(
                "Only http:// and https:// URLs are supported."
            )
        if not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("URL must have a hostname and cannot contain credentials.")
        if parsed.port not in (None, 80, 443):
            raise ValueError("Only standard HTTP/HTTPS ports are allowed.")

        hostname = parsed.hostname.rstrip(".").lower()
        if hostname == "localhost" or hostname.endswith((".localhost", ".local")):
            raise ValueError("Local hostnames are not allowed.")

        try:
            addresses = [ipaddress.ip_address(hostname)]
        except ValueError:
            try:
                records = socket.getaddrinfo(
                    hostname,
                    parsed.port or (443 if scheme == "https" else 80),
                    type=socket.SOCK_STREAM,
                )
            except OSError as exc:
                raise ValueError(f"Could not resolve public hostname: {hostname}") from exc
            addresses = []
            for record in records:
                try:
                    addresses.append(ipaddress.ip_address(record[4][0]))
                except ValueError:
                    continue

        if not addresses:
            raise ValueError("Hostname did not resolve to an IP address.")
        if any(not address.is_global for address in addresses):
            raise ValueError("Private, loopback, reserved, or non-public IP destinations are blocked.")
        return str(url).strip(), hostname, [str(address) for address in addresses]

    def _validate_public_url(self, url):
        """Reject local/private destinations before making outbound requests."""
        return self._resolve_public_url(url)[0]

    def fetch(self, input_data, cancel_event=None):
        """Input object: {"url": "https://public.example/path"}. Fetches bounded readable text from a public HTTP/HTTPS page; private/local destinations are rejected."""
        if isinstance(input_data, dict):
            url = input_data.get("url", "")
        elif isinstance(input_data, str):
            raw = input_data.strip()
            try:
                payload = json.loads(raw)
                url = payload.get("url", "") if isinstance(payload, dict) else raw
            except json.JSONDecodeError:
                url = raw
        else:
            url = ""

        if not isinstance(url, str) or not url.strip():
            return "WEB_FETCH_ERROR: A URL is required."

        raise_if_cancelled(cancel_event)
        pinned_addresses = {}

        def pin_url(candidate):
            raise_if_cancelled(cancel_event)
            clean_url, hostname, addresses = self._resolve_public_url(candidate)
            # Use a resolved address for the actual socket, rather than allowing
            # urllib/libcurl to resolve the hostname a second time (DNS rebinding).
            pinned_addresses[hostname] = addresses[0]
            return clean_url

        try:
            url = pin_url(url)
        except (ValueError, TypeError) as exc:
            return f"WEB_FETCH_ERROR: {exc}"

        class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                raise_if_cancelled(cancel_event)
                absolute = urllib.parse.urljoin(req.full_url, newurl)
                pin_url(absolute)
                return super().redirect_request(req, fp, code, msg, headers, absolute)

        class PinnedHTTPConnection(http.client.HTTPConnection):
            def __init__(self, host, *args, pinned_ip=None, **kwargs):
                self._pinned_ip = pinned_ip
                super().__init__(host, *args, **kwargs)

            def connect(self):
                if not self._pinned_ip:
                    raise OSError("No validated IP address is pinned for this host.")
                self.sock = socket.create_connection(
                    (self._pinned_ip, self.port), self.timeout, self.source_address
                )
                if self._tunnel_host:
                    self._tunnel()

        class PinnedHTTPSConnection(http.client.HTTPSConnection):
            def __init__(self, host, *args, pinned_ip=None, context=None,
                         check_hostname=None, **kwargs):
                self._pinned_ip = pinned_ip
                self._context = context or ssl.create_default_context()
                if check_hostname is not None:
                    self._context.check_hostname = check_hostname
                super().__init__(host, *args, context=self._context, **kwargs)

            def connect(self):
                if not self._pinned_ip:
                    raise OSError("No validated IP address is pinned for this host.")
                self.sock = socket.create_connection(
                    (self._pinned_ip, self.port), self.timeout, self.source_address
                )
                if self._tunnel_host:
                    self._tunnel()
                self.sock = self._context.wrap_socket(
                    self.sock, server_hostname=self.host
                )

        class PinnedHTTPHandler(urllib.request.HTTPHandler):
            def http_open(self, req):
                hostname = (urllib.parse.urlsplit(req.full_url).hostname or "").lower().rstrip(".")
                pinned_ip = pinned_addresses.get(hostname)
                return self.do_open(
                    lambda host, **kwargs: PinnedHTTPConnection(
                        host, pinned_ip=pinned_ip, **kwargs
                    ),
                    req,
                )

        class PinnedHTTPSHandler(urllib.request.HTTPSHandler):
            def https_open(self, req):
                hostname = (urllib.parse.urlsplit(req.full_url).hostname or "").lower().rstrip(".")
                pinned_ip = pinned_addresses.get(hostname)
                return self.do_open(
                    lambda host, **kwargs: PinnedHTTPSConnection(
                        host, pinned_ip=pinned_ip, **kwargs
                    ),
                    req,
                    context=self._context,
                    check_hostname=self._check_hostname,
                )

        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.6",
                "Accept-Language": "en-US,en;q=0.9",
                "Cache-Control": "no-cache",
                "Pragma": "no-cache",
                "Sec-Fetch-Dest": "document",
                "Sec-Fetch-Mode": "navigate",
                "Sec-Fetch-Site": "none",
            },
        )
        # Ignore ambient proxy settings: proxying would bypass the pinned socket.
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            SafeRedirectHandler,
            PinnedHTTPHandler,
            PinnedHTTPSHandler,
        )
        response_holder = {}
        watcher_stop = threading.Event()

        def close_response_when_cancelled():
            # Closing the active response interrupts a blocked socket read.
            while not watcher_stop.wait(0.05):
                if cancel_event is not None and cancel_event.is_set():
                    response = response_holder.get("response")
                    if response is not None:
                        try:
                            response.close()
                        except Exception:
                            pass
                        return
                    # opener.open() may still be establishing the connection;
                    # keep watching so the response is closed as soon as it exists.

        watcher = None
        if cancel_event is not None:
            watcher = threading.Thread(
                target=close_response_when_cancelled,
                name="NovaWebFetchCancel",
                daemon=True,
            )
            watcher.start()
        try:
            raise_if_cancelled(cancel_event)
            with opener.open(request, timeout=15) as response:
                response_holder["response"] = response
                raise_if_cancelled(cancel_event)
                content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                if content_type and not (
                    content_type.startswith("text/")
                    or content_type in {"application/json", "application/xml", "application/xhtml+xml"}
                ):
                    return f"WEB_FETCH_ERROR: Unsupported content type: {content_type or 'unknown'}"
                raw = response.read(1_000_001)
                raise_if_cancelled(cancel_event)
                if len(raw) > 1_000_000:
                    return "WEB_FETCH_ERROR: Page exceeds the 1 MB response limit."
                final_url = response.geturl()
                self._validate_public_url(final_url)
        except GenerationCancelled:
            raise
        except Exception as exc:
            raise_if_cancelled(cancel_event)
            return f"WEB_FETCH_ERROR: {type(exc).__name__}: {exc}"
        finally:
            watcher_stop.set()
            if watcher is not None:
                watcher.join(timeout=0.2)

        charset = "utf-8"
        try:
            charset = response.headers.get_content_charset() or "utf-8"
        except Exception:
            pass
        try:
            document = raw.decode(charset, errors="replace")
        except (LookupError, UnicodeError):
            # Unknown or invalid header charset (e.g. iso-8859-11): fall back.
            document = raw.decode("utf-8", errors="replace")
        if "html" in content_type:
            document = self._extract_html_text(document)
        document = re.sub(r"[ \t\r\f\v]+", " ", document)
        document = re.sub(r"\n\s*\n+", "\n\n", document).strip()
        if not document:
            return "WEB_FETCH_ERROR: The page returned no readable text."

        return (
            "WEB_FETCH_SUCCESS\n"
            f"URL: {final_url}\n"
            f"Content-Type: {content_type or 'unknown'}\n"
            "Source: direct fetch\n"
            f"Characters: {len(document)}\n"
            "BEGIN_PAGE_TEXT\n"
            f"{document[:12000]}\n"
            "END_PAGE_TEXT"
        )