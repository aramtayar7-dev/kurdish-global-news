"""
Kurdish Global News Bot — Shared URL Safety, SSRF Guard & Prompt Input Sanitizer

Zero-dependency (Python standard library only) security helpers protecting:
  - Outbound HTTP fetchers (images, videos, Telegram CDN, article HTML scraping)
    against Server-Side Request Forgery (SSRF), private/loopback/link-local/IPv6
    addresses, embedded URL credentials (`user@host`), obfuscated IP encodings,
    and unsafe HTTP redirect targets.
  - LLM prompt construction against untrusted article delimiter escape and
    control-character injection.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from typing import Optional
from urllib.parse import urljoin, urlparse

_MAX_URL_LENGTH = 2048
_BLOCKED_HOSTNAMES: frozenset[str] = frozenset({
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
})
_BLOCKED_HOST_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".internal",
    ".localdomain",
    ".home.arpa",
)
_REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PROMPT_DELIMITER_TAG_RE = re.compile(
    r"</?\s*(?:untrusted_article_data|untrusted_candidates_json|system_instructions)\b[^>]*>",
    re.IGNORECASE,
)


def _parse_ip_literal(host: str) -> Optional[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """
    Parse standard IPv4/IPv6 literals as well as non-canonical IPv4 notations
    such as integer (`2130706433`), hex (`0x7f000001`), or octal (`0177.0.0.1`).
    """
    if not host:
        return None
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass

    # Detect integer/hex/octal IPv4 forms accepted by OS resolvers (socket.inet_aton)
    if re.fullmatch(r"(?:0x[0-9a-f]+|0[0-7]*|[0-9]+)(?:\.(?:0x[0-9a-f]+|0[0-7]*|[0-9]+)){0,3}", host):
        try:
            packed = socket.inet_aton(host)
            return ipaddress.IPv4Address(packed)
        except OSError:
            return None
    return None


def _is_non_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IPv4 or IPv6 address (including IPv4-mapped IPv6) is non-public."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_non_public_ip(ip_obj.ipv4_mapped)
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def is_safe_public_url(
    url: Optional[str],
    *,
    allow_ip_literals: bool = True,
    max_length: int = _MAX_URL_LENGTH,
) -> bool:
    """
    Return True ONLY when `url` is a syntactically valid, public HTTP(S) URL
    safe for outbound requests:
      - Enforces `http` or `https` scheme and length bound
      - Rejects whitespace, control characters, and embedded userinfo (`user:pass@host`)
      - Extracts canonical `parsed.hostname` (immune to `allowed.com@127.0.0.1` bypasses)
      - Blocks localhost, `.local`, `.internal`, `.localhost`, metadata hosts,
        and single-label internal hostnames
      - Blocks private (RFC1918), loopback, link-local (`169.254.169.254`),
        multicast, reserved, unspecified, IPv6 private/loopback/IPv4-mapped,
        and obfuscated integer/hex/octal IP addresses
    """
    if not url or not isinstance(url, str):
        return False

    cleaned = url.strip()
    if not cleaned or len(cleaned) > max_length:
        return False
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return False

    try:
        parsed = urlparse(cleaned)
    except Exception:
        return False

    if parsed.scheme.lower() not in ("http", "https"):
        return False

    # Reject userinfo (`http://example.com@127.0.0.1/`) which confuses naive URL checks
    if parsed.username is not None or parsed.password is not None:
        return False

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False

    if host in _BLOCKED_HOSTNAMES or any(host.endswith(sfx) for sfx in _BLOCKED_HOST_SUFFIXES):
        return False

    ip_obj = _parse_ip_literal(host)
    if ip_obj is not None:
        if not allow_ip_literals:
            return False
        if _is_non_public_ip(ip_obj):
            return False
        return True

    # Require a multi-label public domain name (rejects bare internal hostnames like `redis`)
    if "." not in host:
        return False

    return True


def resolve_safe_redirect_url(
    current_url: str,
    location: Optional[str],
    *,
    allow_ip_literals: bool = True,
) -> Optional[str]:
    """
    Resolve an HTTP `Location` header relative to `current_url` and validate
    that the target URL passes `is_safe_public_url`. Returns the validated URL or None.
    """
    if not location or not isinstance(location, str):
        return None
    loc = location.strip()
    if not loc:
        return None
    try:
        target = urljoin(current_url, loc)
    except Exception:
        return None
    return target if is_safe_public_url(target, allow_ip_literals=allow_ip_literals) else None


def is_redirect_status(status_code: int) -> bool:
    """Return True for HTTP 301/302/303/307/308 redirect responses."""
    return status_code in _REDIRECT_STATUS_CODES


def sanitize_untrusted_prompt_text(text: Optional[str], max_len: Optional[int] = None) -> str:
    """
    Sanitize untrusted external article text before embedding inside LLM prompts:
      - Strips ASCII control characters (preserving tabs/newlines)
      - Neutralizes closing/opening XML delimiter tags used to frame untrusted content
      - Applies optional length bound
    """
    if not text:
        return ""
    cleaned = _CONTROL_CHARS_RE.sub("", str(text))
    cleaned = _PROMPT_DELIMITER_TAG_RE.sub("[tag]", cleaned)
    if max_len is not None and max_len >= 0:
        cleaned = cleaned[:max_len]
    return cleaned
