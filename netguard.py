"""SSRF guard for the user-supplied OpenAI-compatible base URL (web service).

The public web form lets a visitor name an arbitrary ``base_url`` which the
server then contacts (via the ``openai`` SDK in a subprocess). Without checks
that is an SSRF primitive towards 127.0.0.1, the LAN, link-local metadata
endpoints and the tailnet.

Policy (``validate_base_url``):
  * scheme must be ``https``; no userinfo; a hostname must be present;
  * every address the hostname resolves to (A and AAAA) must be globally
    routable — loopback, private, link-local, CGNAT/tailnet (100.64/10),
    multicast, reserved, unspecified are rejected; IPv4-mapped/6to4/Teredo/
    NAT64 IPv6 forms are unwrapped and the embedded IPv4 is checked too;
  * numeric forms (``2130706433``, ``0x7f.1``) are handled because the check
    runs on the result of ``getaddrinfo``, the same call the HTTP client uses.

Redirects and DNS rebinding: ``strict_openai_client`` (used by the stage
scripts when ``PARALIGILO_STRICT_URL=1``, which the web service sets) builds
the OpenAI client with redirects disabled and re-validates the destination
host immediately before every request. The CLI (env var unset) is unchanged:
local endpoints such as Ollama/vLLM stay usable there.
"""
import ipaddress
import os
import socket
from typing import Callable, Iterable, Optional
from urllib.parse import urlsplit

STRICT_ENV = "PARALIGILO_STRICT_URL"

_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")


class UnsafeBaseURL(ValueError):
    """Raised when a base URL is not allowed."""


Resolver = Callable[[str, Optional[int]], Iterable[str]]


def default_resolver(host: str, port: Optional[int]) -> list[str]:
    infos = socket.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)
    return [i[4][0] for i in infos]


def _embedded_v4(ip: ipaddress.IPv6Address) -> list[ipaddress.IPv4Address]:
    out = []
    if ip.ipv4_mapped:
        out.append(ip.ipv4_mapped)
    if ip.sixtofour:
        out.append(ip.sixtofour)
    if ip.teredo:
        out.extend(ip.teredo)  # (server, client)
    if ip in _NAT64:
        out.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    return out


def ip_is_public(addr: str) -> bool:
    addr = addr.split("%", 1)[0]  # strip IPv6 zone id
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if not all(ip_is_public(str(v4)) for v4 in _embedded_v4(ip)):
            return False
    elif ip in _CGNAT:
        return False
    return ip.is_global and not (
        ip.is_multicast or ip.is_loopback or ip.is_link_local
        or ip.is_private or ip.is_reserved or ip.is_unspecified
    )


def validate_host(host: str, port: Optional[int], resolver: Resolver = default_resolver) -> None:
    try:
        addrs = list(resolver(host, port))
    except (OSError, UnicodeError) as e:
        raise UnsafeBaseURL(f"cannot resolve host {host!r}") from e
    if not addrs:
        raise UnsafeBaseURL(f"host {host!r} has no addresses")
    for a in addrs:
        if not ip_is_public(a):
            raise UnsafeBaseURL("base URL points to a non-public address")


def validate_base_url(url: str, resolver: Resolver = default_resolver) -> str:
    """Return the normalised URL or raise UnsafeBaseURL."""
    url = (url or "").strip()
    if not url:
        raise UnsafeBaseURL("empty base URL")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as e:
        raise UnsafeBaseURL("malformed base URL") from e
    if parts.scheme.lower() != "https":
        raise UnsafeBaseURL("base URL must use https")
    if parts.username is not None or parts.password is not None:
        raise UnsafeBaseURL("credentials in base URL are not allowed")
    host = parts.hostname
    if not host:
        raise UnsafeBaseURL("base URL has no host")
    validate_host(host, port, resolver)
    return url


def strict_openai_client(resolver: Resolver = default_resolver):
    """OpenAI() client; when PARALIGILO_STRICT_URL=1: no redirects + host recheck."""
    from openai import OpenAI

    if os.environ.get(STRICT_ENV) != "1":
        return OpenAI()

    import httpx

    def _recheck(request: "httpx.Request") -> None:
        validate_host(request.url.host, request.url.port, resolver)

    http_client = httpx.Client(
        follow_redirects=False,
        trust_env=False,
        timeout=httpx.Timeout(120.0, connect=15.0),
        event_hooks={"request": [_recheck]},
    )
    return OpenAI(http_client=http_client)
