"""Unit tests for netguard (SSRF guard). No network: resolver is injected."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from netguard import UnsafeBaseURL, ip_is_public, strict_openai_client, validate_base_url  # noqa: E402


def fake(mapping):
    def resolver(host, port):
        if host in mapping:
            return mapping[host]
        raise OSError("NXDOMAIN")
    return resolver


PUBLIC = fake({"api.example.com": ["93.184.216.34"], "v6.example.com": ["2606:2800:220:1::1"]})


@pytest.mark.parametrize("url", [
    "https://127.0.0.1/v1",
    "https://127.0.0.1:8000/v1",
    "https://localhost/v1",
    "https://10.0.0.5/v1",
    "https://172.16.3.4/v1",
    "https://192.168.1.1/v1",
    "https://169.254.169.254/latest/meta-data",
    "https://100.84.239.34/v1",          # tailnet / CGNAT
    "https://0.0.0.0/v1",
    "https://[::1]/v1",
    "https://[::ffff:127.0.0.1]/v1",
    "https://[fe80::1]/v1",
    "https://[fd00::1]/v1",
    "https://[64:ff9b::7f00:1]/v1",      # NAT64 -> 127.0.0.1
    "https://[2002:7f00:1::]/v1",        # 6to4 -> 127.0.0.1
    "https://2130706433/v1",             # decimal 127.0.0.1
    "https://0x7f.1/v1",
])
def test_rejects_private_literals_with_real_resolver(url):
    # Real getaddrinfo on literals/localhost only (no external DNS needed).
    with pytest.raises(UnsafeBaseURL):
        validate_base_url(url)


def test_hostname_resolving_to_private_rejected():
    r = fake({"evil.example.com": ["10.1.2.3"]})
    with pytest.raises(UnsafeBaseURL):
        validate_base_url("https://evil.example.com/v1", r)


def test_hostname_resolving_to_loopback_v6_rejected():
    r = fake({"evil6.example.com": ["::1"]})
    with pytest.raises(UnsafeBaseURL):
        validate_base_url("https://evil6.example.com/v1", r)


def test_mixed_public_and_private_rejected():
    r = fake({"mix.example.com": ["93.184.216.34", "127.0.0.1"]})
    with pytest.raises(UnsafeBaseURL):
        validate_base_url("https://mix.example.com/v1", r)


@pytest.mark.parametrize("url", [
    "http://api.example.com/v1",
    "ftp://api.example.com/v1",
    "//api.example.com/v1",
    "api.example.com/v1",
    "https://user:pw@api.example.com/v1",
    "https:///v1",
    "",
])
def test_rejects_bad_scheme_or_shape(url):
    with pytest.raises(UnsafeBaseURL):
        validate_base_url(url, PUBLIC)


def test_unresolvable_rejected():
    with pytest.raises(UnsafeBaseURL):
        validate_base_url("https://nope.example.com/v1", PUBLIC)


def test_public_accepted():
    assert validate_base_url("https://api.example.com/v1", PUBLIC) == "https://api.example.com/v1"
    assert validate_base_url("https://v6.example.com:8443/v1", PUBLIC)


def test_ip_is_public_basics():
    assert ip_is_public("8.8.8.8")
    assert not ip_is_public("224.0.0.1")
    assert not ip_is_public("garbage")


def test_cli_mode_unchanged(monkeypatch):
    monkeypatch.delenv("PARALIGILO_STRICT_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    c = strict_openai_client()
    assert c.max_retries is not None  # plain OpenAI()


def test_strict_client_blocks_private_and_no_redirects(monkeypatch):
    monkeypatch.setenv("PARALIGILO_STRICT_URL", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://rebind.example.com/v1")
    c = strict_openai_client(fake({"rebind.example.com": ["127.0.0.1"]}))
    assert c._client.follow_redirects is False
    import openai
    with pytest.raises((UnsafeBaseURL, openai.APIConnectionError)):
        c.embeddings.create(model="m", input="x")
