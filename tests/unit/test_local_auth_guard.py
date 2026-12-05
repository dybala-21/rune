"""Tests for rune.api.local_auth_guard — ported from local-auth-guard.test.ts."""


import pytest

from rune.api.local_auth_guard import is_trusted_local_bypass_request

HOST = {"host": "127.0.0.1:18789"}


class TestIsTrustedLocalBypassRequest:
    """Tests for is_trusted_local_bypass_request()."""

    def test_allows_non_browser_local_requests_without_origin_referer(self):
        assert is_trusted_local_bypass_request(HOST, 18789) is True

    def test_allows_same_port_loopback_origin(self):
        headers = {"origin": "http://127.0.0.1:18789"}
        assert is_trusted_local_bypass_request({**HOST, **headers}, 18789) is True

    def test_blocks_different_port_loopback_origin(self):
        headers = {"origin": "http://127.0.0.1:9999"}
        assert is_trusted_local_bypass_request({**HOST, **headers}, 18789) is False

    def test_blocks_non_loopback_origin(self):
        headers = {"origin": "https://evil.example.com"}
        assert is_trusted_local_bypass_request({**HOST, **headers}, 18789) is False

    def test_blocks_cross_site_fetch_metadata(self):
        headers = {
            "origin": "http://127.0.0.1:18789",
            "sec-fetch-site": "cross-site",
        }
        assert is_trusted_local_bypass_request({**HOST, **headers}, 18789) is False

    def test_blocks_non_loopback_referer_when_origin_absent(self):
        headers = {"referer": "https://evil.example.com/page"}
        assert is_trusted_local_bypass_request({**HOST, **headers}, 18789) is False

    def test_allows_localhost_origin(self):
        headers = {"origin": "http://localhost:18789"}
        assert is_trusted_local_bypass_request({**HOST, **headers}, 18789) is True

    def test_allows_same_origin_sec_fetch_site(self):
        headers = {
            "origin": "http://127.0.0.1:18789",
            "sec-fetch-site": "same-origin",
        }
        assert is_trusted_local_bypass_request({**HOST, **headers}, 18789) is True


@pytest.mark.parametrize("host", ["127.0.0.1:18789", "localhost:18789", "[::1]:18789"])
def test_a_loopback_name_at_this_port_is_this_machine(host):
    assert is_trusted_local_bypass_request({"host": host}, 18789) is True


@pytest.mark.parametrize("host", [
    # DNS rebinding: the attacker's name now resolves to 127.0.0.1. Its same-origin GET sends
    # no Origin, and no Referer under referrerPolicy "no-referrer".
    "rebind.attacker.example:18789",
    "127.0.0.1.attacker.example:18789",
    "127.0.0.1:9999",
    "",
])
def test_a_request_that_names_another_host_or_none_gets_no_bypass(host):
    headers = {"host": host, "sec-fetch-site": "same-origin"} if host else {"sec-fetch-site": "same-origin"}
    assert is_trusted_local_bypass_request(headers, 18789) is False
