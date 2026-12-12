"""features/rate_limit.py and the 429 answer on the /api routes."""
import app
from features import rate_limit
from features.rate_limit import LIMIT, WINDOW, allow


def test_an_ip_is_stopped_after_the_limit_and_allowed_again_later():
    assert all(allow("1.2.3.4", now=0) for _ in range(LIMIT))
    assert not allow("1.2.3.4", now=1)
    assert allow("5.6.7.8", now=1)               # other visitors are not affected
    assert allow("1.2.3.4", now=WINDOW + 0.1)    # the old requests left the window


def test_api_routes_answer_429_when_over_the_limit():
    client = app.app.test_client()
    for _ in range(LIMIT):
        rate_limit.allow("127.0.0.1")
    for route in ["/api/simulate", "/api/jd-match"]:
        response = client.post(route, json={})
        assert response.status_code == 429
        assert "Too many requests" in response.get_json()["error"]


def test_the_pdf_report_shares_the_limit():
    client = app.app.test_client()
    form = {"text": "python, sql", "is_resume": "0"}
    assert client.post("/report", data=form).status_code == 200
    for _ in range(LIMIT - 1):
        rate_limit.allow("127.0.0.1")
    response = client.post("/report", data=form)
    assert response.status_code == 429
    assert b"Too many requests" in response.data


def test_true_client_ip_header_is_ignored_off_render(monkeypatch):
    # Anywhere but Render the header is client-controlled, so a fake one must not give a fresh allowance
    monkeypatch.delenv("RENDER", raising=False)
    client = app.app.test_client()
    for _ in range(LIMIT):
        rate_limit.allow("127.0.0.1")
    response = client.post("/api/simulate", json={}, headers={"True-Client-IP": "9.9.9.9"})
    assert response.status_code == 429


def test_true_client_ip_header_is_used_on_render(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    client = app.app.test_client()
    for _ in range(LIMIT):
        rate_limit.allow("9.9.9.9")
    assert client.post("/api/simulate", json={}, headers={"True-Client-IP": "9.9.9.9"}).status_code == 429
    # another visitor behind the same proxy is not affected
    assert client.post("/api/simulate", json={}, headers={"True-Client-IP": "8.8.8.8"}).status_code != 429


def test_on_render_without_the_header_falls_back_to_the_socket_address(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    client = app.app.test_client()
    for _ in range(LIMIT):
        rate_limit.allow("127.0.0.1")
    assert client.post("/api/simulate", json={}).status_code == 429


def test_the_home_page_upload_and_typed_text_share_the_limit():
    """POST / runs the whole analysis (the heaviest request), so it is limited like /api/*."""
    client = app.app.test_client()
    for _ in range(LIMIT):
        rate_limit.allow("127.0.0.1")
    response = client.post("/", data={"input_text": "python sql"})
    assert response.status_code == 200
    assert "Too many requests" in response.get_data(as_text=True)
    assert "Matched because" not in response.get_data(as_text=True)    # no analysis was run


def test_typed_text_over_the_character_cap_is_refused():
    client = app.app.test_client()
    page = client.post("/", data={"input_text": "python " * (app.MAX_SIMULATE_TEXT // 6 + 10)}).get_data(as_text=True)
    assert app.TYPED_TOO_LONG in page


def test_ipv6_addresses_in_one_64_share_one_allowance():
    """One IPv6 visitor controls a whole /64: rotating the last 64 bits must not give a new allowance."""
    assert all(allow(f"2001:db8:1:2::{i:x}", now=0) for i in range(1, LIMIT + 1))
    assert not allow("2001:db8:1:2:aaaa:bbbb:cccc:dddd", now=1)
    assert allow("2001:db8:1:3::1", now=1)          # a different /64 is a different visitor


def test_a_full_table_forgets_only_expired_visitors():
    rate_limit.clear()
    for i in range(rate_limit.MAX_IPS):
        allow(f"10.{i // 65536}.{i // 256 % 256}.{i % 256}", now=0)
    assert all(allow("9.9.9.9", now=1000) for _ in range(LIMIT))   # triggers the sweep; old entries expired
    assert not allow("9.9.9.9", now=1001)                           # the active visitor was NOT forgotten
