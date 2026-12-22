"""Security headers on every response, and no inline script (the CSP forbids it)."""
import re

import app

client = app.app.test_client()


def csp_directives(response):
    policy = response.headers["Content-Security-Policy"]
    return {part.split()[0]: part.split()[1:] for part in policy.split(";") if part.strip()}


def test_headers_are_on_pages_api_errors_and_413():
    responses = [client.get("/"), client.get("/health"), client.post("/api/simulate", json={}),
                 client.post("/", data={"input_text": "x" * (app.MAX_CONTENT_LENGTH + 10)})]
    assert responses[3].status_code == 413
    for response in responses:
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["X-Frame-Options"] == "DENY"
        assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
        assert "Content-Security-Policy" in response.headers


def test_csp_forbids_inline_and_eval_and_framing():
    policy = client.get("/").headers["Content-Security-Policy"]

    directives = csp_directives(client.get("/"))
    assert directives["script-src"] == ["'self'"]
    assert "'unsafe-eval'" not in policy
    assert directives["frame-ancestors"] == ["'none'"]
    assert directives["object-src"] == ["'none'"]
    assert directives["default-src"] == ["'self'"]


def test_csp_allows_only_what_the_page_uses():
    directives = csp_directives(client.get("/"))
    assert directives["style-src"] == ["'self'", "https://fonts.googleapis.com"]
    assert directives["font-src"] == ["https://fonts.gstatic.com"]
    assert directives["connect-src"] == ["'self'"]


def test_microphone_is_allowed_for_voice_input_and_other_features_are_not():
    policy = client.get("/").headers["Permissions-Policy"]
    assert "microphone=(self)" in policy
    assert "camera=()" in policy and "geolocation=()" in policy


def test_hsts_only_on_render(monkeypatch):
    monkeypatch.delenv("RENDER", raising=False)
    assert "Strict-Transport-Security" not in client.get("/").headers
    monkeypatch.setenv("RENDER", "true")
    assert "max-age" in client.get("/").headers["Strict-Transport-Security"]


def test_pages_have_no_executable_inline_script(monkeypatch):
    html = client.get("/").get_data(as_text=True)
    # a <script> with no src and no data type (type="application/json") would run inline
    inline = [m for m in re.findall(r"<script\b([^>]*)>", html) if "src=" not in m and "application/json" not in m]
    assert inline == []
    assert "js/theme-init.js" in html


def test_results_are_never_cached_but_static_files_stay_cacheable():
    sample = client.post("/", data={"sample": "1"})
    simulate = client.post("/api/simulate", json={})
    report = client.post("/report", data={"text": "python sql"})
    for response in (client.get("/"), sample, simulate, report):
        assert response.headers["Cache-Control"] == "no-store"
    static = client.get("/static/css/app.css")
    assert static.status_code == 200
    assert "no-store" not in static.headers.get("Cache-Control", "")
