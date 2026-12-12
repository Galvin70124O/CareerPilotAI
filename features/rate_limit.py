"""
A tiny rate limit for the /api routes and /report: each visitor (IP address) gets at most LIMIT requests
per WINDOW seconds; after that the route answers 429 "Too many requests" until the window moves on.

How it works: we keep the times of each IP's recent requests in a queue. On every request we
drop the times older than WINDOW seconds, then count what is left.
"""
import ipaddress
import logging
import os
import time
from collections import defaultdict, deque

LIMIT = 20       # design choice: a person clicking "Simulate" or "Check match" stays far below this
WINDOW = 60      # seconds
MAX_IPS = 10_000

# shortcut: lives in this process's memory, so it resets on restart and each gunicorn worker counts
# on its own (render.yaml runs one worker). Move to Redis or Flask-Limiter if the app runs several.
_recent = defaultdict(deque)
logger = logging.getLogger("careerpilot")


def allow(ip, now=None):
    """True if this IP may make another request now (and records it)."""
    now = time.monotonic() if now is None else now
    if len(_recent) > MAX_IPS:      # keeps memory bounded if many different IPs show up
        for key in [k for k, t in _recent.items() if not t or t[-1] <= now - WINDOW]:
            del _recent[key]        # forget only visitors with no request in the window
        if len(_recent) > MAX_IPS:  # shortcut: MAX_IPS visitors all active at once, so start over
            _recent.clear()
    times = _recent[_visitor(ip)]
    while times and times[0] <= now - WINDOW:
        times.popleft()
    if len(times) >= LIMIT:
        return False
    times.append(now)
    return True


def _visitor(ip):
    """One visitor, one key. An IPv6 visitor owns a whole /64 (2^64 addresses), so the key is the /64."""
    try:
        return str(ipaddress.ip_network(f"{ip}/64", strict=False)) if ":" in ip else ip
    except ValueError:
        return ip


def client_ip(request):
    """The visitor's address. True-Client-IP is set by Cloudflare, which sits in front of every Render
    service, so it is trusted ONLY when Render says we are running there (RENDER=true). Anywhere else
    a client can send that header itself, so it is ignored and the socket address is used."""
    if os.environ.get("RENDER") == "true":
        ip = request.headers.get("True-Client-IP")
        if ip:
            return ip
        logger.warning("RENDER=true but no True-Client-IP header: rate limit falls back to the proxy address")
    return request.remote_addr


def clear():
    """Forget every IP (used by the tests, which all come from the same address)."""
    _recent.clear()
