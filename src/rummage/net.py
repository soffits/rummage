from __future__ import annotations

import urllib.request

from . import __version__

USER_AGENT = f"rummage/{__version__} (+https://github.com/soffits/rummage)"


def urlopen(request: urllib.request.Request | str, timeout: float = 60):
    if isinstance(request, str):
        request = urllib.request.Request(request)
    if not request.has_header("User-agent"):
        request.add_header("User-Agent", USER_AGENT)
    return urllib.request.urlopen(request, timeout=timeout)
