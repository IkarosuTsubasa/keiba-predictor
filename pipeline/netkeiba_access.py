"""Persist a netkeiba denial across scheduler ticks and local processes."""

import json
import logging
import math
import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit


BLOCK_REASON = "netkeiba_access_blocked"


class NetkeibaAccessBlocked(RuntimeError):
    reason = BLOCK_REASON


def pause_file(base_dir=None):
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent
    return root / "data" / "_shared" / "pause_netkeiba_access.json"


def access_paused(base_dir=None):
    marker = pause_file(base_dir)
    if marker.exists():
        return True
    try:
        return marker.with_name("netkeiba_retry_after").stat().st_mtime > time.time()
    except FileNotFoundError:
        return False


def require_access(base_dir=None):
    if access_paused(base_dir):
        raise NetkeibaAccessBlocked(BLOCK_REASON)


def check_url(url):
    if is_netkeiba(url):
        require_access()


def is_netkeiba(url):
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower().rstrip(".")
    except (TypeError, ValueError):
        return False
    return parsed.scheme in ("http", "https") and (host == "netkeiba.com" or host.endswith(".netkeiba.com"))


def record_denial(url, *, base_dir=None, source="http", task_id="", status=403):
    if not is_netkeiba(url):
        return
    path = pause_file(base_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    parsed = urlsplit(url)
    record = {"reason": BLOCK_REASON, "status": status, "host": parsed.hostname,
              "path": parsed.path, "source": source, "task_id": task_id,
              "recorded_at": datetime.now(timezone.utc).isoformat()}
    try:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream)
    except FileExistsError:
        return
    logging.getLogger(__name__).error("%s %s", BLOCK_REASON, record)


def _retry_deadline(value):
    now = time.time()
    try:
        if value.isascii() and value.isdecimal():
            return now + int(value)
        return parsedate_to_datetime(value).timestamp()
    except (ValueError, TypeError, OverflowError, OSError, IndexError):
        return None


def record_rate_limit(url, retry_at, *, base_dir=None, source="http", task_id=""):
    """Persist the longest known Retry-After across workers and signed callbacks."""
    if not is_netkeiba(url):
        return
    if type(retry_at) in (int, float):
        try:
            if math.isfinite(retry_at) and retry_at >= 0:
                path = pause_file(base_dir).with_name("netkeiba_retry_after")
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("ab") as handle:
                    if os.name == "posix":
                        import fcntl
                        fcntl.flock(handle, fcntl.LOCK_EX)
                    until = max(retry_at, os.fstat(handle.fileno()).st_mtime)
                    os.utime(path, (until, until))
                    if path.stat().st_mtime >= until - 0.001:
                        return
        except (OverflowError, ValueError, OSError):
            pass
    record_denial(url, base_dir=base_dir, source=source, task_id=task_id, status=429)


def _check_response(url, status, headers):
    if not is_netkeiba(url):
        return
    if status == 429:
        deadline = _retry_deadline(str(headers.get("Retry-After", "")).strip())
        record_rate_limit(url, deadline)
        logging.getLogger(__name__).warning("netkeiba HTTP 429 host=%s retry_after=%s",
                                            urlsplit(url).hostname, headers.get("Retry-After"))
    elif status == 403:
        record_denial(url)
    elif headers.get("cf-mitigated", "") == "challenge":
        record_denial(url, source="challenge", status=status)
    else:
        return
    raise NetkeibaAccessBlocked(f"{BLOCK_REASON}: HTTP {status} for url: {url}")


def guarded_get(get, url, **kwargs):
    check_url(url)
    response = get(url, **kwargs)
    response_url = getattr(response, "url", None)
    try:
        _check_response(response_url if isinstance(response_url, str) and response_url else url,
                        getattr(response, "status_code", None), getattr(response, "headers", {}) or {})
    except NetkeibaAccessBlocked:
        response.close()
        raise
    return response


def guarded_urlopen(opener, request, **kwargs):
    check_url(request.full_url)
    try:
        response = opener(request, **kwargs)
    except HTTPError as exc:
        try:
            _check_response(exc.geturl(), exc.code, exc.headers or {})
        except NetkeibaAccessBlocked:
            exc.close()
            raise
        raise
    try:
        _check_response(request.full_url, getattr(response, "status", None), getattr(response, "headers", {}) or {})
    except NetkeibaAccessBlocked:
        response.close()
        raise
    return response


def callback_denial_url(log, status=403):
    # Both the existing Actions traceback and the local worker identify the URL
    # on the same line as the HTTP status. Ignore unrelated services' 403s.
    pattern = rf"(?:{status} Client Error:[^\n]*? for url:|netkeiba_access_blocked: HTTP {status} for url:)\s*(https?://[^\s\"<>]+)"
    for url in re.findall(pattern, log, re.IGNORECASE):
        if is_netkeiba(url):
            return url
    return ""
