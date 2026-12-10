import gzip
import json
import ssl
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from curl_cffi import requests as cffi_requests

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


@dataclass
class HttpResponse:
    status_code: int
    text: str

    def json(self):
        return json.loads(self.text)


_PREFER_NATIVE_SSL = False


def _is_ssl_cert_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "ssl certificate" in msg or "curl: (60)" in msg or "unable to get local issuer certificate" in msg


def _decode_urllib_body(raw_bytes: bytes, content_encoding: str = "") -> str:
    enc = (content_encoding or "").lower()
    data = raw_bytes
    if "gzip" in enc or (len(data) >= 2 and data[:2] == b"\x1f\x8b"):
        try:
            data = gzip.decompress(data)
        except Exception:
            pass
    elif "deflate" in enc:
        try:
            data = zlib.decompress(data)
        except Exception:
            try:
                data = zlib.decompress(data, -zlib.MAX_WBITS)
            except Exception:
                pass
    return data.decode("utf-8-sig", errors="replace")


def http_get(url: str, headers: dict = None, timeout: int = 18) -> HttpResponse:
    """
    安全 HTTP GET：
    1. 優先使用 curl_cffi（支援 TLS 指紋模擬，適合 Cloudflare/Linux CI）。
    2. 若本機系統憑證鏈導致 curl_cffi 失敗，安全降級使用 Python 原生系統信任庫並自動處理 gzip/deflate 解壓。
    """
    global _PREFER_NATIVE_SSL
    req_headers = {"User-Agent": DEFAULT_UA}
    if headers:
        req_headers.update(headers)

    if not _PREFER_NATIVE_SSL:
        try:
            resp = cffi_requests.get(url, headers=req_headers, impersonate="chrome", timeout=timeout)
            return HttpResponse(status_code=resp.status_code, text=resp.text)
        except Exception as e:
            if not _is_ssl_cert_error(e):
                raise
            _PREFER_NATIVE_SSL = True

    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            body = _decode_urllib_body(resp.read(), resp.headers.get("Content-Encoding", ""))
            return HttpResponse(status_code=resp.status, text=body)
    except urllib.error.HTTPError as e:
        raw = e.read() if e.fp else b""
        body = _decode_urllib_body(raw, e.headers.get("Content-Encoding", "") if e.headers else "")
        return HttpResponse(status_code=e.code, text=body)


def http_post_json(url: str, payload: dict, headers: dict = None, timeout: int = 18) -> HttpResponse:
    """安全 HTTP POST JSON，支援作業系統信任庫降級與 gzip 自動解壓。"""
    global _PREFER_NATIVE_SSL
    req_headers = {"User-Agent": DEFAULT_UA, "Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)

    if not _PREFER_NATIVE_SSL:
        try:
            resp = cffi_requests.post(url, headers=req_headers, json=payload, impersonate="chrome", timeout=timeout)
            return HttpResponse(status_code=resp.status_code, text=resp.text)
        except Exception as e:
            if not _is_ssl_cert_error(e):
                raise
            _PREFER_NATIVE_SSL = True

    ctx = ssl.create_default_context()
    data_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data_bytes, method="POST", headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            body = _decode_urllib_body(resp.read(), resp.headers.get("Content-Encoding", ""))
            return HttpResponse(status_code=resp.status, text=body)
    except urllib.error.HTTPError as e:
        raw = e.read() if e.fp else b""
        body = _decode_urllib_body(raw, e.headers.get("Content-Encoding", "") if e.headers else "")
        return HttpResponse(status_code=e.code, text=body)
