"""Pin a plugin's model weights (named sources, revisions, file sizes and hashes) in `plugin.toml`.

Usage:
    python scripts/pin_plugin.py <plugin_dir> [--refresh]

Reads and rewrites `<plugin_dir>/plugin.toml` as text/TOML without running any plugin code.
All network calls require HTTPS on an allowlisted model host and reject private/loopback DNS targets.
Set `POLYSPRITE_PIN_FIXTURES=<path.json>` or inject `fetch_json`/`fetch_bytes` for offline tests.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import ipaddress
import json
import os
import re
import socket
import sys
import tomllib
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

FIXTURES_ENV = "POLYSPRITE_PIN_FIXTURES"
ALLOWED_PIN_HOSTS: tuple[str, ...] = (
    "huggingface.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "cdn-lfs-eu-1.huggingface.co",
    "cas-bridge.xethub.hf.co",
)
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_REV_RE = re.compile(r"^[0-9a-f]{7,64}$")
_HEADER_RE = re.compile(r"^\s*\[\[?([^\[\]]+)\]\]?\s*(?:#.*)?$")
_HF_BASE = re.compile(r"^https://huggingface\.co/([^/]+/[^/]+)/resolve/([^/]+)(/.*)?$")


def _check_safe_url(url: str, allowed_hosts: tuple[str, ...] = ALLOWED_PIN_HOSTS) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"Refused non-HTTPS URL: {url}")
    host = (parsed.hostname or "").lower()
    if not host or not any(host == h or host.endswith("." + h) for h in allowed_hosts):
        raise ValueError(f"Refused disallowed model host: {host!r}")
    for _family, _type, _proto, _canon, sockaddr in socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM):
        ip = ipaddress.ip_address(sockaddr[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
            raise ValueError(f"Refused private/local DNS target for {host}: {ip}")
    return url


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, allowed_hosts: tuple[str, ...]) -> None:
        super().__init__()
        self._allowed = allowed_hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_safe_url(newurl, self._allowed)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def safe_urlopen(url: str, *, allowed_hosts: tuple[str, ...] = ALLOWED_PIN_HOSTS, timeout: int = 60):
    _check_safe_url(url, allowed_hosts)
    opener = urllib.request.build_opener(_SafeRedirectHandler(allowed_hosts))
    req = urllib.request.Request(url, headers={"User-Agent": "polysprite-pin/1"})
    return opener.open(req, timeout=timeout)


def _load_fixtures() -> dict[str, Any] | None:
    p = os.environ.get(FIXTURES_ENV, "").strip()
    if not p:
        return None
    raw = json.loads(Path(p).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{FIXTURES_ENV} must point to a JSON object mapping URL -> payload")
    return raw


def _default_fetch_json(url: str) -> Any:
    fixtures = _load_fixtures()
    if fixtures is not None:
        if url not in fixtures:
            raise KeyError(f"Offline pin fixture missing URL: {url}")
        return fixtures[url]
    with safe_urlopen(url, allowed_hosts=ALLOWED_PIN_HOSTS, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _default_fetch_bytes(url: str) -> bytes:
    fixtures = _load_fixtures()
    if fixtures is not None:
        if url not in fixtures:
            raise KeyError(f"Offline pin fixture missing URL: {url}")
        val = fixtures[url]
        if isinstance(val, dict) and "b64" in val:
            return base64.b64decode(val["b64"])
        if isinstance(val, str):
            return val.encode("utf-8")
        return json.dumps(val).encode("utf-8")
    with safe_urlopen(url, allowed_hosts=ALLOWED_PIN_HOSTS, timeout=120) as resp:
        return resp.read()


def _toml_str(val: str) -> str:
    return json.dumps(val, ensure_ascii=False)


def _toml_value(value: Any) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return json.dumps(value, ensure_ascii=False)


def _format_model_section(header_line: str, spec: dict[str, Any]) -> list[str]:
    lines = [header_line]
    lines.extend(f"{key} = {_toml_value(value)}" for key, value in spec.items() if key != "files")
    lines.append("files = [")
    for f in spec["files"]:
        parts = [f"{key} = {_toml_value(value)}" for key, value in f.items()]
        lines.append("  { " + ", ".join(parts) + " },")
    return [*lines, "]", ""]


def _parse_header_key(raw_header: str) -> tuple[str, ...]:
    parts: list[str] = []
    cur = ""
    in_q = ""
    for ch in raw_header.strip():
        if in_q:
            if ch == in_q:
                in_q = ""
            else:
                cur += ch
        elif ch in ('"', "'"):
            in_q = ch
        elif ch == ".":
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip() or parts:
        parts.append(cur.strip())
    return tuple(p for p in parts if p)


def _rewrite_toml_sections(original_text: str, model_updates: dict[str, dict[str, Any]],
                           source_updates: dict[str, list[str]]) -> str:
    raw_lines = original_text.splitlines()
    blocks: list[tuple[tuple[str, ...] | None, str | None, list[str]]] = []
    cur_key: tuple[str, ...] | None = None
    cur_hdr: str | None = None
    cur_body: list[str] = []

    for line in raw_lines:
        m = _HEADER_RE.match(line)
        if m:
            blocks.append((cur_key, cur_hdr, cur_body))
            cur_key = _parse_header_key(m.group(1))
            cur_hdr = line
            cur_body = []
        else:
            cur_body.append(line)
    blocks.append((cur_key, cur_hdr, cur_body))

    out_lines: list[str] = []
    written_models: set[str] = set()

    for key, hdr, body in blocks:
        if key is None:
            out_lines.extend(body)
            continue
        if key == ("sources",) and source_updates:
            out_lines.append(hdr)
            out_lines.extend(f"{_toml_str(name)} = {_toml_value(bases)}" for name, bases in source_updates.items())
            out_lines.append("")
            continue
        if len(key) >= 2 and key[0] == "models" and key[1] in model_updates:
            if len(key) == 3 and key[2] == "files":
                continue
            if len(key) != 2:
                raise ValueError(f"Unsupported model table {'.'.join(key)}")
            out_lines.extend(_format_model_section(hdr or f"[models.{key[1]}]", model_updates[key[1]]))
            written_models.add(key[1])
            continue
        if hdr is not None:
            out_lines.append(hdr)
        out_lines.extend(body)

    for mid, spec in model_updates.items():
        if mid not in written_models:
            out_lines.append("")
            out_lines.extend(_format_model_section(f"[models.{mid}]", spec))

    return "\n".join(out_lines).rstrip() + "\n"


def pin_plugin(
    plugin_dir: str | Path,
    *,
    refresh: bool = False,
    fetch_json: Callable[[str], Any] | None = None,
    fetch_bytes: Callable[[str], bytes] | None = None,
) -> dict[str, Any]:
    root = Path(plugin_dir)
    manifest_path = root / "plugin.toml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No plugin.toml in {root}")

    get_json = fetch_json or _default_fetch_json
    get_bytes = fetch_bytes or _default_fetch_bytes

    original_text = manifest_path.read_text(encoding="utf-8")
    parsed = tomllib.loads(original_text)
    plugin_id = str(parsed.get("id") or root.name)
    raw_models = parsed.get("models") or {}

    summary: dict[str, Any] = {"plugin": plugin_id, "models": {}, "updated": False}
    model_updates: dict[str, dict[str, Any]] = {}
    sources = parsed.get("sources") or {}
    bases_by_name: dict[str, str] = {}
    siblings_by_base: dict[str, dict[str, Any]] = {}

    if isinstance(raw_models, dict):
        for mid, spec in raw_models.items():
            if not isinstance(spec, dict):
                continue
            files_in = spec.get("files") or []
            new_files: list[dict[str, Any]] = []
            for entry in files_in:
                f = dict(entry)
                has_pin = (
                    type(f.get("size_bytes")) is int
                    and f["size_bytes"] > 0
                    and _SHA_RE.fullmatch(str(f.get("sha256") or ""))
                )
                if f.get("local_only"):
                    if not has_pin:
                        raise ValueError(f"Local file '{f['path']}' needs size_bytes and sha256")
                    new_files.append(f)
                    continue
                name, separator, path = str(f.get("from", "")).partition(":")
                if not separator or not path or not sources.get(name):
                    raise ValueError(f"Model '{mid}' file '{f['path']}' needs from = source:path")
                if name not in bases_by_name:
                    base = sources[name][0].rstrip("/")
                    hf = _HF_BASE.fullmatch(base)
                    if hf:
                        repo, revision, subdir = hf.groups()
                        if refresh or not _REV_RE.fullmatch(revision):
                            revision = str(get_json(f"https://huggingface.co/api/models/{repo}").get("sha") or "").lower()
                            if not _REV_RE.fullmatch(revision):
                                raise ValueError(f"Could not resolve commit revision for Hugging Face repo '{repo}'")
                            base = f"https://huggingface.co/{repo}/resolve/{revision}{subdir or ''}"
                    bases_by_name[name] = base
                base = bases_by_name[name]
                if refresh or not has_pin or sources[name][0].rstrip("/") != base:
                    hf = _HF_BASE.fullmatch(base)
                    lfs = None
                    if hf:
                        repo, revision, subdir = hf.groups()
                        if base not in siblings_by_base:
                            metadata = get_json(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true")
                            siblings_by_base[base] = {
                                sibling["rfilename"]: sibling for sibling in metadata.get("siblings", [])
                                if isinstance(sibling, dict) and "rfilename" in sibling
                            }
                        hf_path = f"{(subdir or '').strip('/')}/{path}".lstrip("/")
                        lfs = siblings_by_base[base].get(hf_path, {}).get("lfs")
                    if lfs and lfs.get("size", 0) > 0 and _SHA_RE.fullmatch(str(lfs.get("oid", ""))):
                        f["size_bytes"] = lfs["size"]
                        f["sha256"] = lfs["oid"]
                    else:
                        payload = get_bytes(f"{base}/{path}")
                        if not payload:
                            raise ValueError(f"Could not pin an empty model file '{path}'")
                        f["size_bytes"] = len(payload)
                        f["sha256"] = hashlib.sha256(payload).hexdigest()
                new_files.append(f)

            if new_files != files_in:
                model_updates[mid] = {**spec, "files": new_files}
                summary["models"][mid] = {"files": len(new_files)}

    sources_changed = any(sources[name][0].rstrip("/") != base for name, base in bases_by_name.items())
    if model_updates or sources_changed:
        source_updates = {name: [bases_by_name.get(name, bases[0]), *bases[1:]]
                          for name, bases in sources.items()} if sources_changed else {}
        updated_text = _rewrite_toml_sections(original_text, model_updates, source_updates)
        tmp = manifest_path.with_name("plugin.toml.tmp")
        tmp.write_text(updated_text, encoding="utf-8")
        os.replace(tmp, manifest_path)
        summary["updated"] = True
    else:
        summary["updated"] = False
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pin HuggingFace model revisions and hashes in plugin.toml")
    parser.add_argument("plugin_dir", help="Path to a plugin folder containing plugin.toml")
    parser.add_argument("--refresh", action="store_true", help="Re-resolve existing model hashes")
    ns = parser.parse_args(argv)
    try:
        res = pin_plugin(ns.plugin_dir, refresh=ns.refresh)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not res["updated"]:
        print(f"{res['plugin']}: already pinned (use --refresh to re-resolve)")
        return 0
    print(f"Pinned {res['plugin']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
