"""Contract guards for the Polysprite Studio Kernel (docs/KERNEL_CONTRACTS.md).

- Static parity between `plugins/*/ui/**/*.js` `ps.<method>` calls and `ps_frame.js`.
- Every declared plugin stage has a `runHooks` caller and every declared slot is mounted.
"""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PS_FRAME_JS = ROOT / "app" / "ui" / "js" / "frame" / "ps_frame.js"
PLUGINS_DIR = ROOT / "plugins"


def test_plugin_ui_ps_calls_match_ps_frame() -> None:
    frame_src = PS_FRAME_JS.read_text(encoding="utf-8")
    m = re.search(r"const\s+ps\s*=\s*\{(.*?)\n\s*\};", frame_src, re.S)
    assert m, "Could not locate `const ps = { ... };` in ps_frame.js"
    exported = set(re.findall(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:[:,(])", m.group(1), re.M))
    assert {"call", "mount", "ui", "assets", "state"}.issubset(exported)

    unexpected: list[tuple[str, str]] = []
    for js in sorted(PLUGINS_DIR.glob("*/ui/**/*.js")):
        rel = js.relative_to(ROOT).as_posix()
        src = js.read_text(encoding="utf-8")
        src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
        src = re.sub(r"//[^\n]*", "", src)
        for call_m in re.finditer(r"(?<![A-Za-z0-9_$.])ps\.([A-Za-z_][A-Za-z0-9_]*)\s*\(", src):
            member = call_m.group(1)
            if member not in exported:
                unexpected.append((rel, member))
    assert not unexpected, f"Plugin UI calls nonexistent window.ps methods: {unexpected}"


def _strip_js_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def _extract_brace_block(src: str, start_brace: int) -> str:
    depth = 0
    in_str: str | None = None
    escape = False
    for idx in range(start_brace, len(src)):
        ch = src[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ('"', "'", "`"):
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start_brace + 1 : idx]
    return ""


def _top_level_object_keys(block: str) -> list[str]:
    keys: list[str] = []
    depth = 0
    in_str: str | None = None
    escape = False
    i = 0
    n = len(block)
    while i < n:
        ch = block[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ("{", "[", "("):
            depth += 1
            i += 1
            continue
        if ch in ("}", "]", ")"):
            depth -= 1
            i += 1
            continue
        if depth == 0:
            m = re.match(r"""(?:["']([^"']+)["']|([A-Za-z_][A-Za-z0-9_]*))\s*:""", block[i:])
            if m:
                keys.append(m.group(1) or m.group(2))
                i += m.end()
                continue
        if ch in ('"', "'", "`"):
            in_str = ch
        i += 1
    return keys


def test_declared_extension_points_are_live() -> None:
    """Every declared stage has a `runHooks` caller and every declared slot is mounted on a screen."""
    declared_stages: list[tuple[str, str]] = []
    declared_slots: list[tuple[str, str]] = []
    mounted_slots: set[str] = set()
    called_stages: set[str] = set()

    for plugin_js in sorted(PLUGINS_DIR.glob("*/plugin.js")):
        rel = plugin_js.relative_to(ROOT).as_posix()
        src = _strip_js_comments(plugin_js.read_text(encoding="utf-8"))
        for m in re.finditer(r"(?<![A-Za-z0-9_$.])stages\s*:\s*\{", src):
            block = _extract_brace_block(src, m.end() - 1)
            for stage_id in _top_level_object_keys(block):
                declared_stages.append((rel, stage_id))
        for m in re.finditer(r"(?<![A-Za-z0-9_$.])slots\s*:\s*\{", src):
            block = _extract_brace_block(src, m.end() - 1)
            for slot_id in _top_level_object_keys(block):
                declared_slots.append((rel, slot_id))

    for js in sorted(PLUGINS_DIR.glob("**/*.js")):
        src = _strip_js_comments(js.read_text(encoding="utf-8"))
        for m in re.finditer(r"""runHooks\s*\(\s*["']([^"']+)["']""", src):
            called_stages.add(m.group(1))
        for m in re.finditer(r"""(?<![A-Za-z0-9_$.])slots\s*:\s*\[([^\]]*)\]""", src, flags=re.S):
            for s in re.findall(r"""["']([^"']+)["']""", m.group(1)):
                mounted_slots.add(s)

    assert declared_stages, "Expected at least one declared stage across plugins/*/plugin.js"
    assert declared_slots, "Expected at least one declared slot across plugins/*/plugin.js"

    dead_stages = [
        (rel, stage_id)
        for rel, stage_id in declared_stages
        if stage_id not in called_stages
    ]
    unmounted_slots = [
        (rel, slot_id)
        for rel, slot_id in declared_slots
        if slot_id not in mounted_slots
    ]
    assert not dead_stages, f"Declared stages with zero ctx.runHooks(...) callers: {dead_stages}"
    assert not unmounted_slots, f"Declared slots never mounted on any screen: {unmounted_slots}"
