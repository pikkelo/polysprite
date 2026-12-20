"""Apply history, undo step and mutation contract checks."""
from concurrent.futures import ThreadPoolExecutor, wait
import ctypes
import os
from pathlib import Path
import shutil
import time

import pytest

from regressions import ExpectedRegression
from test_projects_manage import LITE, api, open_path, stage_project

PLUGIN = "/api/plugins/probe-history"


def _stage_history_plugin(server):
    src = Path(__file__).parent / "fixtures" / "probe-history"
    shutil.copytree(src, server.data_dir / "plugins-dev" / src.name)


@pytest.fixture
def history_host(_server_registry):
    server, _worker = _server_registry.acquire(
        "history",
        kind="character",
        dev=True,
        prepare=_stage_history_plugin,
        keep_dev=("probe-history",),
    )
    # Set the initial face budget explicitly because the kernel leaves missing plugin fields unset.
    api(server, "POST", "/api/plugins/lowpoly/lowpoly/pixel-config", {"max_faces": 3000})
    api(server, "POST", LITE + "/history/clear", {})
    return server


def state(server):
    return api(server, "GET", LITE + "/state")


def history(server):
    return api(server, "GET", LITE + "/history")


def faces(server, variant="default"):
    state_2d = api(server, "GET", "/api/plugins/lowpoly/editor/state")
    assert state_2d["active_variant"] == variant
    return state_2d["max_faces"]


def record(server):
    api(server, "POST", LITE + "/edits/apply",
        {"edits": [{"action": "probe_history.refine", "args": {}, "plugin": "probe-history"}]})
    assert history(server)["can_undo"]


def hold_project(server):
    release = open_path(server) / "data/probe-history/release.txt"
    release.parent.mkdir(parents=True, exist_ok=True)
    job = api(server, "POST", LITE + "/jobs", {"action": "probe_history.hold", "args": {}})
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        current = api(server, "GET", LITE + f"/jobs/{job['id']}")
        assert current["status"] in {"queued", "running"}, current
        if current["status"] == "running" and current["progress"]["stage"] == "holding project":
            break
        time.sleep(0.01)
    else:
        pytest.fail(f"The holder never acquired the project write lock: {current}")
    return job, release


def test_a_queued_agent_job_doesnt_run_on_a_project_opened_after_it_was_asked(history_host):
    server = history_host
    for title in ("Kat", "Other"):
        stage_project(server.projects_dir, title, files={"variants/default/lowpoly/fixture.txt": b""})
    server.open_project("Kat")
    first, release = hold_project(server)
    path = LITE + "/jobs"
    identity = {"tool": "character.meta", "args": {"appearance_tags": "red hood"}}

    def finished(job):
        return api(server, "GET", path + f"/{job['id']}?wait=5")

    try:
        second = api(server, "POST", path + "?wait=0", identity)
        assert second["status"] in {"queued", "running"}
        with ThreadPoolExecutor(max_workers=1) as executor:
            opened = executor.submit(server.json, "POST", LITE + "/projects/open", {"path": "Other"})
            try:
                assert not wait([opened], timeout=0.1).done
            finally:
                release.touch()
            code, _, response = opened.result(timeout=5)
            assert code == 200, response
    finally:
        release.touch()

    assert finished(first)["status"] == "succeeded"
    late = finished(second)
    assert late["status"] == "failed", late
    assert state(server)["project"]["path"] == "Other"
    assert state(server)["project"]["data"].get("character", {}).get("appearance_tags", "") != "red hood"
    third = api(server, "POST", path + "?wait=0", identity)
    assert finished(third)["status"] == "succeeded"
    assert state(server)["project"]["data"]["character"]["appearance_tags"] == "red hood"
    error = late["error"]
    if error["code"] == "stale" and "Another project was opened" in error["detail"] and not error.get("fix"):
        raise ExpectedRegression(f"Job was safely refused with the generic stale error: {error}")
    assert error["code"] == "project_changed" and error["fix"]["tool"] == "get_state", error


def test_http_write_without_artifact_writes_waits_but_reads_and_stop_do_not(history_host):
    server = history_host
    job, release = hold_project(server)

    with ThreadPoolExecutor(max_workers=1) as executor:
        writer = executor.submit(server.json, "POST", PLUGIN + "/carve", {})
        try:
            done = wait([writer], timeout=0.1).done
            holding = api(server, "GET", LITE + f"/jobs/{job['id']}")
            assert not done, (writer.result()[0], holding["status"], holding.get("error"), holding.get("result"))
            assert holding["status"] == "running", holding
            assert "prompt" not in state(server)["project"]["data"]
            assert api(server, "POST", LITE + "/jobs/stop", {})["stopping"]
        finally:
            release.touch()
        code, _, body = writer.result(timeout=3)
        assert code == 200 and body["ok"], body
    assert state(server)["project"]["data"]["prompt"] == "new"


def test_post_without_artifact_writes_checks_version_and_invalidates_history(history_host):
    server = history_host
    record(server)
    version = state(server)["version"]
    code, _, err = server.json("POST", PLUGIN + "/change", {}, headers={"If-Match": str(version - 1)})
    assert (code, err["code"]) == (409, "stale"), err
    assert history(server)["can_undo"]
    code, _, out = server.json("POST", PLUGIN + "/change", {}, headers={"If-Match": str(version)})
    assert code == 200, out
    assert not history(server)["can_undo"]


def test_raw_mutation_checks_if_match_before_writing(history_host):
    server = history_host
    before = state(server)
    headers = {"If-Match": str(before["version"] - 1), "Content-Type": "application/octet-stream"}
    code, _, body = server.raw("POST", PLUGIN + "/raw", b"raw", headers)
    assert code == 409 and b"stale" in body, body
    assert "raw_seen" not in state(server)["project"]["data"]


def test_failed_inner_write_keeps_open_recorded_transaction_for_abort(history_host):
    server = history_host
    edits = [{"action": "probe_history.abort_faces", "args": {}, "plugin": "probe-history"}]
    outcome = api(server, "POST", LITE + "/edits/apply", {"edits": edits}, status=400)
    assert outcome["detail"] == "Failed after a write."
    assert faces(server) == 3000
    # The single Kernel Apply endpoint has already aborted the failed unit.
    assert not history(server)["open_tx"] and not history(server)["can_undo"]


@pytest.mark.parametrize("changed", [False, True], ids=["untouched", "retained"])
def test_error_answer_invalidates_undo_only_after_retained_writes(history_host, changed):
    server = history_host
    record(server)
    version = state(server)["version"]
    out = api(server, "POST", PLUGIN + f"/answer?changed={int(changed)}", {}, status=409)
    assert out["detail"] == "Partial write"
    assert (state(server)["version"] != version) is changed
    assert history(server)["can_undo"] is not changed
    if changed:
        assert faces(server) == 321


@pytest.mark.parametrize("http", [False, True], ids=["apply-dispatch", "http"])
def test_write_invalidates_history_but_declared_setting_keeps_it(history_host, http):
    server = history_host
    record(server)
    if http:
        api(server, "POST", PLUGIN + "/setting", {})
    else:
        queued(server, "probe_history.setting")
    assert history(server)["can_undo"]
    if http:
        api(server, "POST", PLUGIN + "/carve", {})
    else:
        queued(server, "probe_history.carve")
    assert not history(server)["can_undo"]
    assert not state(server)["undo"]["can_undo"]


def queued(server, action):
    job = api(server, "POST", LITE + "/jobs", {"action": action, "args": {}})
    result = api(server, "GET", LITE + f"/jobs/{job['id']}?wait=30")
    assert result["status"] == "succeeded", result


def test_a_finished_job_is_one_step(history_host):
    server = history_host
    api(server, "POST", "/api/plugins/lowpoly/variants/create", {"name": "o1"})
    api(server, "POST", LITE + "/variants/select", {"id": "o1"})
    api(server, "POST", "/api/plugins/lowpoly/lowpoly/pixel-config", {"max_faces": 3000})
    api(server, "POST", PLUGIN + "/refine", {})
    status = history(server)
    assert status["can_undo"] and status["undo_label"] == "Refine"
    api(server, "POST", LITE + "/undo", {})
    assert faces(server, "o1") == 3000


def test_a_failed_or_stopped_job_puts_the_outfit_back(history_host):
    server = history_host
    result = api(server, "POST", PLUGIN + "/texture", {}, status=409)
    assert result["code"] == "cancelled"
    assert faces(server) == 3000
    assert not history(server)["can_undo"]


def test_nested_steps_record_only_the_outer_one(history_host):
    server = history_host
    api(server, "POST", PLUGIN + "/paint", {})
    assert history(server)["undo_label"] == "Paint"
    api(server, "POST", LITE + "/undo", {})
    assert faces(server) == 3000
    assert not history(server)["can_undo"]


@pytest.mark.parametrize("nested", [
    pytest.param(False, id="direct"),
    pytest.param(True, id="nested"),
])
def test_failed_action_that_retains_a_change_invalidates_previous_undo(history_host, nested):
    server = history_host
    record(server)
    path = "/wrapper" if nested else "/partial"
    code, _, result = server.json("POST", PLUGIN + path, {})
    assert code >= 400 and "first output" in result["detail"]
    assert state(server)["project"]["data"]["prompt"] == "retained"
    can_undo = history(server)["can_undo"]
    if nested and can_undo:
        raise ExpectedRegression("A failed nested write left an unrelated Undo entry available")
    assert not can_undo


def test_caught_partial_write_still_invalidates_undo(history_host):
    server = history_host
    record(server)
    assert api(server, "POST", PLUGIN + "/catch", {})["ok"]
    assert faces(server) == 321
    can_undo = history(server)["can_undo"]
    if can_undo:
        raise ExpectedRegression("A caught error retained both 321 faces and the previous Undo entry")
    assert not can_undo


@pytest.mark.parametrize("changed", [False, True], ids=["untouched", "retained"])
def test_interrupted_action_only_changes_version_and_history_after_real_outputs(history_host, changed):
    server = history_host
    record(server)
    version = state(server)["version"]
    assert api(server, "POST", PLUGIN + "/stop", {"changed": changed})["interrupted"]
    assert (state(server)["version"] != version) is changed
    assert history(server)["can_undo"] is not changed


@pytest.mark.xfail(strict=True, raises=ExpectedRegression, reason="A concurrent Apply prevents history recording")
def test_while_another_apply_is_open_the_job_runs_unrecorded(history_host):
    server = history_host
    signals = server.data_dir / "plugin-data/probe-history"
    signals.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(api, server, "POST", LITE + "/edits/apply", {
            "edits": [{"action": "probe_history.hold_apply", "args": {}, "plugin": "probe-history"}]})
        try:
            deadline = time.monotonic() + 5
            while not (signals / "apply-entered.txt").exists() and time.monotonic() < deadline:
                assert not pending.done(), pending.result()
                time.sleep(0.02)
            assert (signals / "apply-entered.txt").is_file()
            job = api(server, "POST", LITE + "/jobs", {"action": "probe_history.refine", "args": {}})
            failing = api(server, "POST", LITE + "/jobs", {"action": "probe_history.boom", "args": {}})
            held = api(server, "GET", LITE + f"/jobs/{job['id']}?wait=1")
            ran_inside = held["status"] == "succeeded"
        finally:
            (signals / "apply-release.txt").write_text("release", encoding="utf-8")
        assert pending.result(timeout=10)["applied"][0]["action"] == "probe_history.hold_apply"
    assert api(server, "GET", LITE + f"/jobs/{job['id']}?wait=10")["status"] == "succeeded"
    boom = api(server, "GET", LITE + f"/jobs/{failing['id']}?wait=10")
    assert boom["status"] == "failed" and boom["error"]["detail"] == "boom"
    assert faces(server) == 50 or faces(server) == 3000
    undo_count = history(server)["undo_count"]
    if not ran_inside or undo_count != 1:
        raise ExpectedRegression(f"The job waited for Apply (ran inside {ran_inside}) and left {undo_count} Undo entries")
    api(server, "POST", LITE + "/undo", {})
    assert faces(server) == 3000 and not history(server)["can_undo"]


def test_a_job_whose_history_was_dropped_meanwhile_still_succeeds(history_host):
    server = history_host
    record(server)
    result = api(server, "POST", PLUGIN + "/dropper", {})
    assert result["ok"] and faces(server) == 50
    assert not history(server)["can_undo"]
    log = (server.logs_dir / "engine.log").read_text(encoding="utf-8")
    assert any("history" in line for line in log.splitlines()), log[-2000:]


def hold_open(path):
    """Make a project file unreadable so a snapshot cannot copy it: open with no sharing on Windows,
    no permissions elsewhere."""
    if os.name != "nt":
        os.chmod(path, 0)
        return lambda: os.chmod(path, 0o644)
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                   wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    handle = kernel.CreateFileW(str(path), 0x80000000, 0, None, 3, 0x80, None)
    assert handle not in (None, wintypes.HANDLE(-1).value), ctypes.get_last_error()
    return lambda: kernel.CloseHandle(handle)


def test_a_step_that_cant_open_runs_unrecorded_but_stop_still_stops(history_host):
    server = history_host
    locked = open_path(server) / "variants/default/lowpoly/locked.bin"
    locked.parent.mkdir(parents=True, exist_ok=True)
    locked.write_bytes(b"held open by the test")
    release = hold_open(locked)
    try:
        status, _, result = server.json("POST", PLUGIN + "/refine", {})
        assert status == 200, (status, result)
        assert result["ok"] and faces(server) == 50
        assert not history(server)["can_undo"]
    finally:
        release()
