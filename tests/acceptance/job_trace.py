"""Observe the terminal state and progress of a synchronous project action."""
from contextlib import closing
from http.client import HTTPConnection
import json

import pytest

from test_projects_manage import LITE, api


def run_with_job_trace(studio, action, path, args):
    with closing(HTTPConnection("127.0.0.1", studio.port, timeout=10)) as connection:
        connection.request("GET", LITE + "/events", headers={"Accept": "text/event-stream"})
        with connection.getresponse() as stream:
            assert stream.status == 200
            result = api(studio, "POST", path, args)
            stages = []
            for line in stream:
                if not line.startswith(b"data:"):
                    continue
                event = json.loads(line.removeprefix(b"data:"))
                job = event["data"]
                if event["kind"] != "job" or job["action"] != action:
                    continue
                if job["status"] in {"succeeded", "failed", "cancelled"}:
                    assert job["status"] == "succeeded", job
                    return result, stages
                stage = job["progress"]["stage"]
                if job["status"] == "running" and stage and (not stages or stage != stages[-1]):
                    stages.append(stage)
    pytest.fail(f"The progress stream ended before {action} finished")
