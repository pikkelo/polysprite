"""An agent asks in the window before it deletes work (agent_ask.js): the prompt shows
what the agent wants with Don't Allow, Allow and Don't ask again; Allow deletes, Don't Allow refuses, and the
window says what the agent did. Screenshots at 1366×768 go to the artifacts' project-folders folder
(50-agent-confirm.png, 51-agent-confirm-dont-ask.png, 52-agents-setting.png)."""

import json
import os
import sys
import time
from pathlib import Path

from harness import ARTIFACTS_DIR, E2ETest, Suite, api, http


def _shot(page, name):
    folder = Path(ARTIFACTS_DIR) / "project-folders"
    folder.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(folder / name))


def _written(*parts):
    return os.path.isfile(Suite.path("projects", *parts, "project.json"))


class AgentsWithoutTasks(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def test_no_language_tasks_keeps_mcp_tools(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "parity"))
        from test_agent_tools import McpClient

        self.wait_js("pluginsDlgState.plugins.length > 0")
        self.assertFalse(self.page.locator("#app-drawer-buttons button, .app-drawer").count())
        self.page.click("#btn-open-models")
        self.assertFalse(self.page.is_visible("#setup-group-llm"))
        self.page.click("#settings-tab-agents")
        self.assertTrue(self.page.is_visible("#chk-settings-agents-without-asking"))
        self.assertFalse(self.page.is_visible("#settings-agents-llm-panel"))
        _shot(self.page, "agents-without-tasks.png")

        client = McpClient(Suite.engine.rust_exe, ("--url", Suite.base()), Suite.engine.env())
        self.addCleanup(client.close)
        client.init()
        self.assertIsInstance(client.call("get_state")["structuredContent"]["version"], int)
        self.assertTrue(client.call("find_tools", {"task": "GPU memory"})["structuredContent"]["tools"])


class AgentAsk(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        r = http(Suite.base(), "/api/lite/settings/agents", body={"without_asking": False})
        assert r.status == 200, r.body
        for kind, title in [("character", "Kat"), ("prop", "Wagon"), ("character", "Knight")]:
            api("/projects/create", {"kind": kind, "title": title})

    def _agent(self, tool, args):
        return api("/jobs?wait=0", {"tool": tool, "args": args}, headers={"X-Polysprite-Actor": "agent"})["job_id"]

    def _job(self, jid):
        end = time.monotonic() + 20
        while time.monotonic() < end:
            job = api(f"/jobs/{jid}?wait=2")
            if job["status"] not in ("queued", "running"):
                return job
        raise AssertionError(f"job {jid} didn't end")

    def _prompt(self):
        self.wait_overlay("#agent-ask-overlay", True)
        return self.page.locator("#agent-ask-text").text_content()

    def test_allow_deletes_and_dont_allow_refuses(self):
        self.wait_js("liveSync.online === true", 20, "event stream")
        self.js("() => agentAskLoad()")  # the window reported in: reading the waiting asks marks it open
        jid = self._agent("delete_project", {"project": "Kat"})
        self.assertEqual(self._prompt(), "The agent wants to delete Kat")
        self.assertEqual(self.js("document.activeElement && document.activeElement.id"), "btn-agent-ask-deny",
                         "a prompt that opens under the user's typing never allows by accident")
        self.assertEqual(api(f"/jobs/{jid}")["status"], "running", "the agent waits for the answer")
        self.assertTrue(_written("Kat"))
        self.page.wait_for_timeout(150)
        _shot(self.page, "50-agent-confirm.png")
        self.page.click("#btn-agent-ask-allow")
        self.wait_overlay("#agent-ask-overlay", False)
        self.assertEqual(self._job(jid)["status"], "succeeded")
        self.assertFalse(os.path.exists(Suite.path("projects", "Kat")))
        self.wait_toast("^The agent deleted Kat$")

        jid = self._agent("delete_project", {"project": "Wagon"})
        self.assertEqual(self._prompt(), "The agent wants to delete Wagon")
        self.page.check("#chk-agent-ask-again")
        self.page.wait_for_timeout(100)
        _shot(self.page, "51-agent-confirm-dont-ask.png")
        self.page.click("#btn-agent-ask-deny")
        self.wait_overlay("#agent-ask-overlay", False)
        job = self._job(jid)
        self.assertEqual((job["status"], job["error"]["code"]), ("failed", "declined"))
        self.assertTrue(_written("Wagon"))
        r = http(Suite.base(), "/api/lite/settings/agents")
        self.assertFalse(json.loads(r.body)["without_asking"], "Don't ask again only counts with Allow")

        # Esc is Don't Allow; Don't ask again with Allow stops the asking, and Settings reflects it
        jid = self._agent("delete_project", {"project": "Wagon"})
        self._prompt()
        self.page.keyboard.press("Escape")
        self.wait_overlay("#agent-ask-overlay", False)
        self.assertEqual(self._job(jid)["error"]["code"], "declined")
        jid = self._agent("delete_project", {"project": "Wagon"})
        self._prompt()
        self.page.check("#chk-agent-ask-again")
        self.page.click("#btn-agent-ask-allow")
        self.assertEqual(self._job(jid)["status"], "succeeded")
        self.assertFalse(os.path.exists(Suite.path("projects", "Wagon")))
        self.page.click("#btn-open-models")
        self.page.click("#settings-tab-agents")
        self.wait_js("document.getElementById('chk-settings-agents-without-asking').checked", 5, "the setting on")
        self.page.wait_for_timeout(150)
        _shot(self.page, "52-agents-setting.png")
        self.page.click("#chk-settings-agents-without-asking")
        self.wait_until(lambda: not json.loads(http(Suite.base(), "/api/lite/settings/agents").body)["without_asking"],
                        5, "the setting off again")
