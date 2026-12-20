/* Native shell bridge; presentation is shared with workspace restoration. */
(function () {
  "use strict";
  const screen = window.psStartup;
  if (!screen) return;
  let knownPort = parseInt(new URLSearchParams(location.search).get("port") || "0",10) || 0;
  let entering = false;
  let faulted = false;
  let pollBusy = false;
  function invoke(command) {
    if (window.__TAURI__?.core?.invoke) return window.__TAURI__.core.invoke(command,{});
    if (window.__TAURI_INTERNALS__?.invoke) return window.__TAURI_INTERNALS__.invoke(command,{});
    return null;
  }
  function enterStudio() {
    if (entering || !knownPort) return;
    entering = true;
    screen.setStatus("Opening workspace…");
    location.replace("http://127.0.0.1:" + knownPort + "/?boot_started=" + screen.startedAt);
  }
  function fail(headline, details) { faulted = true; screen.fail(headline,details); }
  async function pollOnce() {
    if (entering || faulted || pollBusy) return;
    pollBusy = true;
    try {
      const response = invoke("engine_status");
      if (response) {
        const state = await response;
        if (state?.port) knownPort = state.port;
        if (state?.ready && knownPort) { enterStudio(); return; }
        if (state?.error) { fail(state.error,state.error + (state.log_tail?.trim() ? "\n\n"+state.log_tail : "")); return; }
        if (state && !state.running && state.exit_code !== null && state.exit_code !== undefined) {
          fail("Engine exited early (code " + state.exit_code + ").",
            (state.root_dir ? "Root:   " + state.root_dir + "\n\n" : "") + (state.log_tail || "Process exited with no output."));
        }
      } else if (knownPort) {
        const response = await fetch("http://127.0.0.1:"+knownPort+"/api/health",{cache:"no-store"});
        if (response.ok) enterStudio();
      }
    } catch (_) { /* Binding and health connection failures are retried on the next poll. */ }
    finally { pollBusy = false; }
  }
  screen.onRetry = async () => {
    entering = false; faulted = false;
    try {
      const response = invoke("retry_engine");
      if (response) {
        const state = await response;
        if (state?.port) knownPort = state.port;
      }
    } catch (error) { fail("Retry failed: " + String(error),String(error)); return; }
    await pollOnce();
  };
  setInterval(pollOnce,180);
  pollOnce();
})();
