ps.mount("screen.workbench", null, {
  mount(wb) {
    const run = document.createElement("button");
    run.textContent = "Run";
    const status = document.createElement("p");
    status.textContent = "Idle";
    run.addEventListener("click", async () => {
      run.disabled = true;
      status.textContent = "Working";
      await ps.call("inspector.work", {});
      status.textContent = "Done";
    });
    const job = document.createElement("button");
    job.textContent = "Start job";
    job.addEventListener("click", async () => {
      job.disabled = true;
      status.textContent = "Job running";
      await ps.runJob("Slow work", "inspector.slow", {}, { rethrow: true });
      status.textContent = "Job done";
      job.disabled = false;
    });
    wb.root.append(run, job, status);
  },
});
