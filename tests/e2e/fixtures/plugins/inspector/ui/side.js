// An extension page: a module its host mounts.
export function mount(root, ps) {
  const run = document.createElement("button");
  run.textContent = "Run";
  run.addEventListener("click", async () => {
    const answer = await ps.call("inspector.work", {});
    run.textContent = answer.done ? "Done" : "Failed";
  });
  ps.mount("3d.sidebar", run);
}
