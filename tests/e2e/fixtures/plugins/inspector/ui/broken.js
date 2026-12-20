ps.mount("screen.workbench", null, {
  mount() {
    throw new Error("broken on purpose");
  },
});
