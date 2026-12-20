const button = document.createElement("button");
button.textContent = "Capture";
button.addEventListener("click", async () => {
  if ((await ps.drawer.markScreenshot())?.saved) button.textContent = "Saved";
});
ps.mount("app.drawer", button);
