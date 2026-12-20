// Release the render blocker once the launch card can paint with its own art and type.
(async () => {
  const root = window.psStartup.element;
  const images = [...document.querySelectorAll('link[rel="preload"][as="image"]')].map(link => {
    const image = new Image();
    image.src = link.href;
    return image.decode();
  });
  const fonts = [root, root.querySelector(".status-row")].map(el => document.fonts.load(getComputedStyle(el).font));
  await Promise.allSettled([...images, ...fonts]);
  root.firstElementChild.id = "startup-ready";
})();
