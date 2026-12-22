// Set the theme before the page paints (no flash): saved choice, else the system setting.
// A separate file (loaded in <head>, not deferred) so the Content-Security-Policy can forbid inline scripts.
(function () {
  var saved = null;
  try { saved = localStorage.getItem("theme"); } catch (e) {}
  var dark = saved ? saved === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
})();
