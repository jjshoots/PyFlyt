// Starts each documentation clip only while it is on screen.
// With "prefers-reduced-motion: reduce" no clip starts by itself: the poster
// stays and the reader gets the video controls.
(function () {
  var videos = document.querySelectorAll("video[data-autoplay]");
  if (!videos.length) return;
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce || !("IntersectionObserver" in window)) {
    videos.forEach(function (video) {
      video.controls = true;
    });
    return;
  }
  var observer = new IntersectionObserver(
    function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.play().catch(function () {});
        } else {
          entry.target.pause();
        }
      });
    },
    { threshold: 0.25 }
  );
  videos.forEach(function (video) {
    observer.observe(video);
  });
})();

// Gives each cell of a hand-written table the name of its column, so that on
// a narrow screen the CSS can stack each row as a card (see custom.css,
// "stacked tables"). The generated tables carry these labels already.
(function () {
  var tables = document.querySelectorAll(
    ".bd-article table.table:not(.pyflyt-table)"
  );
  tables.forEach(function (table) {
    var heads = table.querySelectorAll("thead th");
    if (!heads.length) return;
    var names = Array.prototype.map.call(heads, function (th) {
      return th.textContent.trim();
    });
    table.classList.add("pyflyt-stack");
    if (names.length === 2) table.classList.add("pyflyt-stack-2");
    table.querySelectorAll("tbody tr").forEach(function (row) {
      Array.prototype.forEach.call(row.children, function (cell, i) {
        if (names[i]) cell.setAttribute("data-label", names[i]);
      });
    });
  });
})();
