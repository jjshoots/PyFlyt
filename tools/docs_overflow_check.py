"""Write a browser script that finds horizontal overflow on every built docs page.

The script does not start a browser. It writes one JavaScript function into
the built site. Serve the site, open any page of it in a browser that is
already running, and evaluate::

    async () => (0, eval)(await (await fetch("/_overflow_check.js")).text())()

(for example with the chrome-devtools ``evaluate_script`` tool). The function loads each page in a same-origin iframe
at 390 px and at 1440 px wide, and reports:

* ``clipped-overflow``: an element whose ``scrollWidth`` is larger than its
  ``clientWidth`` and whose ``overflow-x`` is not ``auto`` or ``scroll``;
* ``past-viewport``: an element whose right edge is past the viewport and that
  is not inside a scroll container;
* ``table-scrolls`` (above 720 px only): a generated table (``pyflyt-table``)
  that is wider than its column, so that its wrapper scrolls sideways. The
  field tables have fixed column shares and must never do this.

Elements that are not shown (``display: none``, closed dialogs, hidden) are
not checked. Each finding is an object with its ``kind``. A clean site
returns ``offenders: 0``.

Usage::

    uv run python tools/docs_overflow_check.py SITE_DIR
    python3 -m http.server --directory SITE_DIR 8000
    # open http://localhost:8000/index.html, then evaluate the function above
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

JS_BODY = r"""(async () => {
  const pages = __PAGES__;
  const widths = [390, 1440];
  // above this width a generated table is a table, not stacked cards
  const stackedBelow = 720;
  const out = [];
  const frame = document.createElement("iframe");
  frame.style.cssText =
    "position:absolute;left:0;top:0;height:900px;border:0;visibility:hidden";
  document.body.appendChild(frame);
  const scrollable = (v) => v === "auto" || v === "scroll";
  const skipTags = new Set(["SCRIPT", "STYLE", "path", "text", "g", "line",
    "rect", "circle", "tspan", "polygon", "marker", "defs", "polyline"]);
  for (const w of widths) {
    frame.style.width = w + "px";
    for (const p of pages) {
      await new Promise((res) => { frame.onload = res; frame.src = "/" + p + "?t=" + Date.now(); });
      await new Promise((r) => setTimeout(r, 400));
      const doc = frame.contentDocument, win = frame.contentWindow;
      const vw = doc.documentElement.clientWidth;
      // one finding for each kind and culprit: the same long word in many
      // cells of one table is one finding
      const hits = new Map();
      const add = (hit) => {
        const key = [hit.kind, hit.element, hit.culprit || "", hit.text || ""].join("|");
        if (!hits.has(key)) hits.set(key, hit);
      };
      const desc = (el) => {
        let s = el.tagName.toLowerCase();
        if (el.id) s += "#" + el.id;
        if (el.classList.length) s += "." + [...el.classList].slice(0, 3).join(".");
        return s;
      };
      // inside a scroll container that itself fits the viewport
      const inScroller = (el) => {
        for (let a = el.parentElement; a && a !== doc.body; a = a.parentElement) {
          if (scrollable(win.getComputedStyle(a).overflowX) &&
              a.getBoundingClientRect().right <= vw + 1) return true;
        }
        return false;
      };
      const hidden = (el) => {
        for (let a = el; a; a = a.parentElement) {
          const cs = win.getComputedStyle(a);
          if (cs.display === "none" || cs.visibility === "hidden") return true;
          if (a.tagName === "DIALOG" && !a.open) return true;
        }
        return false;
      };
      for (const el of doc.body.querySelectorAll("*")) {
        if (skipTags.has(el.tagName)) continue;
        const cs = win.getComputedStyle(el);
        if (["inline", "none", "contents"].includes(cs.display)) continue;
        const r = el.getBoundingClientRect();
        // zero-size and screen-reader-only elements are not seen
        if (r.width <= 1 || r.height <= 1) continue;
        if (el.tagName !== "svg" && el.clientWidth > 0 &&
            el.scrollWidth > el.clientWidth + 1 && !scrollable(cs.overflowX) &&
            !hidden(el)) {
          // name the content that sticks out: the deepest descendant past
          // the right edge of this element
          let culprit = null;
          for (const d of el.querySelectorAll("*")) {
            const dr = d.getBoundingClientRect();
            if (dr.width > 1 && dr.right > r.right + 1) culprit = d;
          }
          add({ kind: "clipped-overflow", element: desc(el),
                scrollWidth: el.scrollWidth, clientWidth: el.clientWidth,
                culprit: culprit ? desc(culprit) : "",
                text: culprit ? (culprit.textContent || "").trim().slice(0, 40) : "" });
        }
        if (r.right > vw + 1 && !inScroller(el) && !hidden(el)) {
          add({ kind: "past-viewport", element: desc(el),
                right: Math.round(r.right), viewport: vw });
        }
      }
      // a generated table that is wider than its column on a wide screen:
      // its wrapper scrolls, so the rules above do not see it, but the
      // reader must scroll to see the last column
      if (w > stackedBelow) {
        for (const table of doc.querySelectorAll(".bd-article table.pyflyt-table")) {
          const box = table.parentElement;
          if (hidden(table) || !box) continue;
          if (table.getBoundingClientRect().width > box.clientWidth + 1) {
            const cls = [...table.classList].find((c) => c.endsWith("-table") &&
              c !== "pyflyt-table") || "";
            add({ kind: "table-scrolls", element: desc(table), table: cls,
                  tableWidth: Math.round(table.getBoundingClientRect().width),
                  columnWidth: box.clientWidth });
          }
        }
      }
      if (hits.size) {
        const list = [...hits.values()];
        out.push({ page: p, width: w, n: list.length, hits: list.slice(0, 6) });
      }
    }
  }
  frame.remove();
  return { pages: pages.length, views: pages.length * widths.length,
           offenders: out.length, out };
})
"""


def main() -> None:
    """Write the check script for every HTML page of the built site."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("site", type=Path, help="the built HTML directory")
    parser.add_argument(
        "--out", type=Path, help="the .js file (default: SITE/_overflow_check.js)"
    )
    args = parser.parse_args()
    args.out = args.out or args.site / "_overflow_check.js"

    pages = sorted(
        p.relative_to(args.site).as_posix()
        for p in args.site.rglob("*.html")
        if not any(part.startswith("_") for part in p.relative_to(args.site).parts)
    )
    args.out.write_text(JS_BODY.replace("__PAGES__", json.dumps(pages)))
    print(f"{len(pages)} pages -> {args.out}")


if __name__ == "__main__":
    main()
