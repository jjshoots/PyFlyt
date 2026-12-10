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
  is not inside a scroll container.

Elements that are not shown (``display: none``, closed dialogs, hidden) are
not checked. A clean site returns ``offenders: 0``.

Usage::

    uv run python tools/docs_overflow_check.py SITE_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

JS_BODY = r"""(async () => {
  const pages = __PAGES__;
  const widths = [390, 1440];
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
      const hits = [];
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
          const text = culprit ? (culprit.textContent || "").trim().slice(0, 40) : "";
          hits.push(["clipped-overflow", desc(el), el.scrollWidth, el.clientWidth,
                     culprit ? desc(culprit) : "", text]);
        }
        if (r.right > vw + 1 && !inScroller(el) && !hidden(el)) {
          hits.push(["past-viewport", desc(el), Math.round(r.right), vw]);
        }
      }
      const seen = new Set();
      for (let i = hits.length - 1; i >= 0; i--) {
        const key = hits[i][0] + hits[i][4] + hits[i][5];
        if (hits[i][0] === "clipped-overflow" && hits[i][4] && seen.has(key)) hits.splice(i, 1);
        else seen.add(key);
      }
      if (hits.length) out.push({ page: p, width: w, n: hits.length, hits: hits.slice(0, 6) });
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
