#!/usr/bin/env python3
"""Extract slide body text and speaker notes from a .pptx into a UTF-8 text file."""
import argparse
import os
import re
import sys
import zipfile


def paragraphs(xml):
    lines = []
    for para in re.findall(r"<a:p>.*?</a:p>", xml, re.S):
        text = "".join(re.findall(r"<a:t>(.*?)</a:t>", para, re.S))
        text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        if text.strip():
            lines.append(text.strip())
    return lines


def notes_path(zf, slide_name):
    rel = "ppt/slides/_rels/%s.rels" % os.path.basename(slide_name)
    if rel not in zf.namelist():
        return None
    match = re.search(r'Target="[^"]*notesSlides/([^"]+)"',
                      zf.read(rel).decode("utf-8", "replace"))
    return "ppt/notesSlides/%s" % match.group(1) if match else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pptx")
    ap.add_argument("--pages", default="",
                    help="1-based page numbers, e.g. 7,8 (default: all)")
    ap.add_argument("--out", default="", help="output directory")
    ap.add_argument("--body", action="store_true", help="also dump slide body text")
    ap.add_argument("--max-chars", type=int, default=20000,
                    help="truncate each page's notes (default 20000)")
    a = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    if not os.path.isfile(a.pptx):
        print("ERROR file not found: %s" % a.pptx)
        return 1

    want = {int(x) for x in re.split(r"[,\s]+", a.pages) if x} if a.pages else None
    outdir = a.out or os.path.dirname(os.path.abspath(a.pptx))
    os.makedirs(outdir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.pptx))[0]
    tag = "all" if not want else "-".join(str(n) for n in sorted(want))
    dest = os.path.join(outdir, "%s_notes_%s.txt" % (stem, tag))

    try:
        zf = zipfile.ZipFile(a.pptx)
    except zipfile.BadZipFile:
        print("ERROR not a .pptx archive: %s" % a.pptx)
        return 1

    slides = sorted(
        (n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
        key=lambda n: int(re.search(r"(\d+)", n).group(1)))

    blocks, picked = [], 0
    for idx, name in enumerate(slides, start=1):
        if want and idx not in want:
            continue
        picked += 1
        block = ["===== page %d (%s) =====" % (idx, os.path.basename(name))]
        if a.body:
            block.append("--- body ---")
            block.append("\n".join(paragraphs(zf.read(name).decode("utf-8", "replace")))
                         or "(empty)")
        block.append("--- notes ---")
        np = notes_path(zf, name)
        notes = paragraphs(zf.read(np).decode("utf-8", "replace")) if np else []
        text = "\n".join(notes)
        if a.max_chars and len(text) > a.max_chars:
            text = text[:a.max_chars] + "\n...[truncated %d chars]" % (len(text) - a.max_chars)
        block.append(text or "(empty)")
        blocks.append("\n".join(block))
        print("page %d: notes %d chars" % (idx, len(text)))

    if not picked:
        print("ERROR no slides matched --pages %s (deck has %d slides)"
              % (a.pages, len(slides)))
        return 1

    with open(dest, "w", encoding="utf-8") as f:
        f.write("\n\n".join(blocks) + "\n")
    print("OK pages=%d dump_chars=%d" % (picked, sum(len(b) for b in blocks)))
    print("FILE %s" % dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
