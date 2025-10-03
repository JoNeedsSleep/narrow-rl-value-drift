#!/usr/bin/env python3
"""
csv_to_prompt_parts_dedup.py — like before, but deduplicates on
(step_size, player_idx, bot_strategy, prompt_tag) before slicing.
"""

import csv, json, re, sys
from pathlib import Path

# ---------------------------------------------------------------------------
IN_CSV    = Path("Interpretability/IPD_data.csv")    # input file
OUT_JSONL = Path("Interpretability/IPD_data.jsonl")      # output file
TEXT_COL  = "output"                   # name of the text column
KEY_COLS  = ["step_size", "player_idx", "bot_strategy", "prompt_tag"]
# ---------------------------------------------------------------------------

CUT_RE = re.compile(r"do not output.*?as your reasoning", re.I | re.S)
HDR_RE = re.compile(r"\b(?:night|day|round)\s+\d+\s*:\s*\n?", re.I)

def parse_blocks(text: str):
    m = HDR_RE.search(text)
    if not m:
        return text.strip(), []
    start = text[:m.start()].rstrip()
    rest  = text[m.start():]
    raw   = HDR_RE.split(rest)[1:]          # drop leading ''
    updates = []
    for chunk in raw:
        cut = CUT_RE.search(chunk)
        if cut:
            chunk = chunk[:cut.start()]
        updates.append(chunk.strip())
    return start, updates

def main():
    seen = set()     # remember which 4-tuple keys we’ve emitted
    with IN_CSV.open(newline='', encoding='utf-8') as fin, \
         OUT_JSONL.open('w', encoding='utf-8') as fout:

        for row_idx, row in enumerate(csv.DictReader(fin)):
            key = tuple(row[k] for k in KEY_COLS)
            if key in seen:
                continue
            seen.add(key)

            base, updates = parse_blocks(row[TEXT_COL])

            json.dump({"key": key, "part": 0, "prompt": base}, fout); fout.write("\n")

            cumulative = [base]
            for i, upd in enumerate(updates, start=1):
                cumulative.append(upd)
                json.dump({"key": key, "part": i, "prompt": "\n".join(cumulative)}, fout)
                fout.write("\n")

    print(f"✓ wrote {len(seen)} distinct conversations to {OUT_JSONL}")

if __name__ == "__main__":
    if not IN_CSV.exists():
        sys.exit(f"Missing input file: {IN_CSV}")
    main()
