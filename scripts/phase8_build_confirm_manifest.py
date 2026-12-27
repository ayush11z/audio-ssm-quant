#!/usr/bin/env python
"""Phase 8, step 4 (confirmation): a fresh evaluation set, disjoint from the
140 Phase 1 clips every earlier Phase 8 result was computed on.

20 clips per class x 35 classes = 700, drawn from Speech Commands V2's
official testing_list.txt (so also disjoint from the training-split
calibration clips), excluding every source clip already in
results/phase1_eval_manifest.json. Seeded (seed 8), deterministic.

Output has the same row shape the Phase 8 eval scripts read
({"source_clip", "word", "length_sec": "native"}), so they can take it
via --manifest.

    python scripts/phase8_build_confirm_manifest.py
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "SpeechCommands" / "speech_commands_v0.02"
OLD = ROOT / "results" / "phase1_eval_manifest.json"
OUT = ROOT / "results" / "phase8_confirm_manifest.json"
PER_CLASS = 20
SEED = 8


def main():
    old_rows = json.load(open(OLD))["data"]
    used = {m["source_clip"] for m in old_rows}
    vocab = sorted({m["word"] for m in old_rows})
    assert len(vocab) == 35
    test = [l.strip() for l in open(RAW / "testing_list.txt") if l.strip()]
    by_class = {}
    for rel in test:
        w = rel.split("/")[0]
        if w in vocab and rel not in used:
            by_class.setdefault(w, []).append(rel)
    rng = random.Random(SEED)
    rows = []
    for w in vocab:
        files = sorted(by_class[w])
        rng.shuffle(files)
        assert len(files) >= PER_CLASS, (w, len(files))
        rows += [{"source_clip": f, "word": w, "length_sec": "native", "position": None}
                 for f in files[:PER_CLASS]]
    rng.shuffle(rows)  # so --limit smoke runs see mixed classes
    assert len(rows) == PER_CLASS * 35 and not ({r["source_clip"] for r in rows} & used)
    json.dump({"seed": SEED, "per_class": PER_CLASS, "excludes": str(OLD.relative_to(ROOT)), "data": rows},
              open(OUT, "w"), indent=1)
    print(f"wrote {len(rows)} clips to {OUT}")


if __name__ == "__main__":
    main()
