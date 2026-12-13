#!/usr/bin/env python3
"""
gen_dgi_fixture.py — Validate/regenerate src/mcp/dgi_anchors.json.

Source of truth: evals/dgi/calibration_balanced.json — the v3 individually
authored DGI calibration set (ADMIT/OVERLOADED, SHA-256-pinned prompts). The
anchor fixture is a 24-entry subset (12 ADMIT + 12 OVERLOADED) that the Rust
unit test `dgi_anchors_fixture_integrity` in src/mcp/dgi.rs checks by SHA-256.

Modes:
  --check   (default) verify the tracked fixture matches the calibration set:
            anchor membership, labels, and SHA-256 pins. Exits non-zero on drift.
  --write   regenerate src/mcp/dgi_anchors.json from the calibration set.

Run from the repo root:
  python3 scripts/gen_dgi_fixture.py --check
  python3 scripts/gen_dgi_fixture.py --write
"""

import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIBRATION = os.path.join(ROOT, "evals", "dgi", "calibration_balanced.json")
FIXTURE = os.path.join(ROOT, "src", "mcp", "dgi_anchors.json")

# Anchor ids (must exist in calibration_balanced.json), 12 ADMIT + 12 OVERLOADED.
# Spread across strata: single-file bugfixes, read-only audits, checklists,
# research slices on the ADMIT side; multi-subsystem epics, repo-wide sweeps,
# and numbered monolith checklists on the OVERLOADED side.
ANCHOR_ADMIT_IDS = [
    "cal_admit_001", "cal_admit_004", "cal_admit_005", "cal_admit_008",
    "cal_admit_012", "cal_admit_017", "cal_admit_021", "cal_admit_026",
    "cal_admit_031", "cal_admit_035", "cal_admit_040", "cal_admit_047",
]
ANCHOR_OVERLOADED_IDS = [
    "cal_over_001", "cal_over_003", "cal_over_006", "cal_over_009",
    "cal_over_011", "cal_over_017", "cal_over_021", "cal_over_025",
    "cal_over_031", "cal_over_037", "cal_over_043", "cal_over_050",
]


def sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def build_fixture(calibration: dict) -> dict:
    by_id = {e["id"]: e for e in calibration["examples"]}
    anchors = {}
    for aid in ANCHOR_ADMIT_IDS + ANCHOR_OVERLOADED_IDS:
        entry = by_id[aid]
        label = entry["label"]
        expected = "ADMIT" if aid in ANCHOR_ADMIT_IDS else "OVERLOADED"
        if label != expected:
            raise SystemExit(f"anchor {aid}: calibration label {label} != {expected}")
        digest = sha256(entry["prompt"])
        if digest != entry["sha256"]:
            raise SystemExit(f"anchor {aid}: calibration sha256 pin does not match prompt")
        anchors[aid] = {
            "label": label,
            "category": entry["category"],
            "sha256": digest,
            "prompt": entry["prompt"],
        }
    return {
        "description": (
            "DGI Gatekeeper fixture anchors: 12 ADMIT (bounded single-concern "
            "specs that must be admitted) and 12 OVERLOADED (multi-subsystem "
            "monoliths that must be rejected), each pinned by the SHA-256 of "
            "its exact prompt text. Regenerate from "
            "evals/dgi/calibration_balanced.json with "
            "scripts/gen_dgi_fixture.py."
        ),
        "anchors": anchors,
    }


def main() -> None:
    write_mode = "--write" in sys.argv[1:]
    with open(CALIBRATION, encoding="utf-8") as fh:
        calibration = json.load(fh)
    fixture = build_fixture(calibration)

    if write_mode:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(fixture, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        print(f"wrote {os.path.relpath(FIXTURE, ROOT)} "
              f"({len(fixture['anchors'])} anchors)")
        return

    # --check mode: compare against the tracked fixture.
    with open(FIXTURE, encoding="utf-8") as fh:
        tracked = json.load(fh)
    if tracked == fixture:
        print(f"OK: {os.path.relpath(FIXTURE, ROOT)} matches "
              f"{os.path.relpath(CALIBRATION, ROOT)} "
              f"({len(fixture['anchors'])} anchors, SHA-256 pinned)")
        return
    drift = []
    for aid, anchor in fixture["anchors"].items():
        old = tracked.get("anchors", {}).get(aid)
        if old is None:
            drift.append(f"{aid}: missing from fixture")
        elif old.get("sha256") != anchor["sha256"]:
            drift.append(f"{aid}: sha256 drift")
        elif old.get("label") != anchor["label"]:
            drift.append(f"{aid}: label drift")
    for aid in tracked.get("anchors", {}):
        if aid not in fixture["anchors"]:
            drift.append(f"{aid}: stale anchor no longer selected")
    raise SystemExit("fixture drift detected:\n  " + "\n  ".join(drift))


if __name__ == "__main__":
    main()