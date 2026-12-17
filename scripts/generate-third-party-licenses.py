#!/usr/bin/env python3
"""Generate THIRD-PARTY-LICENSES.txt from `cargo metadata`.

Enumerates every non-root package in the dependency graph (deterministically
sorted by name, then version) and writes package name, version, SPDX license
expression, authors, and repository URL to THIRD-PARTY-LICENSES.txt at the
repository root.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "THIRD-PARTY-LICENSES.txt"

HEADER = """\
THIRD-PARTY LICENSES
====================

Castor bundles or links against the third-party crates enumerated below.
Full license texts for the standard permissive licenses referenced here are
available from their respective projects or at https://spdx.org/licenses/:

  - MIT:                       https://opensource.org/licenses/MIT
  - Apache-2.0:                https://apache.org/licenses/LICENSE-2.0
  - BSD-3-Clause:              https://opensource.org/licenses/BSD-3-Clause
  - ISC:                       https://opensource.org/licenses/ISC
  - Zlib:                      https://opensource.org/licenses/Zlib
  - Unicode-3.0:               https://opensource.org/licenses/Unicode-3.0
  - CDLA-Permissive-2.0:       https://opendatacommons.org/licenses/cddl/1-0/
  - CC0-1.0:                   https://creativecommons.org/publicdomain/zero/1.0/
  - Unlicense:                 https://unlicense.org/

Where a crate declares multiple licenses ("A OR B"), the SPDX expression is
reproduced verbatim. Where a crate declares no machine-readable license, it
is marked "N/A (see crate repository)".
"""


def main() -> None:
    meta = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--format-version", "1"],
            cwd=ROOT,
        )
    )
    root_id = meta["resolve"]["root"]
    root_name = next(p["name"] for p in meta["packages"] if p["id"] == root_id)
    # Keep only packages present in the resolved dependency graph.
    resolved: set[tuple[str, str]] = set()
    by_id = {p["id"]: p for p in meta["packages"]}

    for node in meta.get("resolve", {}).get("nodes", []):
        pkg = by_id.get(node["id"])
        if pkg is not None:
            resolved.add((pkg["name"], pkg["version"]))

    packages = [
        p
        for p in meta["packages"]
        if (p["name"], p["version"]) in resolved and p["name"] != root_name
    ]
    packages.sort(key=lambda p: (p["name"], p["version"]))

    lines = [HEADER, ""]
    for p in packages:
        license_expr = p.get("license") or "N/A (see crate repository)"
        authors = ", ".join(p.get("authors") or []) or "N/A"
        repository = p.get("repository") or "N/A"
        lines.append(f"{p['name']} {p['version']}")
        lines.append(f"  License:  {license_expr}")
        lines.append(f"  Authors:  {authors}")
        lines.append(f"  Source:   {repository}")
        lines.append("")

    OUTPUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote {OUTPUT} ({len(packages)} packages)")


if __name__ == "__main__":
    main()