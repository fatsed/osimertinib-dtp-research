"""Inventory installed distribution metadata without copying third-party license text.

This is not a legal conclusion, vulnerability audit, or OS dependency inventory.
"""
import argparse
from importlib.metadata import distributions
import json
from pathlib import Path
import platform


def inventory():
    packages = []
    for dist in distributions():
        m = dist.metadata
        name = m.get("Name")
        if not name:
            continue
        # Legacy License fields can contain the entire text; retain presence and
        # short identifier-like values only, not a verbatim license document.
        legacy = m.get("License") or ""
        license_id = legacy.strip() if len(legacy.strip()) <= 160 and "\n" not in legacy.strip() else None
        classifiers = [x for x in (m.get_all("Classifier") or []) if x.startswith("License ::")]
        expressions = m.get_all("License-Expression") or []
        declared_files = m.get_all("License-File") or []
        packages.append({
            "name": name, "version": dist.version,
            "requires_python": m.get("Requires-Python"),
            "requires_dist": m.get_all("Requires-Dist") or [],
            "license_expression": expressions,
            "legacy_license_short_field": license_id,
            "legacy_license_present": bool(legacy.strip()),
            "license_classifiers": classifiers,
            "declared_license_files": declared_files,
            "manual_review_required": True,
        })
    packages.sort(key=lambda row: row["name"].lower())
    return {"status": "metadata_inventory_only", "python": platform.python_version(),
            "platform": platform.system(), "machine": platform.machine(),
            "distribution_count": len(packages), "distributions": packages,
            "limitations": ["Metadata may be incomplete or incorrect.",
                            "No legal compatibility or redistribution determination.",
                            "No OS, font, BLAS, build isolation or vulnerability inventory."]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(inventory(), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
