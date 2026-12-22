"""Pack an audit into one small review copy, validating all passes and scores."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def source_files(root):
    return sorted(
        f
        for pat in ("forge/*.py", "native/*.cpp", "native/*.h", "config/*.json")
        for f in root.glob(pat)
    )


def fingerprint(root):
    sha = hashlib.sha256()
    for path in source_files(root):
        sha.update(path.read_bytes())
    return sha.hexdigest()


def pack(root, path):
    report = json.loads((root / "score.json").read_text())
    panels = []
    for key, size in (("body", (280, 544)), ("face", (444, 444))):
        folder = root / key
        sub = json.loads((folder / "score.json").read_text())
        if sub != report[key]:
            raise ValueError(f"Inconsistent report in {folder}")
        for name in ("front", "side", "back"):
            for channel in ("Beauty", "InkLineOnly", "Normal", "SilhouetteDiff"):
                png = folder / f"{name}_{channel}.png"
                with Image.open(png) as frame:
                    if frame.size != size:
                        raise ValueError(f"Wrong size in {png}")
                    frame.verify()
        with Image.open(folder / "sheet.png") as page:
            page.thumbnail((1600, 1000), Image.Resampling.LANCZOS)
            panels.append(page.convert("RGB"))
    for metric in ("score", "strict"):
        views = [
            report[k]["views"][v][metric]
            for k in ("body", "face")
            for v in ("front", "side", "back")
        ]
        if not math.isclose(report[metric], sum(views) / 6, abs_tol=1.0e-10):
            raise ValueError(f"Inconsistent {metric} in {root}")
    sheet = Image.new(
        "RGB", (sum(i.width for i in panels) + 4, max(i.height for i in panels)), "#2b201e"
    )
    sheet.paste(panels[0])
    sheet.paste(panels[1], (panels[0].width + 4, 0))
    path.parent.mkdir(exist_ok=True, parents=True)
    sheet.save(path, quality=83, method=3)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="completed score directory")
    p.add_argument("--out", type=Path, required=True, help="path to the WebP review copy")
    p.add_argument(
        "--source", type=Path, help="directory of the exact code used (writes companion JSON)"
    )
    args = p.parse_args()
    if args.out.suffix != ".webp":
        p.error("Choose a .webp destination")
    report = pack(args.run, args.out)
    if args.source:
        if not (args.source / "forge").is_dir():
            raise ValueError("Expected source directory")
        data = {"source": fingerprint(args.source), **report}
        args.out.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({"score": report["score"], "review": str(args.out)}))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
