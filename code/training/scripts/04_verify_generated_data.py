from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_output_dirs, load_config, resolve_path
from src.manifest import read_manifest
from src.transforms import REPRESENTATIONS, representation_directory


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify generated skeleton images")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--contact-sheet-per-class", type=int, default=2)
    parser.add_argument("--representation", choices=REPRESENTATIONS, default="xyz")
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_output_dirs(config)
    manifest_dir = resolve_path(config, "manifest_dir")
    generated_dir = representation_directory(
        resolve_path(config, "generated_dir"), args.representation)
    report_dir = resolve_path(config, "report_dir")
    expected_size = (int(config["image"]["output_size"]),) * 2
    problems, stats, examples = [], Counter(), {}

    for split in ("train", "validation", "test"):
        for row in read_manifest(manifest_dir / f"{split}.csv"):
            path = generated_dir / split / row["camera"] / f"{row['sample_id']}.png"
            try:
                with Image.open(path) as image:
                    image.load()
                    if image.size != expected_size or image.mode != "RGB":
                        problems.append({"path": str(path), "problem":
                                         f"{image.size}/{image.mode}"})
                    if np.asarray(image).std() < 1.0:
                        problems.append({"path": str(path), "problem": "near-constant"})
                    class_id = row["class_id"]
                    if len(examples.setdefault(class_id, [])) < args.contact_sheet_per_class:
                        examples[class_id].append((image.copy(), row["sample_id"]))
                stats[split] += 1
            except Exception as error:
                problems.append({"path": str(path), "problem": str(error)})

    cells = [(class_id, item) for class_id in sorted(examples, key=int)
             for item in examples[class_id]]
    if cells:
        thumb = 128
        columns = 8
        rows_count = (len(cells) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * thumb, rows_count * (thumb + 20)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, (class_id, (image, identifier)) in enumerate(cells):
            x, y = index % columns * thumb, index // columns * (thumb + 20)
            sheet.paste(image.resize((thumb, thumb)), (x, y))
            draw.text((x + 2, y + thumb + 2), f"A{int(class_id):02d}", fill="black")
        sheet.save(report_dir / "figures" /
                   f"skeleton_image_contact_sheet_{args.representation}.jpg")

    result = {"verified": dict(stats), "problem_count": len(problems),
              "problems": problems}
    result["representation"] = args.representation
    (report_dir / f"generated_verification_{args.representation}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"verified": dict(stats), "problem_count": len(problems)}, indent=2))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
