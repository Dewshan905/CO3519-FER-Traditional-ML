import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "reports"
OUTPUT.mkdir(parents=True, exist_ok=True)


def audit_dataset(name: str) -> dict:
    base = ROOT / "datasets" / name
    files = sorted(
        p for p in base.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    )
    result = {
        "name": name,
        "total_images": len(files),
        "split_counts": dict(Counter(p.relative_to(base).parts[0] for p in files)),
        "class_counts": dict(Counter(p.relative_to(base).parts[1].lower() for p in files)),
        "dimensions": Counter(),
        "corrupted": [],
        "duplicates": [],
    }
    hashes = {}
    for path in files:
        try:
            with Image.open(path) as image:
                key = (image.size[0], image.size[1], image.mode)
                result["dimensions"][key] += 1
                image.verify()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in hashes:
                result["duplicates"].append({
                    "first": str(hashes[digest]),
                    "duplicate": str(path),
                })
            else:
                hashes[digest] = str(path)
        except Exception as exc:
            result["corrupted"].append({"path": str(path), "error": str(exc)})
    result["dimensions"] = {f"{key[0]}x{key[1]} {key[2]}": count for key, count in result["dimensions"].items()}

    subjects = {}
    if name.upper() == "JAFFE":
        subjects = {"train": set(), "test": set()}
        for path in files:
            split = path.relative_to(base).parts[0]
            subject = path.name.split(".", 1)[0][:2]
            subjects[split].add(subject)
        result["subject_overlap"] = sorted(subjects["train"] & subjects["test"])
        result["train_subjects"] = sorted(subjects["train"])
        result["test_subjects"] = sorted(subjects["test"])
    else:
        names_by_split = defaultdict(set)
        for path in files:
            names_by_split[path.relative_to(base).parts[0]].add(path.name)
        result["filename_overlap_across_split"] = sorted(names_by_split["train"] & names_by_split["test"])
        result["subject_information_available"] = False
    return result


def main() -> None:
    audit = {name: audit_dataset(name) for name in ("CK", "JAFFE")}
    audit["MMI"] = {"status": "NOT AVAILABLE LOCALLY", "permitted_alternative": True}
    with (OUTPUT / "dataset_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)

    lines = ["# Dataset Audit", ""]
    for name, item in audit.items():
        lines.extend([f"## {name}", "", f"- Status: {item.get('status', 'Audited locally')}",
                      f"- Total images: {item.get('total_images', 'Not applicable')}"])
        if "split_counts" in item:
            lines.append(f"- Split counts: {item['split_counts']}")
            lines.append(f"- Class counts: {item['class_counts']}")
            lines.append(f"- Dimensions: {item['dimensions']}")
            lines.append(f"- Corrupted images: {len(item['corrupted'])}")
            lines.append(f"- Duplicate images: {len(item['duplicates'])}")
            if "subject_overlap" in item:
                lines.append(f"- Subject overlap: {item['subject_overlap'] or 'None detected'}")
                lines.append(f"- Train subjects: {item['train_subjects']}")
                lines.append(f"- Test subjects: {item['test_subjects']}")
            else:
                lines.append("- Subject identifiers: unavailable in the local CK folder")
                lines.append(f"- Filename overlap across split: {item['filename_overlap_across_split'] or 'None'}")
        lines.append("")
    (OUTPUT / "dataset_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
