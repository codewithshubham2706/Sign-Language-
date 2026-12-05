import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def fail(message):
    print(f"FAIL: {message}")
    return False


def main():
    ok = True
    required_files = [
        "README.md",
        "requirements.txt",
        "Signlangtranslator.ipynb",
        "realtime_image_collection.ipynb",
        "annotations/label_map.pbtxt",
        "annotations/train.record",
        "annotations/test.record",
        "my_ssd_mobnet/pipeline.config",
        "my_ssd_mobnet/tfjsexport/model.json",
    ]

    for relative_path in required_files:
        path = ROOT / relative_path
        if not path.is_file():
            ok &= fail(f"Missing required file: {relative_path}")

    for relative_path in ("Signlangtranslator.ipynb", "realtime_image_collection.ipynb"):
        path = ROOT / relative_path
        if path.is_file():
            try:
                json.loads(path.read_text(encoding="utf-8-sig"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                ok &= fail(f"Invalid notebook JSON ({relative_path}): {exc}")

    tfjs_model = ROOT / "my_ssd_mobnet/tfjsexport/model.json"
    if tfjs_model.is_file():
        try:
            model = json.loads(tfjs_model.read_text(encoding="utf-8"))
            weight_paths = model.get("weightsManifest", [])
            if not weight_paths:
                ok &= fail("TensorFlow.js model has no weightsManifest")
            else:
                for group in weight_paths:
                    for relative_path in group.get("paths", []):
                        if not (tfjs_model.parent / relative_path).is_file():
                            ok &= fail(
                                f"Missing TensorFlow.js weight: {relative_path}"
                            )
            if model.get("format") != "graph-model":
                ok &= fail("TensorFlow.js model is not a graph-model")
        except json.JSONDecodeError as exc:
            ok &= fail(f"Invalid TensorFlow.js model.json: {exc}")

    label_map = ROOT / "annotations/label_map.pbtxt"
    if label_map.is_file():
        text = label_map.read_text(encoding="utf-8")
        names = re.findall(r"name\s*:\s*['\"]([^'\"]+)['\"]", text)
        expected = {"hello", "thanks", "yes", "no", "iloveyou", "please"}
        if set(names) != expected:
            ok &= fail(f"Unexpected label map names: {names}")

    test_dir = ROOT / "test"
    xml_count = 0
    if test_dir.is_dir():
        for xml_path in test_dir.glob("*.xml"):
            xml_count += 1
            try:
                root = ET.parse(xml_path).getroot()
            except ET.ParseError as exc:
                ok &= fail(f"Invalid XML ({xml_path.name}): {exc}")
                continue

            filename = root.findtext("filename")
            if not filename:
                ok &= fail(f"Missing filename in XML: {xml_path.name}")
                continue
            if not (test_dir / filename).is_file():
                ok &= fail(f"Missing image for XML annotation: {filename}")

        jpg_count = len(list(test_dir.glob("*.jpg")))
        if jpg_count != xml_count:
            ok &= fail(
                f"Test image/XML count mismatch: {jpg_count} JPG, {xml_count} XML"
            )

    if ok:
        print(
            "PASS: Project structure, notebooks, label map, TFJS weights, "
            f"and {xml_count} annotations validated."
        )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
