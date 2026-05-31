from __future__ import annotations

import json
from pathlib import Path


def is_heading(block: dict[str, object]) -> bool:
    if block.get("type") != "paragraph":
        return False
    text = str(block.get("text", ""))
    style = str(block.get("style", ""))
    return style in {"1", "2", "3"} or text.startswith(
        ("第", "参考文献", "致谢", "附录")
    )


def main() -> None:
    source = Path(__file__).with_name("source_structure.json")
    document = json.loads(source.read_text(encoding="utf-8"))

    print("=== HEADINGS ===")
    for block in document["blocks"]:
        if is_heading(block):
            print(f"{block['index']:04d} {block.get('style', '')}: {block.get('text', '')}")

    print("\n=== TABLES ===")
    for block in document["blocks"]:
        if block["type"] != "table":
            continue
        print(f"TABLE {block['index']}")
        for row in block["rows"]:
            print(" | ".join(row))
        print()

    print("=== MEDIA ===")
    for media in document["media"]:
        print(media)


if __name__ == "__main__":
    main()
