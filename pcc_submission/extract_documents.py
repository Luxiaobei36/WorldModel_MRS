from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import fitz
from PIL import Image


NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
}
REL_NS = {"rel": "http://schemas.openxmlformats.org/package/2006/relationships"}


def qname(prefix: str, name: str) -> str:
    return f"{{{NS[prefix]}}}{name}"


def node_text(node: ET.Element) -> str:
    parts: list[str] = []
    for item in node.iter():
        if item.tag == qname("w", "t"):
            parts.append(item.text or "")
        elif item.tag == qname("w", "tab"):
            parts.append("\t")
        elif item.tag == qname("w", "br"):
            parts.append("\n")
    return "".join(parts).strip()


def paragraph_images(node: ET.Element, rels: dict[str, str]) -> list[str]:
    images: list[str] = []
    for blip in node.findall(".//a:blip", NS):
        relation_id = blip.get(qname("r", "embed"))
        if relation_id and relation_id in rels:
            images.append(Path(rels[relation_id]).name)
    return images


def paragraph_style(node: ET.Element) -> str:
    style = node.find("./w:pPr/w:pStyle", NS)
    return style.get(qname("w", "val"), "") if style is not None else ""


def table_data(table: ET.Element) -> list[list[str]]:
    rows: list[list[str]] = []
    for row in table.findall("./w:tr", NS):
        rows.append([node_text(cell) for cell in row.findall("./w:tc", NS)])
    return rows


def extract_docx(source: Path, output: Path) -> dict[str, object]:
    media_output = output / "assets" / "source_media"
    media_output.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(source) as package:
        document = ET.fromstring(package.read("word/document.xml"))
        relations = ET.fromstring(package.read("word/_rels/document.xml.rels"))
        rels = {
            relation.get("Id", ""): relation.get("Target", "")
            for relation in relations.findall("./rel:Relationship", REL_NS)
        }

        media_info: list[dict[str, object]] = []
        for entry in package.namelist():
            if not entry.startswith("word/media/"):
                continue
            target = media_output / Path(entry).name
            with package.open(entry) as source_file, target.open("wb") as target_file:
                shutil.copyfileobj(source_file, target_file)
            details: dict[str, object] = {
                "name": target.name,
                "bytes": target.stat().st_size,
            }
            try:
                with Image.open(target) as image:
                    details["size"] = list(image.size)
                    details["format"] = image.format
            except Exception:
                details["format"] = "unknown"
            media_info.append(details)

    body = document.find("./w:body", NS)
    if body is None:
        raise RuntimeError("DOCX document body was not found")

    blocks: list[dict[str, object]] = []
    for index, child in enumerate(body):
        if child.tag == qname("w", "p"):
            blocks.append(
                {
                    "index": index,
                    "type": "paragraph",
                    "style": paragraph_style(child),
                    "text": node_text(child),
                    "images": paragraph_images(child, rels),
                }
            )
        elif child.tag == qname("w", "tbl"):
            blocks.append(
                {
                    "index": index,
                    "type": "table",
                    "rows": table_data(child),
                }
            )

    payload = {"blocks": blocks, "media": media_info}
    (output / "source_structure.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines: list[str] = []
    for block in blocks:
        if block["type"] == "paragraph":
            text = str(block["text"])
            images = ", ".join(str(item) for item in block["images"])
            lines.append(
                f"[P {block['index']:04d}] style={block['style']!s} images={images}\n{text}"
            )
        else:
            lines.append(f"[TABLE {block['index']:04d}]")
            for row in block["rows"]:
                lines.append(" | ".join(str(cell) for cell in row))
    (output / "source_text.txt").write_text("\n\n".join(lines), encoding="utf-8")
    return payload


def extract_pdf(source: Path, output: Path) -> dict[str, object]:
    document = fitz.open(source)
    pages: list[dict[str, object]] = []
    text_pages: list[str] = []
    for index, page in enumerate(document):
        text = page.get_text("text")
        text_pages.append(f"===== PAGE {index + 1} =====\n{text}")
        pages.append(
            {
                "page": index + 1,
                "width": round(page.rect.width, 2),
                "height": round(page.rect.height, 2),
                "text_chars": len(text),
                "images": len(page.get_images(full=True)),
            }
        )
    payload = {"pages": pages, "page_count": len(pages), "metadata": document.metadata}
    (output / "pcc_reference_structure.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "pcc_reference_text.txt").write_text(
        "\n\n".join(text_pages), encoding="utf-8"
    )
    return payload


def main() -> None:
    output = Path(__file__).resolve().parent
    docx_source = Path(r"C:\Users\lenovo\Desktop\1(1).docx")
    pdf_source = Path(r"C:\Users\lenovo\Desktop\PCC2025初稿(3)(3).pdf")
    source = extract_docx(docx_source, output)
    reference = extract_pdf(pdf_source, output)
    print(
        json.dumps(
            {
                "source_blocks": len(source["blocks"]),
                "source_media": len(source["media"]),
                "reference_pages": reference["page_count"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
