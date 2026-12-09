
import sys
import json
import xml.etree.ElementTree as ET
from pathlib import Path

# Add project root to Python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from cleaning.clean_text import clean_records


# Project paths
ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "raw_docs" / "regulation_e.xml"
OUTPUT_FILE = ROOT / "output" / "regulation_e_records.json"

DOCUMENT_ID = "regulation_e_2026"
DOCUMENT_TITLE = "PART 1005—ELECTRONIC FUND TRANSFERS (REGULATION E)"


def get_text(element):
    """Extract all text contained in an XML element."""
    return " ".join(
        text.strip()
        for text in element.itertext()
        if text and text.strip()
    )


def parse_regulation():

    root = ET.parse(INPUT_FILE).getroot()
    part = root.find("PART")

    if part is None:
        raise ValueError("PART element not found in XML.")

    # Extract the official part title
    title_element = part.find("HD")
    document_title = (
        get_text(title_element)
        if title_element is not None
        else DOCUMENT_TITLE
    )

    parsed_records = []

    # Process each subpart
    for subpart in part.findall("SUBPART"):

        subpart_heading = ""

        heading_element = subpart.find("HD")
        if heading_element is not None:
            subpart_heading = get_text(heading_element)

        # Process each regulatory section
        for section_element in subpart.findall("SECTION"):

            section_number_element = section_element.find("SECTNO")
            subject_element = section_element.find("SUBJECT")

            section_number = (
                get_text(section_number_element)
                if section_number_element is not None
                else ""
            )

            section_heading = (
                get_text(subject_element)
                if subject_element is not None
                else ""
            )

            section_name = f"{section_number} {section_heading}".strip()

            # Extract paragraphs
            for paragraph_element in section_element.findall("P"):

                paragraph_content = get_text(paragraph_element)

                if not paragraph_content:
                    continue

                parsed_records.append({
                    "document_id": DOCUMENT_ID,
                    "document_title": document_title,
                    "section": section_name,
                    "subsection": None,
                    "sub_subsection": None,
                    "content": paragraph_content,
                    "subpart": subpart_heading
                })

    # Reuse existing cleaning logic
    cleaned_data = clean_records(parsed_records)

    # Save to a separate output file
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(cleaned_data, file, indent=4, ensure_ascii=False)

    print("XML parsing completed!")
    print("Parsed records:", len(parsed_records))
    print("Cleaned records:", len(cleaned_data))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    parse_regulation()
