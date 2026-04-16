import os

    
# Get the directory of the current script
file_dir = os.path.dirname(os.path.abspath(__file__))
source = os.path.join(file_dir, "VR_Lectures", "Lecture_1+2.pdf")  # ملفك هنا
from docling_hierarchical_pdf.converter import PDFHierarchicalConverter
import json

# 1. Initialize the specific Hierarchical Converter
converter = PDFHierarchicalConverter()

# 2. Convert your PDF
# This library handles the heavy lifting of figuring out the tree structure
input_pdf = source
hierarchical_doc = converter.convert(input_pdf)

# 3. Access the structured tree
# You can export it to a nested dictionary/JSON immediately
structure = hierarchical_doc.to_dict()

# Example: Print the first main heading and its children
if structure['children']:
    first_section = structure['children'][0]
    print(f"Main Section: {first_section['text']}")
    print(f"Has {len(first_section['children'])} sub-sections.")

# 4. Save to JSON for your AI Agent to read
with open("document_hierarchy.json", "w", encoding="utf-8") as f:
    json.dump(structure, f, indent=4, ensure_ascii=False)
# converter = DocumentConverter()
# result = converter.convert(source)

# # تصدير النتيجة بصيغة Markdown
# import json

# output_json = os.path.join(file_dir, "output.json")
# with open(output_json, "w", encoding="utf-8") as f:
#     JSON(json.dump(result.document.export_to_dict(), f, indent=4, ensure_ascii=False))

# output_md = os.path.join(file_dir, "output.md")
# with open(output_md, "w", encoding="utf-8") as f:
#     f.write(result.document.export_to_markdown())

# output_file = os.path.join(file_dir, "output.txt")
# with open(output_file, "w", encoding="utf-8") as f:
#     f.write(result.document.export_to_markdown())
