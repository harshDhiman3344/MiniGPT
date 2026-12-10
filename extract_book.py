
import fitz
from pathlib import Path

PDF_PATH = Path("data/raw/phm.pdf")
OUTPUT_PATH = Path("data/processed/book.txt")

# Create output directory if needed
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Open PDF
document = fitz.open(PDF_PATH)

all_text = []

print("Extracting book text...\n")

for page_number, page in enumerate(document, start=1):
    page_text = page.get_text("text")

    if page_text.strip():
        all_text.append(page_text)

    if page_number % 50 == 0:
        print(f"Processed {page_number} pages")

# Combine all pages
book_text = "\n".join(all_text)

# Save extracted text
OUTPUT_PATH.write_text(book_text, encoding="utf-8")

print("\nExtraction complete!")
print("Pages:", len(document))
print("Characters:", len(book_text))
print("Words:", len(book_text.split()))
print("Output:", OUTPUT_PATH)
