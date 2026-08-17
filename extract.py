from pypdf import PdfReader

pdf_path="data/documents/Business-Conduct-Policy.pdf"

reader=PdfReader(pdf_path)
text=""
for page in reader.pages:
    text+=page.extract_text()+"\n"

print(text[:5000])