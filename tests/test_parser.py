import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.parser import parse_resume

result = parse_resume("data/raw/Aryan_Sinha.pdf")

print("=== PARSER TEST ===")
print(f"File: {result['file_name']}")
print(f"Word count: {result['word_count']}")
print(f"Char count: {result['char_count']}")
print(f"\n--- First 500 characters of extracted text ---")
print(result['raw_text'][:500])