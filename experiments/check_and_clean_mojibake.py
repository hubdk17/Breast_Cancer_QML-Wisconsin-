import re

files_to_check = [
    'paper/manuscript_clean_submission.md',
    'paper/response_to_reviewers_R2.md'
]

replacements = {
    'â€”': '—',
    'â€“': '–',
    'â€™': "'",
    'â€˜': "'",
    'â€œ': '"',
    'â€\x9d': '"',
    'â€': '"',
    'Ã—': '×',
    'Ã©': 'é',
    'Ã ': 'à',
    'Ã¨': 'è',
    'Ã¢': 'â',
    'Ã¯': 'ï',
    'Ã§': 'ç',
    'Ã´': 'ô',
    'Ã»': 'û',
    'Â±': '±',
    'Â²': '²',
    'Â³': '³',
    'Âµ': 'µ',
    'â‰¤': '≤',
    'â‰¥': '≥',
    'â‰': '≠',
    'â†’': '→',
    'â†': '←',
    'âˆ’': '−',
    'âˆ': '√',
    'Ï†': 'φ',
    'Ï€': 'π',
    'Î¼': 'μ',
    'Î·': 'η',
    'Î»': 'λ',
    'Î²': 'β',
    'Î¸': 'θ',
    'Ï\x81': 'ρ',
    'âŠ—': '⊗',
    'âŸ¨': '⟨',
    'âŸ©': '⟩',
    'â€¢': '•',
    'â–¡': '□',
    'â–': '■'
}

for fname in files_to_check:
    with open(fname, 'r', encoding='utf-8') as f:
        content = f.read()
    
    initial_content = content
    count = 0
    for bad, good in replacements.items():
        if bad in content:
            matches = content.count(bad)
            content = content.replace(bad, good)
            print(f"[{fname}] Replaced {matches} occurrences of {repr(bad)} with {repr(good)}")
            count += matches
            
    if count > 0:
        with open(fname, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"[{fname}] Successfully cleaned {count} mojibake characters.")
    else:
        print(f"[{fname}] Clean: no mojibake found.")
