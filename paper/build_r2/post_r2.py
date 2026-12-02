# -*- coding: utf-8 -*-
"""Post-process the built document: add line numbers, normalize run properties,
and (marked mode) highlight in yellow all text that differs from the R1 submission."""
import re, sys, shutil, os, difflib, html

mode = sys.argv[1]            # clean | marked
SRC = '/home/claude/build/r2/unpacked'
DST = f'/home/claude/build/r2/out_{mode}'
if os.path.exists(DST): shutil.rmtree(DST)
shutil.copytree(SRC, DST)
path = DST + '/word/document.xml'
x = open(path, encoding='utf8').read()

# line numbers, restarting on each page
x = re.sub(r'<w:lnNumType[^>]*/>', '', x)

ORDER = ['rStyle','rFonts','b','bCs','i','iCs','caps','smallCaps','strike','dstrike','outline','shadow','emboss','imprint',
         'noProof','snapToGrid','vanish','webHidden','color','spacing','w','kern','position','sz','szCs','highlight','u',
         'effect','bdr','shd','fitText','vertAlign','rtl','cs','em','lang','eastAsianLayout','specVanish','oMath']
def norm_rpr(inner, hl=False):
    els = re.findall(r'<w:([A-Za-z]+)\b[^>]*/>|<w:([A-Za-z]+)\b[^>]*>.*?</w:\2>', inner, flags=re.S)
    parts = re.findall(r'(<w:([A-Za-z]+)\b[^>]*/>|<w:([A-Za-z]+)\b[^>]*>.*?</w:\3>)', inner, flags=re.S)
    items = [(p[1] or p[2], p[0]) for p in parts]
    if hl and not any(n == 'highlight' for n, _ in items):
        items.append(('highlight', '<w:highlight w:val="yellow"/>'))
    items.sort(key=lambda t: ORDER.index(t[0]) if t[0] in ORDER else len(ORDER))
    return ''.join(e for _, e in items)

# original paragraph texts
orig = open('/home/claude/build/r2/r1final/word/document.xml', encoding='utf8').read()
def ptext(p): return html.unescape(''.join(re.findall(r'<w:t(?: [^>]*)?>([^<]*)</w:t>', p)))
otexts = [t for t in (ptext(p) for p in re.findall(r'<w:p[ >].*?</w:p>', orig, flags=re.S)) if t.strip()]
oset = set(otexts)

def best_match(t):
    if t in oset: return t, 1.0
    best, br = None, 0.0
    for o in otexts:
        sm = difflib.SequenceMatcher(None, t, o, autojunk=False)
        if sm.real_quick_ratio() <= br or sm.quick_ratio() <= br: continue
        r = sm.ratio()
        if r > br: best, br = o, r
    return best, br

def mask_for(t):
    o, r = best_match(t)
    if r >= 0.995: return [False] * len(t)
    if r < 0.5 or o is None: return [True] * len(t)
    tt = re.findall(r'\S+|\s+', t); ot = re.findall(r'\S+|\s+', o)
    m = []; sm = difflib.SequenceMatcher(None, ot, tt, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        for tok in tt[j1:j2]:
            m += [tag != 'equal' and not tok.isspace()] * len(tok)
    return m

run_re = re.compile(r'<w:r>(?:<w:rPr>(.*?)</w:rPr>)?<w:t(?: xml:space="preserve")?>([^<]*)</w:t></w:r>', flags=re.S)

def process_para(p, force=False, plain=False):
    runs = list(run_re.finditer(p))
    if not runs:
        return p
    if mode == 'clean' or plain:
        return run_re.sub(lambda m: f'<w:r><w:rPr>{norm_rpr(m.group(1) or "")}</w:rPr><w:t xml:space="preserve">{m.group(2)}</w:t></w:r>', p)
    full = ''.join(html.unescape(m.group(2)) for m in runs)
    if not full.strip():
        return p
    mask = [True]*len(full) if force else mask_for(full)
    out, pos, k = [], 0, 0
    for m in runs:
        out.append(p[pos:m.start()]); pos = m.end()
        txt = html.unescape(m.group(2)); rpr = m.group(1) or ''
        seg_start = 0
        for i in range(1, len(txt) + 1):
            if i == len(txt) or mask[k + i] != mask[k + seg_start]:
                seg = txt[seg_start:i]; hl = mask[k + seg_start]
                out.append(f'<w:r><w:rPr>{norm_rpr(rpr, hl)}</w:rPr><w:t xml:space="preserve">{html.escape(seg, quote=False)}</w:t></w:r>')
                seg_start = i
        k += len(txt)
    out.append(p[pos:])
    return ''.join(out)

body_start = x.index('<w:body>'); body_end = x.index('<w:sectPr', body_start)
body = x[body_start:body_end]
HEAD = ('w:before="300" w:after="150"', 'w:before="220" w:after="120"')
NOTE = ('<w:p><w:pPr><w:spacing w:after="200"/><w:jc w:val="both"/></w:pPr><w:r><w:rPr><w:i/><w:iCs/><w:highlight w:val="yellow"/></w:rPr>'
        '<w:t xml:space="preserve">[Revision note: Sections 3, 4 and 5, including all of their tables and figures, were rewritten in full in this revision. '
        'Only their headings are highlighted.]</w:t></w:r></w:p>')
out = []; state = 'normal'; last = 0
for m in re.finditer(r'<w:tbl>.*?</w:tbl>|<w:p[ >].*?</w:p>', body, flags=re.S):
    out.append(body[last:m.start()]); last = m.end()
    blk = m.group(0); txt = ptext(blk).strip()
    if state == 'rewritten' and txt.startswith('Artificial Intelligence (AI) Use'): state = 'after'
    if blk.startswith('<w:tbl>'):
        if state == 'rewritten' and mode == 'marked':
            out.append(re.sub(r'<w:p[ >].*?</w:p>', lambda mm: process_para(mm.group(0), force=False, plain=True), blk, flags=re.S))
        else:
            out.append(re.sub(r'<w:p[ >].*?</w:p>', lambda mm: process_para(mm.group(0), force=(ptext(mm.group(0)).strip() not in oset), plain=(ptext(mm.group(0)).strip() in oset)), blk, flags=re.S))
        continue
    if state == 'rewritten':
        is_head = any(h in blk for h in HEAD)
        out.append(process_para(blk, force=is_head, plain=not is_head))
        if txt == '3. Results': out.append(NOTE)
    else:
        out.append(process_para(blk))
out.append(body[last:]); body = ''.join(out)
x = x[:body_start] + body + x[body_end:]
open(path, 'w', encoding='utf8').write(x)
print(mode, 'done')
