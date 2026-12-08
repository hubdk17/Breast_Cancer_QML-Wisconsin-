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
import os
orig = open(os.environ.get('ORIG', '/home/claude/build/r2/r1final/word/document.xml'), encoding='utf8').read()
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
NOTE = ('<w:p><w:pPr><w:spacing w:after="160"/><w:jc w:val="both"/></w:pPr><w:r><w:rPr><w:i/><w:iCs/><w:highlight w:val="yellow"/></w:rPr>'
        '<w:t xml:space="preserve">[This section has been edited substantially.]</w:t></w:r></w:p>')
THRESH = float(os.environ.get('THRESH', '0.55'))
blocks = list(re.finditer(r'<w:tbl>.*?</w:tbl>|<w:p[ >].*?</w:p>', body, flags=re.S))
def is_heading(b): return (not b.startswith('<w:tbl>')) and any(h in b for h in HEAD)
# pass 1: fraction of changed text per section (stop at back matter)
sec_of = []; cur = None; stats = {}; stop = False
for m in blocks:
    b = m.group(0); t = ptext(b).strip()
    if t.startswith('Artificial Intelligence (AI) Use'): stop = True
    if stop: sec_of.append(None); continue
    if is_heading(b): cur = t; stats.setdefault(cur, [0, 0]); sec_of.append(('H', cur)); continue
    sec_of.append(('B', cur))
    if cur is None or mode != 'marked': continue
    paras = re.findall(r'<w:p[ >].*?</w:p>', b, flags=re.S) if b.startswith('<w:tbl>') else [b]
    for pp in paras:
        tt = ptext(pp)
        if not tt.strip(): continue
        mk = [True]*len(tt) if (b.startswith('<w:tbl>') and tt.strip() not in oset) else ([False]*len(tt) if b.startswith('<w:tbl>') else mask_for(tt))
        stats[cur][0] += sum(mk); stats[cur][1] += len(tt)
subst = {k for k, (h, n) in stats.items() if n > 0 and h / n >= THRESH and k != '2. Materials and methods'}
if mode == 'marked':
    open('/home/claude/build/r2/substantial_sections.txt', 'w').write('\n'.join(k for k in stats if k in subst))
out = []; last = 0
for m, so in zip(blocks, sec_of):
    out.append(body[last:m.start()]); last = m.end()
    b = m.group(0)
    if mode == 'marked' and so and so[1] in subst:
        if so[0] == 'H':
            out.append(process_para(b, plain=True)); out.append(NOTE)
        elif b.startswith('<w:tbl>'):
            out.append(re.sub(r'<w:p[ >].*?</w:p>', lambda mm: process_para(mm.group(0), plain=True), b, flags=re.S))
        else:
            out.append(process_para(b, plain=True))
        continue
    if b.startswith('<w:tbl>'):
        out.append(re.sub(r'<w:p[ >].*?</w:p>', lambda mm: process_para(mm.group(0), force=(ptext(mm.group(0)).strip() not in oset), plain=(ptext(mm.group(0)).strip() in oset)), b, flags=re.S))
    else:
        out.append(process_para(b))
out.append(body[last:]); body = ''.join(out)
x = x[:body_start] + body + x[body_end:]
open(path, 'w', encoding='utf8').write(x)
print(mode, 'done')
