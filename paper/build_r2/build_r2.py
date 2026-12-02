# -*- coding: utf-8 -*-
import re, os, shutil, sys, struct
sys.path.insert(0, '/home/claude/build')
sys.path.insert(0, '/home/claude/build/r2')
from content_r2 import TITLE, ABSTRACT, KEYWORDS, B
FIGDIRS = ['/home/claude/breast_cancer_qml-wisconsin-/results/r2/figures/', '/home/claude/build/fig/']
def figpath(f):
    for d in FIGDIRS:
        if os.path.exists(d + f): return d + f
    raise FileNotFoundError(f)

SRC = '/home/claude/orig/unpacked'
OUT = '/home/claude/build/r2/unpacked'
if os.path.exists(OUT): shutil.rmtree(OUT)
shutil.copytree(SRC, OUT)
for f in os.listdir(OUT + '/word/media'): os.remove(OUT + '/word/media/' + f)

x = open(SRC + '/word/document.xml', encoding='utf8').read()
body_start = x.index('<w:body>') + len('<w:body>')
sect = x.index('<w:sectPr')
paras = list(re.finditer(r'<w:p[ >].*?</w:p>', x, flags=re.S))

def esc(s): return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

# ---------- inline markup ----------
def runs(text, base_rpr='', size=None, font_math=False):
    out = []
    tokens = re.split(r'(\*\*.+?\*\*|\*.+?\*|\^.+?\^|~.+?~)', text)
    for tok in tokens:
        if not tok: continue
        rpr = base_rpr
        t = tok
        if tok.startswith('**') and tok.endswith('**') and len(tok) > 4:
            t = tok[2:-2]; rpr += '<w:b/><w:bCs/>'
        elif tok.startswith('*') and tok.endswith('*') and len(tok) > 2:
            t = tok[1:-1]; rpr += '<w:i/><w:iCs/>'
        elif tok.startswith('^') and tok.endswith('^') and len(tok) > 2:
            t = tok[1:-1]; rpr += '<w:vertAlign w:val="superscript"/>'
        elif tok.startswith('~') and tok.endswith('~') and len(tok) > 2:
            t = tok[1:-1]; rpr += '<w:vertAlign w:val="subscript"/>'
        # nested italic inside sup/sub (e.g. ^*dq*^)
        sub_it = re.split(r'(\*.+?\*)', t) if not tok.startswith('*') else [t]
        for s in sub_it:
            if not s: continue
            r2 = rpr
            if s.startswith('*') and s.endswith('*') and len(s) > 2 and not tok.startswith('*'):
                s = s[1:-1]; r2 += '<w:i/><w:iCs/>'
            if size: r2 += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
            if font_math: r2 = '<w:rFonts w:ascii="Cambria Math" w:eastAsia="Cambria Math" w:hAnsi="Cambria Math" w:cs="Cambria Math"/>' + r2
            out.append(f'<w:r><w:rPr>{r2}</w:rPr><w:t xml:space="preserve">{esc(s)}</w:t></w:r>')
    return ''.join(out)

def para(ppr, content): return f'<w:p><w:pPr>{ppr}</w:pPr>{content}</w:p>'

H1 = lambda t: para('<w:keepNext/><w:spacing w:before="300" w:after="150"/>', runs(t, '<w:b/><w:bCs/>', 27))
H2 = lambda t: para('<w:keepNext/><w:spacing w:before="220" w:after="120"/>', runs(t, '<w:b/><w:bCs/>', 24))
P = lambda t: para('<w:spacing w:after="200"/><w:jc w:val="both"/>', runs(t))
LI = lambda t: para('<w:pStyle w:val="ListParagraph"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr><w:spacing w:after="120"/><w:jc w:val="both"/>', runs(t))
CAP = lambda t: para('<w:spacing w:before="100" w:after="240"/><w:jc w:val="center"/>', runs(t, '<w:i/><w:iCs/>', 20))
TCAP = lambda t: para('<w:spacing w:before="100" w:after="240"/><w:jc w:val="both"/>', runs(t, '<w:i/><w:iCs/>', 20))

def EQ(t):
    # subscript q/dq style: keep plain italics like the original
    return para('<w:spacing w:before="120" w:after="120"/><w:jc w:val="center"/>', runs(t, '<w:i/><w:iCs/>', None, True))

rels = []
img_id = [100]
def png_size(path):
    with open(path, 'rb') as f:
        f.read(16); w, h = struct.unpack('>II', f.read(8))
    return w, h

def FIG(fname, w_in, cap):
    n = len(rels) + 1
    rid = f'rIdImg{n}'
    shutil.copy(figpath(fname), f'{OUT}/word/media/image{n}.png')
    rels.append((rid, f'media/image{n}.png'))
    w, h = png_size(figpath(fname))
    cx = int(w_in * 914400); cy = int(cx * h / w)
    img_id[0] += 1
    d = (f'<w:r><w:rPr><w:noProof/></w:rPr><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
         f'<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/><wp:docPr id="{img_id[0]}" name="Picture {n}"/>'
         '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
         '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
         f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="0" name="image{n}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
         f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
         f'<pic:spPr bwMode="auto"><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
         '</a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')
    return para('<w:keepNext/><w:spacing w:before="200" w:after="60"/><w:jc w:val="center"/>', d) + CAP(cap)

def TAB(rows, widths, cap, left_cols=1):
    total = sum(widths)
    tbl = ('<w:tbl><w:tblPr><w:tblW w:w="%d" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>' % total +
           ''.join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="auto"/>' for s in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']) +
           '</w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="10" w:type="dxa"/><w:right w:w="10" w:type="dxa"/></w:tblCellMar>'
           '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr><w:tblGrid>' +
           ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths) + '</w:tblGrid>')
    for ri, row in enumerate(rows):
        hdr = ri == 0
        tr = '<w:tr><w:trPr><w:cantSplit/>' + ('<w:tblHeader/>' if hdr else '') + '</w:trPr>'
        for ci, (cell, w) in enumerate(zip(row, widths)):
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="D9D9D9"/>' if hdr else ''
            jc = '' if ci < left_cols else '<w:jc w:val="center"/>'
            keep = '<w:keepNext/>'
            tr += (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shd}<w:tcMar><w:top w:w="50" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>'
                   f'<w:bottom w:w="50" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tcMar></w:tcPr>'
                   f'<w:p><w:pPr>{keep}<w:spacing w:after="0"/>{jc}</w:pPr>{runs(cell, "<w:b/><w:bCs/>" if hdr else "", 18)}</w:p></w:tc>')
        tbl += tr + '</w:tr>'
    tbl += '</w:tbl>'
    return tbl + TCAP(cap)

# ---------- header (original paragraphs 0-7, title replaced) ----------
header = x[body_start:paras[7].end()]
t_para = paras[2].group(0)
new_t = re.sub(r'(<w:r>.*?</w:r>)', '', t_para, flags=re.S)
new_t = new_t.replace('</w:pPr>', '</w:pPr>' + runs(TITLE, '<w:b/><w:bCs/>', 34), 1)
header = header.replace(t_para, new_t)

header = header.replace('<w:t>* Correspondence: [</w:t>', '<w:t xml:space="preserve">* Correspondence: </w:t>')
header = re.sub(r'(dkaila_be25@thapar\.edu</w:t></w:r>)<w:r><w:rPr><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr><w:t>\]</w:t></w:r>', r'\1', header)
assert 'Correspondence: [' not in header and '<w:t>]</w:t>' not in header
parts = [header]
parts.append(para('<w:spacing w:before="220" w:after="120"/>', runs('Abstract', '<w:b/><w:bCs/>', 24)))
for lab, txt in ABSTRACT:
    parts.append(para('<w:spacing w:after="200"/><w:jc w:val="both"/>', runs('**' + lab + '**' + txt)))
parts.append(para('<w:spacing w:after="260"/><w:jc w:val="both"/>', runs('**Keywords:** ' + KEYWORDS)))

for kind, pl in B:
    if kind == 'h1': parts.append(H1(pl))
    elif kind == 'h2': parts.append(H2(pl))
    elif kind == 'p': parts.append(P(pl))
    elif kind == 'list': parts += [LI(i) for i in pl]
    elif kind == 'eq': parts.append(EQ(pl))
    elif kind == 'fig': parts.append(FIG(*pl))
    elif kind == 'tab': parts.append(TAB(*pl))

# ---------- back matter (original 274..end) with updates ----------
back = x[paras[274].start():sect]
back = back.replace('The author(s) acknowledge the use of the AI tool Claude (Anthropic) for\nlanguage editing', 'The author(s) acknowledge the use of the AI tool Claude (Anthropic) for language editing')
dav_old = re.search(r'The Wisconsin Diagnostic Breast Cancer \(WDBC\) dataset used in this.*?\[24\]\.', back, flags=re.S)
if not dav_old:
    raise SystemExit('data availability text not found')
back = back.replace(dav_old.group(0),
    esc('The WDBC [24], Parkinson\'s disease [25] and Cleveland heart disease [26] datasets are publicly available '
        'from the UCI Machine Learning Repository. The complete source code, fixed seeds, the cached feature rankings, every model fit (with test-set predictions) and the scripts that regenerate every table and figure of this article (experiments/r2_pipeline.py and experiments/r2_analyze.py) are available at https://github.com/hubdk17/Breast_Cancer_QML-Wisconsin-.'))
back = back.replace('Not applicable. This study did not involve human or animal participants; it used the publicly available, de-identified Wisconsin Diagnostic Breast Cancer dataset.',
    'Not applicable. This study did not involve human or animal participants; it used publicly available, de-identified datasets.')
# references 25, 26 appended after ref 24
ref24 = paras[316].group(0)
def refp(t): return ('<w:p><w:pPr><w:spacing w:after="120"/><w:ind w:left="360" w:hanging="360"/></w:pPr>' + runs(t, '', 20) + '</w:p>')
extra = (refp('25. Little MA, McSharry PE, Hunter EJ, Spielman J, Ramig LO. Suitability of dysphonia measurements for telemonitoring of Parkinson\'s disease. IEEE Trans Biomed Eng. 2009;56(4):1015-1022.') +
         refp('26. Detrano R, Janosi A, Steinbrunn W, Pfisterer M, Schmid JJ, Sandhu S, et al. International application of a new probability algorithm for the diagnosis of coronary artery disease. Am J Cardiol. 1989;64(5):304-310.'))
assert ref24 in back
from content_r2 import EXTRA_REFS
extra += ''.join(refp(t) for t in EXTRA_REFS)
back = back.replace(ref24, ref24 + extra)

NEWREFS = {
 4: "4. McClean JR, Boixo S, Smelyanskiy VN, Babbush R, Neven H. Barren plateaus in quantum neural network training landscapes. Nat Commun. 2018;9:4812.",
 8: "8. Mitarai K, Negoro M, Kitagawa M, Fujii K. Quantum circuit learning. Phys Rev A. 2018;98(3):032309.",
 11: "11. Schuld M, Bocharov A, Svore KM, Wiebe N. Circuit-centric quantum classifiers. Phys Rev A. 2020;101(3):032308.",
 12: "12. Premanand V, Sai MS, Srinivas S, Reddy S. Quantum machine learning for breast cancer detection: a comparative study with conventional machine learning methods. Indian J Nat Sci. 2023;14(78):57728-57736.",
 13: "13. Pagadala V, Venkatesh B, Boinapalli S, Dhulipalla RK, Annapoorna S. A quantum convolutional neural network for breast cancer classification using Boruta and GA-based feature selection with quantum feature maps. J Electron Electromed Eng Med Inform. 2025;7(3).",
 14: "14. Xiang Q, Li D, Hu Z, Yuan Y, Sun Y, Zhu Y, et al. Quantum classical hybrid convolutional neural networks for breast cancer diagnosis. Sci Rep. 2024;14:24699.",
 16: "16. Yano H, Suzuki Y, Itoh KM, Raymond R, Yamamoto N. Efficient discrete feature encoding for variational quantum classifier. IEEE Trans Quantum Eng. 2021;2. doi:10.1109/TQE.2021.3103050.",
 17: "17. Thumwanit N, Lortaraprasert C, Yano H, Raymond R. Trainable discrete feature embeddings for variational quantum classifier. arXiv:2106.09415. 2021.",
 18: "18. Sim S, Johnson PD, Aspuru-Guzik A. Expressibility and entangling capability of parameterized quantum circuits for hybrid quantum-classical algorithms. Adv Quantum Technol. 2019;2(12):1900070.",
 19: "19. Du Y, Huang T, You S, Hsieh MH, Tao D. Quantum circuit architecture search for variational quantum algorithms. npj Quantum Inf. 2022;8:62.",
 20: "20. Nakhl AC, Quella T, Usman M. Calibrating the role of entanglement in variational quantum circuits. Phys Rev A. 2024;109(3):032413.",
 21: "21. Ballarin M, Mangini S, Montangero S, Macchiavello C, Mengoni R. Entanglement entropy production in quantum neural networks. Quantum. 2023;7:1023.",
}
for num, txt in NEWREFS.items():
    hit = None
    for m in re.finditer(r'<w:p[ >].*?</w:p>', back, flags=re.S):
        t = ''.join(re.findall(r'<w:t[^>]*>([^<]*)', m.group(0)))
        if t.startswith(f"{num}. "):
            hit = m.group(0); break
    assert hit, num
    back = back.replace(hit, refp(txt))


back = back.replace("for language editing, as well as for manuscript reformatting and reference management as declared in the Materials and methods section. The tool was applied to enhance clarity and scholarly tone and to assist in restructuring the manuscript to the journal's required format,",
    "for language editing, for assistance in implementing and verifying the analysis code, for checking the manuscript against the released result files, and for manuscript reformatting and reference management. The study design, interpretation and scientific conclusions are the authors' own,")
assert "implementing and verifying the analysis code" in back
back = back.replace("No supplementary materials are associated with this manuscript. [Edit if applicable.]", "No supplementary materials are associated with this manuscript. Per-seed and per-fold results, including every paired difference and all test-set predictions, are available in the code repository.")
assert "[Edit if applicable.]" not in back

parts.append(back)

doc = x[:body_start] + ''.join(parts) + x[sect:]
open(OUT + '/word/document.xml', 'w', encoding='utf8').write(doc)

# rels: drop old image rels, add new
r = open(OUT + '/word/_rels/document.xml.rels', encoding='utf8').read()
r = re.sub(r'<Relationship Id="[^"]+" Type="[^"]+/image" Target="[^"]+"/>', '', r)
r = r.replace('</Relationships>', ''.join(f'<Relationship Id="{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{t}"/>' for i, t in rels) + '</Relationships>')
open(OUT + '/word/_rels/document.xml.rels', 'w', encoding='utf8').write(r)
print('ok, figures:', len(rels))
