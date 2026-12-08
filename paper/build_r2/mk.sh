set -e
cd /home/claude/build/r2
python build_r2.py >/dev/null && python post_r2.py clean >/dev/null && python post_r2.py marked >/dev/null
for m in clean marked; do (cd out_$m && rm -f ../$m.docx && zip -qXr ../$m.docx '[Content_Types].xml' _rels docProps word); done
SK=$(ls -d /root/.claude/skills/synced/*/docx | head -1)
for m in clean marked; do python $SK/scripts/office/soffice.py --headless --convert-to 'pdf:writer_pdf_Export:{"ReduceImageResolution":{"type":"boolean","value":"false"},"UseLosslessCompression":{"type":"boolean","value":"true"}}' $m.docx >/dev/null 2>&1; done
pdfinfo clean.pdf | grep Pages; pdfinfo marked.pdf | grep Pages
