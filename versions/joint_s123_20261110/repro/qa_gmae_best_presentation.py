#!/usr/bin/env python3
"""Render-derived structure/text completeness checks for the best-only deck."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import zipfile

import pymupdf as fitz
from PIL import Image, ImageDraw
from pptx import Presentation


def norm(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    root = args.directory
    pptx = next(root.glob('GMAE_*.pptx'))
    pdf = pptx.with_suffix('.pdf')
    qa = root/'qa'
    qa.mkdir(exist_ok=True)
    deck = Presentation(pptx)
    document = fitz.open(pdf)
    inventory = json.loads((root/'slide_inventory.json').read_text())
    boxes = json.loads((root/'layout_boxes.json').read_text())
    formulas = json.loads((root/'formula_assets.json').read_text())
    errors, warnings, boxchecks = [], [], []
    if len(deck.slides) != len(document) or len(document) != len(inventory):
        errors.append('Slide/PDF/inventory page counts differ')
    notes = []
    forbidden = re.compile(r'\blast\b|0\.008511|399\.4|51\s*/\s*256', re.I)
    outside = []
    for idx, (slide, page) in enumerate(zip(deck.slides, document), 1):
        texts = [shape.text for shape in slide.shapes if shape.has_text_frame]
        note = slide.notes_slide.notes_text_frame.text
        notes.append(note)
        if not note.strip():
            errors.append(f'Empty speaker notes page {idx}')
        if forbidden.search('\n'.join(texts)+'\n'+note):
            errors.append(f'Forbidden non-best comparison text page {idx}')
        if not inventory[idx-1]['title']:
            errors.append(f'Empty inventory title page {idx}')
        rendered = page.get_text()
        (qa/f'slide_{idx:02d}.txt').write_text(rendered)
        if '\ufffd' in rendered or '\u25a1' in rendered:
            warnings.append(f'Replacement/square character detected page {idx}')
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                for span in line['spans']:
                    b = fitz.Rect(span['bbox'])
                    if b.x0 < -1 or b.y0 < -1 or b.x1 > page.rect.width+1 or b.y1 > page.rect.height+1:
                        outside.append(dict(page=idx, text=span['text'], bbox=list(b)))
        page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False).save(qa/f'slide_{idx:02d}.png')
    # Verify native slide text survives actual rendering in its intended box.
    for box in boxes:
        page = document[box['slide']-1]
        area = fitz.Rect(box['x']*72-.8, box['y']*72-1,
                         (box['x']+box['w'])*72+.8,
                         (box['y']+box['h'])*72+1.5)
        expected = norm(box['text'])
        actual = norm(page.get_textbox(area))
        missing = Counter(expected)-Counter(actual)
        if missing:
            boxchecks.append(dict(slide=box['slide'], text=box['text'],
                rendered_in_box=page.get_textbox(area), missing=dict(missing), bbox=list(area)))
    # Formula assets must exist and be embedded intact in the PPTX archive.
    with zipfile.ZipFile(pptx) as archive:
        corrupt = archive.testzip()
        if corrupt:
            errors.append('Corrupt ZIP member: '+corrupt)
        embedded = {hashlib.sha256(archive.read(name)).hexdigest()
                    for name in archive.namelist() if name.startswith('ppt/media/')}
        for formula in formulas:
            path = root/formula['png']
            if not path.exists() or not (root/formula['svg']).exists():
                errors.append('Missing formula source '+formula['png'])
            elif hashlib.sha256(path.read_bytes()).hexdigest() not in embedded:
                errors.append('Formula not embedded '+formula['png'])
    # Contact sheets with all pages, full-size renders retained separately.
    for start in range(0, len(document), 12):
        sheet = Image.new('RGB', (1680, 4*345), '#e8edf3')
        draw = ImageDraw.Draw(sheet)
        for local, idx in enumerate(range(start, min(start+12, len(document)))):
            im = Image.open(qa/f'slide_{idx+1:02d}.png').convert('RGB')
            im.thumbnail((548, 309))
            x = (local % 3)*560+6
            y = (local // 3)*345+24
            sheet.paste(im, (x, y))
            draw.text((x, y-18), f'{idx+1:02d}', fill='#14263d')
        sheet.save(qa/f'contact_{start+1:02d}_{min(start+12,len(document)):02d}.jpg', quality=92)
    report = dict(slides=len(deck.slides), pdf_pages=len(document),
        notes_pages=sum(bool(n.strip()) for n in notes), native_text_boxes=len(boxes),
        formula_placements=len(formulas), unique_formula_assets=len({x['png'] for x in formulas}),
        pptx_zip_ok=not corrupt, pdf_outside_page_spans=outside,
        native_text_box_render_mismatches=boxchecks, errors=errors, warnings=warnings,
        render_engine='LibreOffice Impress, actual PPTX-to-PDF; PyMuPDF rasterization',
        best_only_scan_passed=not any('non-best' in e for e in errors),
        complete=(not errors and not outside and not boxchecks))
    (qa/'structural_qa.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='native_text_box_render_mismatches'}, ensure_ascii=False))
    print('Native text box render mismatches:', len(boxchecks))


if __name__ == '__main__':
    main()
