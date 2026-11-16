"""Render all pages and check presentation delivery, text and source coverage."""
from pathlib import Path
import hashlib
import json
import re
import unicodedata

import fitz
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation

ROOT = Path(__file__).resolve().parent
NAME = 'GMAE_当前改进_详细技术汇报_20261112'
RENDER = ROOT / 'preview'
RENDER.mkdir(exist_ok=True)


def normalize(value):
    value = unicodedata.normalize('NFKC', value)
    return re.sub(r'\s+', '', value).replace('−', '-').replace('–', '-')


def main():
    pptx_path, pdf_path = ROOT / (NAME + '.pptx'), ROOT / (NAME + '.pdf')
    prs, pdf = Presentation(pptx_path), fitz.open(pdf_path)
    layout = json.loads((ROOT / 'text_layout.json').read_text())
    manifest = json.loads((ROOT / 'slide_manifest.json').read_text())
    missing = []
    outside = []
    for i, page in enumerate(pdf):
        flat = normalize(page.get_text())
        for item in (item for item in layout if item['slide'] == i+1):
            needle = normalize(item['text'])
            if len(needle) >= 4 and needle not in flat:
                missing.append({'slide': i+1, 'text': item['text'], 'box': [item[k] for k in ('x','y','w','h')]})
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                for span in line.get('spans', []):
                    x0,y0,x1,y1=span['bbox']
                    if x0 < -.5 or y0 < -.5 or x1 > page.rect.width+.5 or y1 > page.rect.height+.5:
                        outside.append({'slide':i+1,'text':span['text'],'bbox':span['bbox']})
        pix = page.get_pixmap(matrix=fitz.Matrix(1.5,1.5), alpha=False)
        pix.save(RENDER / f'slide_{i+1:02d}.png')
    font = ImageFont.truetype(str(ROOT/'assets/fonts/NotoSansCJKsc-Regular.otf'), 21)
    for start in range(0,len(pdf),6):
        canvas = Image.new('RGB',(1640,1485),'#e7edf3')
        draw = ImageDraw.Draw(canvas)
        for j in range(6):
            index=start+j
            if index>=len(pdf): break
            thumb=Image.open(RENDER/f'slide_{index+1:02d}.png').convert('RGB')
            thumb.thumbnail((800,450))
            xx=12+(j%2)*820; yy=10+(j//2)*495
            draw.text((xx,yy),f'{index+1:02d}  {manifest[index]["title"]}',font=font,fill='#183047')
            canvas.paste(thumb,(xx,yy+36))
        canvas.save(RENDER/f'contact_{start//6+1:02d}.png')
    checks = {
        'slides':len(prs.slides),'pdf_pages':len(pdf),
        'all_slides_have_speaker_notes':all(len(s.notes_slide.notes_text_frame.text)>80 for s in prs.slides),
        'missing_or_reordered_text':missing,'text_outside_page':outside,
        'files':{p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
                 for p in (pptx_path,pdf_path)},
    }
    (ROOT/'verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'slides':checks['slides'],'pdf_pages':checks['pdf_pages'],
                      'notes':checks['all_slides_have_speaker_notes'],
                      'missing_count':len(missing),'outside_count':len(outside),
                      'missing':missing[:18],'files':checks['files']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
