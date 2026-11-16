"""Check and render the delivered concise presentation."""
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'concise_20261113'
PREVIEW = OUT / 'preview'
NAME = 'GMAE_当前改进_精简汇报_20261113'


def norm(s):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', s)).replace('−','-')


def main():
    PREVIEW.mkdir(exist_ok=True)
    p=OUT/(NAME+'.pptx'); f=OUT/(NAME+'.pdf')
    prs=Presentation(p); pdf=pymupdf.open(f)
    layout=json.loads((OUT/'text_layout.json').read_text())
    manifest=json.loads((OUT/'slide_manifest.json').read_text())
    missing=[]; outside=[]; box_spills=[]; replacement=[]
    for i,page in enumerate(pdf,1):
        text=page.get_text()
        if '\ufffd' in text:
            replacement.append(i)
        for item in [r for r in layout if r['slide']==i]:
            # Native formula graphics intentionally contain no PDF text.
            if norm(item['text']) not in norm(text):
                missing.append({'page':i,'text':item['text']})
            rect=pymupdf.Rect(item['x']*72-.8,item['y']*72-.8,
                             (item['x']+item['w'])*72+.8,(item['y']+item['h'])*72+3.0)
            if norm(item['text']) not in norm(page.get_text(clip=rect)):
                box_spills.append({'page':i,'text':item['text'],'rect':list(rect)})
        for word in page.get_text('words'):
            if word[0]<-.5 or word[1]<-.5 or word[2]>page.rect.width+.5 or word[3]>page.rect.height+.5:
                outside.append({'page':i,'text':word[4]})
        page.get_pixmap(matrix=pymupdf.Matrix(1.6,1.6),alpha=False).save(PREVIEW/f'slide_{i:02d}.png')
    font=ImageFont.truetype(str(ROOT/'assets/fonts/NotoSansCJKsc-Regular.otf'),18)
    for start in range(0,len(pdf),6):
        canvas=Image.new('RGB',(1600,1485),'#e8e9e5'); draw=ImageDraw.Draw(canvas)
        for k in range(6):
            i=start+k
            if i>=len(pdf):break
            thumb=Image.open(PREVIEW/f'slide_{i+1:02d}.png').convert('RGB')
            thumb.thumbnail((768,432))
            x=16+(k%2)*800; y=15+(k//2)*495
            draw.text((x,y),f'{i+1:02d}  '+manifest[i]['title'],fill='#172f3b',font=font)
            canvas.paste(thumb,(x,y+38))
        canvas.save(PREVIEW/f'contact_{start//6+1:02d}.png')
    report={'slides':len(prs.slides),'pdf_pages':len(pdf),
            'all_slides_have_notes':all(len(s.notes_slide.notes_text_frame.text)>100 for s in prs.slides),
            'formula_images':2,'missing_text':missing,'text_outside_page':outside,
            'replacement_glyph_pages':replacement,'text_box_spills':box_spills,
            'files':{v.name:dict(bytes=v.stat().st_size,sha256=hashlib.sha256(v.read_bytes()).hexdigest()) for v in (p,f)}}
    (OUT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if missing or outside or replacement or len(pdf)!=11:
        raise SystemExit(1)


if __name__=='__main__':main()
