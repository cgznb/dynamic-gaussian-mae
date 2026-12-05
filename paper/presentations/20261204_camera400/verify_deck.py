"""Check rendered text, bounds, archive integrity, notes, and render review images."""
import hashlib
import json
import re
import unicodedata
import zipfile
from pathlib import Path
import fitz
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation

ROOT=Path(__file__).resolve().parent
NAME='GMAE_400轮相机三模型_网络与评测_20261204'
PREVIEW=ROOT/'preview'
PREVIEW.mkdir(exist_ok=True)


def norm(t):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',t)).replace('−','-')


def main():
    p=ROOT/(NAME+'.pptx');pdf_path=ROOT/(NAME+'.pdf')
    pdf=fitz.open(pdf_path);prs=Presentation(p)
    layout=json.loads((ROOT/'text_layout.json').read_text())
    pages=json.loads((ROOT/'slide_manifest.json').read_text())
    missing=[];spills=[];outside=[];replaced=[];outshapes=[]
    for i,page in enumerate(pdf,1):
        plain=page.get_text()
        if '\ufffd' in plain:replaced.append(i)
        for a in [x for x in layout if x['slide']==i]:
            if norm(a['text']) not in norm(plain):missing.append({'page':i,'text':a['text']})
            rect=fitz.Rect(a['x']*72-1,(a['y'])*72-1,(a['x']+a['w'])*72+1,(a['y']+a['h'])*72+2)
            if norm(a['text']) not in norm(page.get_text(clip=rect)):
                spills.append({'page':i,'text':a['text'],'rect':list(rect)})
        for word in page.get_text('words'):
            if word[0]<-.5 or word[1]<-.5 or word[2]>page.rect.width+.5 or word[3]>page.rect.height+.5:
                outside.append({'page':i,'text':word[4]})
        page.get_pixmap(matrix=fitz.Matrix(1.6,1.6),alpha=False).save(PREVIEW/f'slide_{i:02d}.png')
    for i,s in enumerate(prs.slides,1):
        for q in s.shapes:
            if q.left<0 or q.top<0 or q.left+q.width>prs.slide_width+100 or q.top+q.height>prs.slide_height+100:
                outshapes.append({'slide':i,'name':q.name})
    font=ImageFont.truetype('/personal_fast_storage/GMAE/paper/presentations/20261112_gmae_improvements/assets/fonts/NotoSansCJKsc-Regular.otf',20)
    for start in (0,6):
        canvas=Image.new('RGB',(1640,1530),'#E8EDF0');draw=ImageDraw.Draw(canvas)
        for k in range(6):
            i=start+k
            im=Image.open(PREVIEW/f'slide_{i+1:02d}.png');im.thumbnail((792,446))
            x=16+(k%2)*820;y=10+(k//2)*510
            draw.text((x,y),f'{i+1:02d} '+pages[i]['title'],fill='#142B3C',font=font)
            canvas.paste(im,(x,y+43))
        canvas.save(PREVIEW/f'contact_{start//6+1}.png')
    with zipfile.ZipFile(p) as z:archive_error=z.testzip()
    notes_ok=all(len(s.notes_slide.notes_text_frame.text)>100 for s in prs.slides)
    result={'slides':len(prs.slides),'pdf_pages':len(pdf),'all_slides_have_notes':notes_ok,
            'archive_error':archive_error,'missing_text':missing,'text_box_spills':spills,
            'text_outside_page':outside,'replacement_glyph_pages':replaced,'shapes_outside_page':outshapes,
            'files':{f.name:{'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in (p,pdf_path)}}
    (ROOT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    assert len(prs.slides)==len(pdf)==12
    assert not (missing or spills or outside or replaced or outshapes or archive_error) and notes_ok


if __name__=='__main__':main()
