from pathlib import Path
import re,json,zipfile,hashlib,unicodedata
from pptx import Presentation
import fitz
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parent
name='GMAE_ImageNet1K_实验分析_20261211_更新版'
ppt=root/(name+'.pptx');pdf=root/(name+'.pdf');preview=root/'preview';preview.mkdir(exist_ok=True)
prs=Presentation(ppt);doc=fitz.open(pdf)
def norm(s):return re.sub(r'\s+','',unicodedata.normalize('NFKC',s)).replace('−','-')
missing=[];spills=[];outside=[];shape_bounds=[]
for i,(s,p) in enumerate(zip(prs.slides,doc),1):
 whole=norm(p.get_text())
 for j,sh in enumerate(s.shapes):
  if sh.left<0 or sh.top<0 or sh.left+sh.width>prs.slide_width+100 or sh.top+sh.height>prs.slide_height+100:shape_bounds.append((i,j))
  if sh.has_text_frame:
   chunks=sh.text.split('\n')
   rect=fitz.Rect(sh.left/12700-1,sh.top/12700-1,(sh.left+sh.width)/12700+1,(sh.top+sh.height)/12700+3)
   local=norm(p.get_text(clip=rect))
   for text in chunks:
    if not text.strip():continue
    if norm(text) not in whole:missing.append({'page':i,'shape':j,'text':text})
    elif norm(text) not in local:spills.append({'page':i,'shape':j,'text':text})
  if sh.has_table:
   for ri,row in enumerate(sh.table.rows):
    for ci,c in enumerate(row.cells):
     for text in c.text.split('\n'):
      if norm(text) not in whole:missing.append({'page':i,'table':j,'row':ri,'col':ci,'text':text})
 for word in p.get_text('words'):
  if word[0]<0 or word[1]<0 or word[2]>p.rect.width+.2 or word[3]>p.rect.height+.2:outside.append({'page':i,'text':word[4]})
 p.get_pixmap(matrix=fitz.Matrix(1.4,1.4),alpha=False).save(preview/f'page_{i:02d}.png')
font=ImageFont.truetype('/personal_fast_storage/GMAE/paper/presentations/20261112_gmae_improvements/assets/fonts/NotoSansCJKsc-Regular.otf',19)
for start in range(0,len(doc),6):
 canvas=Image.new('RGB',(1640,1480),'#E5E7EB');draw=ImageDraw.Draw(canvas)
 for k in range(min(6,len(doc)-start)):
  im=Image.open(preview/f'page_{start+k+1:02d}.png');im.thumbnail((795,450));x=15+(k%2)*820;y=10+(k//2)*490;draw.text((x,y),f'{start+k+1:02d}',font=font,fill='black');canvas.paste(im,(x,y+30))
 canvas.save(preview/f'contact_{start//6+1}.png')
with zipfile.ZipFile(ppt) as z:err=z.testzip()
result={'slides':len(prs.slides),'pdf_pages':len(doc),'archive_error':err,'all_notes_present':all(s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip() for s in prs.slides),'missing_text':missing,'text_box_spills':spills,'outside_page':outside,'shape_bounds':shape_bounds,'files':{f.name:{'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in [ppt,pdf]}}
(root/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))
