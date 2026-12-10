"""Speaker edition. Archive rtl-type-on is never overwritten."""
from pathlib import Path
import sys,math,subprocess
import numpy as np, cv2
from PIL import Image,ImageFont,ImageDraw,ImageFilter
cv2.setNumThreads(1)
D=Path(__file__).parent; O=Path('/dev/shm/ziv-corrections');O.mkdir(exist_ok=True)
S=int(sys.argv[1]);W,H=1920*S,1080*S
red,white,blue=(243,67,58),(248,246,241),(158,211,247)
def sm(x): x=max(0,min(1,x));return x*x*(3-2*x)
def font(size,weight):
    a=ImageFont.truetype(str(D/'type/assistant/Assistant.ttf'),round(size*S));a.set_variation_by_axes([weight]);return a
fonts={c:font(122,505 if c==red else 460) for c in [red,white,blue]}
qs=[[['“','~שבעה באוקטובר',' לא נולד'],['בליל שישה באוקטובר.”']],
    [['“המדינה, שבנתה מודיעין מהנחשבים בעולם,'],['קיבלה את הבשורה'],['על המלחמה הקשה בתולדותיה ','~בוואטסאפ','.”']],
    [['“ביום שבו קרסה ישראל הרשמית'],['גם קמה, בתוך שעות,']],
    [['עוד ','^ישראל',' אמיתית.”']]]
program=[('מר ראובן ריבלין','נשיא המדינה ה־10'),('מאיה להט-קרמן','הוצאת כנרת-זמורה'),('הרב יצחק שפירא',''),
('פרופ׳ קרין נהון','דיקנית בית ספר סמי עופר לתקשורת, אוניברסיטת רייכמן'),
('עו״ד בנצי ליברמן','יו״ר מועצת יש״ע לשעבר'),('אלוף (במיל׳) איציק בן ישראל','פרופ׳ אמריטוס, אוניברסיטת תל אביב'),
('גב׳ אילה פרוקצ׳יה','שופטת בית המשפט העליון בדימוס'),('רא״ל (במיל׳) גבי אשכנזי','הרמטכ״ל ה־19 של צה״ל ושר החוץ לשעבר'),
('מר אהוד אולמרט','ראש ממשלת ישראל ה־12'),('אלוף (במיל׳) ישראל זיו','ראש אגף המבצעים בצה״ל לשעבר ומחבר הספר'),
('יואב לימור','עיתונאי ערוץ 12 | בשיחה עם ישראל זיו')]
# Promo order, not the running order on the printed stage program.
order=[8,7,0,6,5,3,4,1,2,10,9]
assert sorted(order)==list(range(11))
people=[program[j] for j in order]
lengths=[2.24,2.64,5.20,2.76,4.40]+[1.72,1.76,1.48,1.52,1.60,1.76,1.36,1.36,1.12,1.56,1.72]+[2.04]
T=np.rint(np.cumsum([0]+lengths)*25).astype(int);TOTAL=int(T[-1])
from opening_1830 import make_opening
opening=make_opening(S)
hero=Image.open(D/'materials/widescreen-v9-end.jpg').convert('RGB').resize((W,H),Image.Resampling.LANCZOS)
for a in (opening,hero):
    ImageDraw.Draw(a).text((round(W*.965),round(H*.965)),'קרדיט צילום: זיו קורן',font=font(29,420),fill=(241,239,235),anchor='rs',direction='rtl',stroke_width=S,stroke_fill=(39,32,38))
def plate(name):
    return Image.open(O/name).convert('RGB').resize((W,H),Image.Resampling.BICUBIC)
tank=plate('tank.jpg'); black=Image.new('RGB',(W,H))
from functools import lru_cache
@lru_cache(maxsize=5)
def flag(n):return plate(f'flag-{n}.jpg')
def qlayer(idx):
    rows=qs[idx];lh=112*S
    lay=Image.new('RGBA',(W,lh*len(rows)+32*S));dr=ImageDraw.Draw(lay)
    for j,row in enumerate(rows):
        vals=[]
        for run in row:
            color=red if run.startswith('~') else blue if run.startswith('^') else white
            txt=run[1:] if run.startswith(('~','^')) else run
            ft=font(103 if idx==3 else 93,800 if 'וואטסאפ' in txt else 650 if idx==3 else 425)
            vals.append((txt,color,ft,ft.getlength(txt,direction='rtl')))
        pos=(W+sum(a[-1] for a in vals))/2
        for txt,color,ft,w in vals:
            dr.text((round(pos),round((j*112+100)*S)),txt,fill=color,font=ft,anchor='rs',direction='rtl',language='he',stroke_width=(2*S if 'וואטסאפ' in txt else S),stroke_fill=(red if 'וואטסאפ' in txt else (32,28,32)))
            pos-=w
    return lay
ql=[qlayer(i) for i in range(4)]
def stamp(board,im,xy):
    board.paste(im,xy,im.getchannel('A'))
def speakerbg(src): 
    # Neutral shadow only underneath the lower third: do not dim the flag or rays.
    return Image.composite(Image.new('RGB',(W,H),(17,16,24)),src,shade)
shade=Image.fromarray(np.uint8(np.linspace(0,1,H).clip(0,1)**3*158)[:,None]).resize((W,H))
base=flag(603);stage=speakerbg(base)
def speaker(n):
    can=stage.copy();d=ImageDraw.Draw(can);name,role=people[n];x=round(.92*W)
    for s,size,y,w in [(name,116,.77,650),(role,76,.873,545)]:
        if s:assert font(size,w).getlength(s,direction='rtl') < x-.055*W, s
        if s:d.text((x,round(H*y)),s,font=font(size,w),fill=white,anchor='rs',direction='rtl',stroke_width=S,stroke_fill=(35,32,36))
    return can
def frame(f):
    i=min(len(lengths)-1,int(np.searchsorted(T,f,side='right')-1));k=f-T[i]
    if i==0:return opening
    if i==16:return hero
    if i>=5:
        # Entire name/title comes on together and remains still.
        return speaker(i-5)
    if i==1:can=black.copy()
    elif i==2:can=tank.copy()
    else:
        if i==3: n=558+round(9*k/(T[4]-T[3]))
        else:n=min(603,567+round(.94*k))
        can=flag(n).copy()
    layer=ql[i-1];y=int((H-layer.height)*(.53 if i<3 else .66))
    stamp(can,layer,(0,y));return can
name='event-lobby-1080.mp4' if S==1 else 'event-podium-4k.mp4'
cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','25','-i','-','-vf','scale=out_color_matrix=bt709,format=yuv420p,setsar=1','-c:v','libx264','-threads','3','-preset','ultrafast','-crf','17','-tune','stillimage','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(O/name)]
if 'preview' in sys.argv:
    for i in [2,4,5,10]:frame(int((T[i]+T[i+1])//2)).resize((960,540)).save(O/f'preview-{i}.jpg')
    sys.exit()
p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
for i in range(len(lengths)):
    data=None
    for f in range(T[i],T[i+1]):
        changing=(i==3 or (i==4 and f-T[i]<41))
        if data is None or changing:data=frame(f).tobytes()
        p.stdin.write(data)
p.stdin.close();assert p.wait()==0
