import sys,math,subprocess
from pathlib import Path
from functools import lru_cache
import cv2,numpy as np
from PIL import Image,ImageFont,ImageDraw
cv2.setNumThreads(1)
D=Path(__file__).parent;O=Path('/tmp/ziv-type');O.mkdir(exist_ok=True)
S=int(sys.argv[1]);W,H=1920*S,1080*S;fps=25
white=(250,247,241);red=(246,69,62);blue=(148,208,255)
def sm(x):x=max(0,min(1,x));return x*x*(3-2*x)
cards=[[],[['“','~שבעה באוקטובר',' לא נולד'],['בליל שישה באוקטובר.”']],
       [['“המדינה, שבנתה מודיעין'],['מהנחשבים בעולם,'],['קיבלה את הבשורה']],
       [['~על המלחמה הקשה'],['~בתולדותיה בוואטסאפ.','”']],
       [['“מרוב שפחדנו ממלחמות,'],['בנינו את ','~המלחמה הבאה','”']],
       [['“הלכידות הישראלית לא מתה,'],['~היא הופקרה.','”']],
       [['“ביום שבו קרסה ישראל הרשמית'],['גם קמה, בתוך שעות,']],
       [['עוד ','^ישראל',' אמיתית.”']],[]]
T=[0,1.8,6.6,13.2,17.8,22.7,27.5,33.2,37.7,41.0]
fonts={}
for c in [white,red,blue]:
    ft=ImageFont.truetype(str(D/'type/FrankRuhlLibre.ttf'),112*S);ft.set_variation_by_axes([475 if c==red else 400]);fonts[c]=ft
def parse(v):return (v[1:],red if v[0]=='~' else blue) if v[0] in '~^' else (v,white)
lines=[[list(map(parse,r)) for r in card] for card in cards]
@lru_cache(maxsize=12)
def row(i,j,k):
    runs=lines[i][j];w=[fonts[c].getlength(s,direction='rtl',language='he') for s,c in runs]
    ww=math.ceil(sum(w))+44*S;hh=152*S;a=Image.new('RGBA',(ww,hh));dr=ImageDraw.Draw(a);x=ww-29*S
    for (s,c),advance in zip(runs,w):
        if k<=0:break
        dr.text((x,105*S),s[:k],font=fonts[c],fill=c,anchor='rs',direction='rtl',language='he',stroke_width=0)
        k-=len(s);x-=advance
    return a.transform(a.size,Image.Transform.AFFINE,(1,.12,-12*S,0,1,0),Image.Resampling.BICUBIC)
C=Image.open(D/'materials/cover-front.jpg').convert('RGB');book=Image.new('RGB',(W,H))
bc=C.resize((round(C.width*H*.975/C.height),round(H*.975)),Image.Resampling.LANCZOS);book.paste(bc,((W-bc.width)//2,(H-bc.height)//2))
b=cv2.resize(np.asarray(C)[1936:3320],(1920,1080),interpolation=cv2.INTER_AREA).astype(np.float32)/255
y,x=np.mgrid[0:1080,0:1920];x=x/1920;y=y/1080
def bell(cx,cy,dx,dy):return np.exp(-((x-cx)/dx)**2-((y-cy)/dy)**2)
protect=1-.53*bell(.52,.52,.34,.23); beam=bell(.17,.28,.31,.39);sky=bell(.42,.10,.9,.42)
d=b*.58*protect[:,:,None]
l=(1-(1-b)**(1.48+1.5*beam[:,:,None]))*protect[:,:,None]+(beam*.26+sky*.12)[:,:,None]*np.array([.88,.89,.97])
def image(arr):return Image.fromarray((np.clip(arr,0,1)*255).astype('uint8')).resize((W,H),Image.Resampling.BICUBIC)
dark,bright=image(d),image(l);black=Image.new('RGB',(W,H))
def frame(f):
    t=f/25;i=min(8,int(np.searchsorted(T,t,side='right')-1));q=t-T[i];end=T[i+1]-t
    if i in (0,8):
        a=min(sm(q/.34),sm(end/(.55 if i==8 else .25)));return book if a==1 else Image.blend(black,book,a)
    if i in (4,5):can=black.copy()
    else:
        light=sm((t-32.72)/2.30);base=dark if light==0 else bright if light==1 else Image.blend(dark,bright,light)
        amt=min(sm(q/.35) if i in (1,6) else 1,sm(end/.36) if i in (3,7) else 1)
        can=base.copy() if amt==1 else Image.blend(black,base,amt)
    budget=max(0,math.floor((q-.10)*(14.8 if i!=7 else 11.6)));lh=130*S
    yy=round((H-(len(lines[i])-1)*lh)/2-79*S)
    for j,runs in enumerate(lines[i]):
        count=sum(len(s) for s,c in runs);n=min(count,budget)
        if n>0:
            im=row(i,j,n);alpha=im.getchannel('A');fade=sm(end/.22)
            if fade<1:alpha=alpha.point(lambda x:int(x*fade))
            can.paste(im,((W-im.width)//2,yy+j*lh),alpha)
        budget=max(0,budget-count-2)
    return can
name='lobby-1080.mp4' if S==1 else 'podium-4k.mp4'
if 'proof' in sys.argv:
    for n,t in enumerate([.85,3.0,5.7,12.4,17.1,22.1,26.8,32.6,36.8,39.5]):frame(round(t*25)).resize((640,360)).save(O/f'p{n}.jpg')
else:
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','25','-i','-','-vf','scale=out_color_matrix=bt709,format=yuv420p,setsar=1','-c:v','libx264','-threads','2','-preset','ultrafast','-crf','17','-tune','stillimage','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(O/name)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for f in range(1025):p.stdin.write(frame(f).tobytes())
    p.stdin.close();assert p.wait()==0
