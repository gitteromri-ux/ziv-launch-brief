"""Book excerpts, edition 4. All measurements are specified at lobby resolution."""
import sys,math,subprocess
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageFont,ImageDraw,ImageFilter
cv2.setNumThreads(1)
D=Path(__file__).parent; O=Path('/tmp/ziv-uniform');O.mkdir(exist_ok=True)
S=int(sys.argv[1]);W,H=1920*S,1080*S
red=(246,69,62);white=(250,247,241);blue=(148,208,255)
def sm(x):x=max(0,min(1,x));return x*x*(3-2*x)
def read_span(s):
    color=white
    if s.startswith('~'):color=red;s=s[1:]
    if s.startswith('^'):color=blue;s=s[1:]
    return s,color
cards=[
 [],
 [(112,['“','~שבעה באוקטובר',' לא נולד']), (112,['בליל שישה באוקטובר.”'])],
 [(112,['“המדינה, שבנתה מודיעין']), (112,['מהנחשבים בעולם, קיבלה את הבשורה']), (112,['~על המלחמה הקשה בתולדותיה']), (112,['~בוואטסאפ.','”'])],
 [(112,['“מרוב שפחדנו ממלחמות,']), (112,['בנינו את ','~המלחמה הבאה','”'])],
 [(112,['“הלכידות הישראלית לא מתה,']), (112,['~היא הופקרה.','”'])],
 [(112,['“ביום שבו קרסה ישראל הרשמית']), (112,['גם קמה, בתוך שעות,'])],
 [(112,['עוד ','^ישראל',' אמיתית.”'])],
 [(112,['“','~כך נפלנו',' כך נקום.','”'])], []
]
def line(sz,raw):
    runs=[read_span(x) for x in raw];font=ImageFont.truetype(str(D/'type/FrankRuhlLibre.ttf'),int(sz*S));font.set_variation_by_axes([395]);pad=round(30*S)
    weights={}
    for c in (white,blue,red):
        ft=ImageFont.truetype(str(D/'type/FrankRuhlLibre.ttf'),int(sz*S));ft.set_variation_by_axes([475 if c==red else 400]);weights[c]=ft
    widths=[weights[col].getlength(x,direction='rtl',language='he') for x,col in runs]
    img=Image.new('RGBA',(math.ceil(sum(widths))+pad*2,round(sz*2*S)));draw=ImageDraw.Draw(img);px=img.width-pad
    for (string,col),wid in zip(runs,widths):
        draw.text((round(px),round(sz*1.35*S)),string,fill=col+(255,),font=weights[col],anchor='rs',direction='rtl',language='he');px-=wid
    img=img.crop(img.getbbox()); shear=.135; extra=math.ceil(img.height*shear)
    img=img.transform((img.width+extra,img.height),Image.Transform.AFFINE,(1,shear,-extra,0,1,0),Image.Resampling.BICUBIC)
    img=img.crop(img.getbbox());maxw=round(W*.77)
    assert img.width<W*.90,(raw,img.width,W)
    return img
groups=[[line(sz,runs) for sz,runs in group] for group in cards]
gaps=[0,38,22,44,45,40,0,0,0]
def block(i):
    gs=groups[i];gap=gaps[i]*S;ww=max(im.width for im in gs);hh=sum(im.height for im in gs)+gap*(len(gs)-1)+(12*S if i==2 else 0)
    out=Image.new('RGBA',(ww+48*S,hh+48*S));y=18*S
    for im in gs:
        out.alpha_composite(im,((out.width-im.width)//2,y));y+=im.height+gap+(12*S if i==2 and im is gs[1] else 0)
    shadow=Image.new('RGBA',out.size,(12,8,16));shadow.putalpha(out.getchannel('A').filter(ImageFilter.GaussianBlur(6*S)).point(lambda a:int(a*.75)));shadow.alpha_composite(out);return shadow
blocks={i:block(i) for i in range(1,8)}
cover=Image.open(D/'materials/cover-front.jpg').convert('RGB');book=Image.new('RGB',(W,H))
bc=cover.resize((round(cover.width*(H*.975)/cover.height),round(H*.975)),Image.Resampling.LANCZOS);book.paste(bc,((W-bc.width)//2,(H-bc.height)//2))
b=np.asarray(cover)[1936:3320];b=cv2.resize(b,(1920,1080),interpolation=cv2.INTER_AREA).astype(np.float32)
y,x=np.mgrid[0:1080,0:1920];x=x/1920;y=y/1080;flag=np.exp(-((x-.15)/.115)**2-((y-.295)/.25)**2)
neutral=cv2.cvtColor(b,cv2.COLOR_RGB2GRAY)[:,:,None]
scrim=1-.64*np.exp(-((x-.50)/.41)**4-((y-.5)/.35)**4)
dark=((b*.85+neutral*.15)*.64+np.array([6,5,11]))*scrim[:,:,None]
light=((b*.86+neutral*.14)*(.86+.62*flag)[:,:,None]+(10+20*flag)[:,:,None])*scrim[:,:,None]
def graded(a):return cv2.resize(np.clip(a,0,255).astype('uint8'),(W,H),interpolation=cv2.INTER_CUBIC)
dark,light=graded(dark),graded(light)
T=[0,1.12,4.16,10.52,13.52,16.44,19.40,21.64,23.60,26]
times=[.9,3.0,7.5,11.8,14.9,18.1,20.72,22.72,24.8]
black=Image.new('RGB',(W,H))
def frame(f):
    t=f/25;i=min(8,int(np.searchsorted(T,t,side='right')-1));q=t-T[i];end=T[i+1]-t
    if i in (0,8):
        val=min(sm(q/(.34 if i==0 else .44)),sm(end/(.34 if i==0 else .66)))
        return book if val>=1 else Image.blend(black,book,val)
    if i in (3,4):can=black.copy()
    else:
        rel=sm((t-19.12)/1.34);base=dark if rel==0 else light if rel==1 else cv2.addWeighted(dark,1-rel,light,rel,0)
        z=1.006+.026*sm(t/25);m=np.float32([[z,0,(1-z)*W*.19],[0,z,(1-z)*H*.40]])
        b=base if S==2 else cv2.warpAffine(base,m,(W,H),borderMode=cv2.BORDER_REPLICATE)
        photo=sm(q/.43) if i in (1,5) else sm(end/.34) if i in (2,7) else 1
        if photo<1:b=cv2.convertScaleAbs(b,alpha=photo)
        can=Image.fromarray(b)
    on=sm(q/(.52 if i==6 else .38));off=sm(end/(.19 if i==5 else .27));g=blocks[i];alpha=g.getchannel('A')
    if q<.55 and len(groups[i])>1:
        a=np.asarray(alpha).copy();y=18*S
        for j,im in enumerate(groups[i]):
            h=im.height+gaps[i]*S+(12*S if i==2 and j==1 else 0);a[max(0,y-9*S):y+h-9*S]=(a[max(0,y-9*S):y+h-9*S]*sm((q-j*.055)/.27)).astype('uint8');y+=h
        alpha=Image.fromarray(a)
    elif on*off<1:alpha=alpha.point([int(v*on*off) for v in range(256)])
    can.paste(g,((W-g.width)//2,(H-g.height)//2+round(S*(1-on)*(25 if i==6 else 13))),alpha)
    return can
if __name__=='__main__':
    kind='lobby' if S==1 else 'podium'
    if 'proof' in sys.argv:
        for i,t in enumerate(times):frame(round(t*25)).thumbnail((960,540)) if False else frame(round(t*25)).resize((800,450)).save(O/f'proof{i}.jpg')
    else:
        name='lobby-1080.mp4' if S==1 else 'podium-4k.mp4'
        bitrate='13M' if S==1 else '36M'
        cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','25','-i','-','-vf','scale=out_color_matrix=bt709,format=yuv420p,setsar=1','-an','-c:v','libx264','-threads','2','-preset','ultrafast','-b:v',bitrate,'-maxrate',bitrate,'-bufsize',bitrate,'-g','50','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',str(O/name)]
        p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        for f in range(650):p.stdin.write(frame(f).tobytes())
        p.stdin.close();assert p.wait()==0
