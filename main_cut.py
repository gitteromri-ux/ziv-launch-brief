"""Revised full-size screens only. Title masks are taken from the publisher's jacket."""
from pathlib import Path
import re,sys,subprocess
import numpy as np, cv2
from PIL import Image,ImageFont,ImageDraw
cv2.setNumThreads(1)
D=Path(__file__).parent; O=Path('/tmp/ziv-main-v2'); O.mkdir(exist_ok=True)
W,H=3840,2160
cover=np.asarray(Image.open(D/'materials/cover-front.jpg').convert('RGB'))
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def mask_from_jacket(x0,y0,x1,y1,red):
    p=cover[round(y0/800*3827):round(y1/800*3827),round(x0/514*2460):round(x1/514*2460)].astype('float32')
    val=(p[:,:,0]-p[:,:,1]) if red else p.min(axis=2)
    m=Image.fromarray(np.uint8(np.clip((val-(16 if red else 78))/(167 if red else 163),0,1)*255))
    return m.crop(m.getbbox())
fall=mask_from_jacket(51,52,339,151,True);rise=mask_from_jacket(48,154,335,246,False)
title='כך נפלנו כך נקום'
quotes=[
 ['כך נפלנו','כך נקום','דו״ח חקירה אישי ולאומי'],
 ['שבעה באוקטובר','לא נולד בליל שישה באוקטובר.'],
 ['המדינה, שבנתה מודיעין','מהנחשבים בעולם,','קיבלה את הבשורה על המלחמה','הקשה בתולדותיה בווטסאפ.'],
 ['מרוב שפחדנו ממלחמות,','בנינו את המלחמה הבאה'],
 ['הלכידות הישראלית','לא מתה,','היא הופקרה.'],
 ['ביום שבו קרסה ישראל הרשמית','גם קמה, בתוך שעות,','עוד ישראל אמיתית.'],
 ['כך נפלנו','כך נקום.'],
 ['כך נפלנו','כך נקום','דו״ח חקירה אישי ולאומי','של אלוף (במיל׳) ישראל זיו.']]
orig=[l.split('|')[3].strip() for l in (D/'README.md').read_text().splitlines() if re.match(r'^\| (Opening|[1-6]|Closing) \|',l)]
ref=[orig[0].split(': ')[1]]+orig[1:6]+[orig[6].split(' (')[0],title+' '+orig[7].split('readable: ')[1].split(' Fade')[0]]
assert [' '.join(l) for l in quotes]==[l.replace(' / ',' ') for l in ref]
R=(245,57,51);WHITE=(250,247,240)
def fontmask(s,size,weight,maxw):
    font=ImageFont.truetype(str(D/'type/heebo/Heebo.ttf'),size);font.set_variation_by_axes([weight])
    bb=font.getbbox(s,direction='rtl',language='he');im=Image.new('L',(bb[2]-bb[0]+4,bb[3]-bb[1]+4))
    ImageDraw.Draw(im).text((2-bb[0],2-bb[1]),s,255,font=font,direction='rtl',language='he')
    im=im.crop(im.getbbox());w=min(maxw,int(im.width*.87));im=im.resize((w,im.height if w<maxw else round(im.height*maxw/(im.width*.87))),Image.Resampling.LANCZOS)
    return im
def titlemask(k,i,period):
    im=fall if k==0 else rise
    ratio=(1900 if i==0 else 2040 if i==6 else 1540)/fall.width
    im=im.resize((round(im.width*ratio),round(im.height*ratio)),Image.Resampling.LANCZOS)
    if period:
        pad=int(im.height*.21);s=Image.new('L',(im.width+pad,im.height));s.paste(im,(pad,0));ImageDraw.Draw(s).rectangle((0,im.height-int(im.height*.14),int(im.height*.13),im.height-1),fill=255);im=s
    return im
sizes=[[0,0,158],[432,235],[235,292,232,248],[293,319],[340,428,434],[223,243,336],[0,0],[0,0,160,154]]
weights=[[0,0,550],[810,580],[630,750,610,780],[670,790],[740,690,850],[660,600,820],[0,0],[0,0,550,600]]
redrows=[(0,), (0,), (3,), (1,), (2,), (), (0,), (0,)]
groups=[]
for i,ls in enumerate(quotes):
    group=[]
    for j,s in enumerate(ls):
        im=titlemask(j,i,i==6 and j==1) if i in (0,6,7) and j<2 else fontmask(s,sizes[i][j],weights[i][j],3090 if i!=5 else 2780)
        group.append((im,R if j in redrows[i] else WHITE))
    groups.append(group)
# Landscape comes from below every printed letter. Sky extension samples blank sky only.
top=320; ph=cv2.resize(cover[1930:],(W,round((cover.shape[0]-1930)*W/cover.shape[1])),interpolation=cv2.INTER_CUBIC)
sky=cv2.resize(cover[940:1930,1660:],(W,top+220));sky=cv2.GaussianBlur(sky,(0,0),16)
pic=np.empty((H,W,3),np.uint8);pic[:top+220]=sky;pic[top+220:]=ph[220:H-top]
m=smooth(np.arange(220)/219)[:,None,None];pic[top:top+220]=sky[-220:]*(1-m)+ph[:220]*m
# Bespoke print-like dark grade and a second exposure for the hopeful turn.
base=cv2.resize(pic,(1920,1080),interpolation=cv2.INTER_AREA).astype('float32')
Y=cv2.cvtColor(base,cv2.COLOR_RGB2GRAY)[:,:,None]
yy,xx=np.mgrid[0:1080,0:1920];X=xx/1920;Yp=yy/1080
flag=np.exp(-((X-.156)/.134)**2-((Yp-.4)/.29)**2)
side=.58+.48*np.exp(-((X-.18)/.30)**2)
vign=1-.13*((X-.5)*2)**2-.11*((Yp-.5)*2)**2
def grade(bright):
    contrast=smooth(Y/245)*255
    if bright:
        rgb=base*.51+contrast*.49
        # Selective photographic dodge opens the flag's folds without flattening its star.
        rgb=rgb*(.84+.54*flag)[:,:,None]+(12+20*flag)[:,:,None]*np.array([1.13,1.04,.91])
    else:
        rgb=(base*.38+contrast*.62)*.64+np.array([5,6,11])
    rgb=rgb*(side*vign)[:,:,None]
    return cv2.resize(np.clip(rgb,0,255).astype('uint8'),(W,H),interpolation=cv2.INTER_CUBIC)
dark,light=grade(False),grade(True)
black=np.zeros((H,W,3),np.uint8)
T=[0,3.24,6.20,10.8,13.24,15.76,18.96,21.32,26]
gaps=[[36,114],[94],[38,54,38],[80],[53,71],[45,94],[44],[29,84,21]]
def frame(f):
    t=f/25;i=min(7,int(np.searchsorted(T,t,side='right')-1));q=t-T[i];left=T[i+1]-t
    # Three intentional typographic black-outs. The photograph returns with the people.
    photo=0. if i in (1,3,4) else 1.
    if i in (0,2):photo*=smooth((left+.01)/.38)
    if i==2:photo*=smooth(q/.44)
    if i==5:photo*=smooth(q/.58)
    relight=smooth((t-16.2)/2.0)
    if photo:
        src=dark if relight==0 else light if relight==1 else cv2.addWeighted(dark,1-relight,light,relight,0)
        z=1.008+.040*smooth(t/25);mat=np.float32([[z,0,(1-z)*W*.19],[0,z,(1-z)*H*.42]])
        b=cv2.warpAffine(src,mat,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        if photo<1:b=cv2.convertScaleAbs(b,alpha=photo)
    else:b=black
    canvas=Image.fromarray(b)
    gs=groups[i];gap=gaps[i];y=(H-sum(g.height for g,c in gs)-sum(gap))//2
    # Optical centre shifts off the flag when its story comes forward.
    cx=round(W*(.595 if i in (5,6,7) else .58 if i in (0,2) else .5))
    for j,(g,col) in enumerate(gs):
        delay=([0,.16,.60][j] if i==5 else j*(.105 if i==2 else .12))
        enter=smooth((q-delay)/(.49 if i in (0,5,7) else .32))
        out=1 if i==7 else smooth((left-.01-(len(gs)-1-j)*.025)/.19)
        op=enter*out
        if op>.003:
            mask=g if op>=.9999 else g.point([int(v*op) for v in range(256)])
            x=cx-g.width//2+round((1-enter)*24)
            ly=y+round((1-enter)*45-(1-out)*14)
            canvas.paste(col,(x,ly,x+g.width,ly+g.height),mask)
        y+=g.height+(gap[j] if j<len(gap) else 0)
    fade=min(smooth(t/.45),smooth((25.96-t)/.96))
    return canvas if fade>=1 else canvas.point([int(v*fade) for v in range(256)]*3)
TIMES=[1.9,4.7,8.35,12.05,14.55,18.1,20.05,23.7]
if __name__=='__main__' and sys.argv[1]=='proof':
    for i,t in enumerate(TIMES):frame(round(t*25)).resize((960,540),Image.Resampling.LANCZOS).save(O/f'proof{i}.jpg',quality=93)
elif __name__=='__main__':
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','3840x2160','-r','25','-i','-','-vf','scale=out_color_matrix=bt709,format=yuv420p,setsar=1','-an','-c:v','libx264','-threads','2','-preset','ultrafast','-b:v','40M','-maxrate','44M','-bufsize','44M','-g','50','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',str(O/'podium-4k.mp4')]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for f in range(650):p.stdin.write(frame(f).tobytes())
    p.stdin.close();assert p.wait()==0
