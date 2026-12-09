"""Revised full-size screens only. Title masks are taken from the publisher's jacket."""
from pathlib import Path
import re,sys,subprocess
import numpy as np, cv2
from PIL import Image,ImageFont,ImageDraw,ImageFilter,ImageOps
cv2.setNumThreads(1)
D=Path(__file__).parent; O=Path('/tmp/ziv-main-v3'); O.mkdir(exist_ok=True)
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
 ['המדינה, שבנתה מודיעין מהנחשבים בעולם,','קיבלה את הבשורה על המלחמה','הקשה בתולדותיה בווטסאפ.'],
 ['מרוב שפחדנו ממלחמות,','בנינו את המלחמה הבאה'],
 ['הלכידות הישראלית לא מתה,','היא הופקרה.'],
 ['ביום שבו קרסה ישראל הרשמית','גם קמה, בתוך שעות,','עוד ישראל אמיתית.'],
 ['כך נפלנו','כך נקום.'],
 ['כך נפלנו כך נקום','דו״ח חקירה אישי ולאומי של אלוף (במיל׳)','ישראל זיו.']]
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
sizes=[[0,0,195],[390,266],[213,249,277],[300,320],[278,425],[248,263,348],[0,0],[0,170,0]]
weights=[[0,0,580],[730,600],[640,640,750],[680,740],[675,775],[660,620,740],[0,0],[0,600,0]]
redrows=[(0,), (), (), (), (), (), (0,), ()]
namepart=cover[round(338/800*3827):round(404/800*3827),round(49/514*2460):round(270/514*2460)].min(axis=2)
author=Image.fromarray(np.uint8(np.clip((namepart.astype('float32')-157)/91,0,1)*255));author=author.crop(author.getbbox())
BLUE=(146,203,255)
groups=[]
for i,ls in enumerate(quotes):
    group=[]
    for j,s in enumerate(ls):
        if i==7 and j==0:
            # One RTL line, with the original title lettering. Independently coloured at paint time.
            lft=titlemask(1,7,False);rgt=titlemask(0,7,False)
            gap=102;h0=max(lft.height,rgt.height);closing_split=lft.width+gap
            im=Image.new('L',(closing_split+rgt.width,h0));im.paste(lft,(0,h0-lft.height));im.paste(rgt,(closing_split,0))
        elif i==7 and j==2:
            h0=228;aw=round(author.width*h0/author.height);im=Image.new('L',(aw+55,h0));im.paste(author.resize((aw,h0),Image.Resampling.LANCZOS),(55,0));ImageDraw.Draw(im).rectangle((4,h0-29,32,h0-1),fill=255)
        else:
            im=titlemask(j,i,i==6 and j==1) if i in (0,6) and j<2 else fontmask(s,sizes[i][j],weights[i][j],3200)
        group.append((im,BLUE if (i,j)==(5,2) else R if j in redrows[i] else WHITE))
    groups.append(group)
shadows=[[ImageOps.expand(g,22).filter(ImageFilter.GaussianBlur(12)).point(lambda p:int(p*.76)) for g,col in group] for group in groups]
# Landscape comes from below every printed letter. Sky extension samples blank sky only.
top=320; ph=cv2.resize(cover[1930:],(W,round((cover.shape[0]-1930)*W/cover.shape[1])),interpolation=cv2.INTER_CUBIC)
sky=cv2.resize(cover[940:1930,1660:],(W,top+220));sky=cv2.GaussianBlur(sky,(0,0),16)
pic=np.empty((H,W,3),np.uint8);pic[:top+220]=sky;pic[top+220:]=ph[220:H-top]
m=smooth(np.arange(220)/219)[:,None,None];pic[top:top+220]=sky[-220:]*(1-m)+ph[:220]*m
# Bespoke print-like dark grade and a second exposure for the hopeful turn.
# A clean, uninterrupted 16:9 window into the actual cover photograph.
# The brightest cloud ribbons, flag and silhouette are all original pixels.
base=cv2.resize(cover[1936:3320,:],(1920,1080),interpolation=cv2.INTER_AREA).astype('float32')
Y=cv2.cvtColor(base,cv2.COLOR_RGB2GRAY)[:,:,None]
yy,xx=np.mgrid[0:1080,0:1920];X=xx/1920;Yp=yy/1080
flag=np.exp(-((X-.15)/.115)**2-((Yp-.295)/.25)**2)
side=.83+.17*np.exp(-((X-.18)/.32)**2)
vign=1-.065*((X-.5)*2)**2-.045*((Yp-.5)*2)**2
def grade(bright):
    contrast=smooth(Y/245)*255
    if bright:
        rgb=base*.82+contrast*.18
        # Selective photographic dodge opens the flag's folds without flattening its star.
        rgb=rgb*(.88+.57*flag)[:,:,None]+(8+23*flag)[:,:,None]*np.array([1.02,1.04,1.09])
    else:
        rgb=(base*.80+contrast*.20)*.69+np.array([5,5,10])
    # Local neutral burn under the words, leaving flag and clouds outside the type readable.
    rgb*= (1-.30*np.exp(-((X-.52)/.36)**4-((Yp-.5)/.32)**4))[:,:,None]
    rgb=rgb*(side*vign)[:,:,None]
    return cv2.resize(np.clip(rgb,0,255).astype('uint8'),(W,H),interpolation=cv2.INTER_CUBIC)
dark,light=grade(False),grade(True)
black=np.zeros((H,W,3),np.uint8)
T=[0,3.24,6.20,10.8,13.24,15.76,18.96,21.32,26]
gaps=[[36,98],[85],[50,70],[80],[82],[50,81],[44],[105,51]]
def frame(f):
    t=f/25;i=min(7,int(np.searchsorted(T,t,side='right')-1));q=t-T[i];left=T[i+1]-t
    # Three intentional typographic black-outs. The photograph returns with the people.
    photo=0. if i in (3,4) else 1.
    if i==2:photo*=smooth((left+.01)/.38)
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
    cx=W//2
    for j,(g,col) in enumerate(gs):
        delay=([0,.16,.60][j] if i==5 else j*(.105 if i==2 else .12))
        enter=smooth((q-delay)/(.49 if i in (0,5,7) else .32))
        out=1 if i==7 else smooth((left-.01-(len(gs)-1-j)*.025)/.19)
        op=enter*out
        if op>.003:
            mask=g if op>=.9999 else g.point([int(v*op) for v in range(256)])
            x=cx-g.width//2
            ly=y+round((1-enter)*45-(1-out)*14)
            if photo:
                shadow=shadows[i][j];shadow=shadow if op>.9999 else shadow.point([int(v*op) for v in range(256)])
                canvas.paste((12,10,16),(x-22,ly-17,x-22+shadow.width,ly-17+shadow.height),shadow)
            canvas.paste(col,(x,ly,x+g.width,ly+g.height),mask)
            if (i,j)==(7,0):
                rm=mask.crop((closing_split,0,g.width,g.height))
                canvas.paste(R,(x+closing_split,ly,x+g.width,ly+g.height),rm)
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
