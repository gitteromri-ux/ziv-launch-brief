from pathlib import Path
import re,sys,math,subprocess
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
cv2.setNumThreads(1)
D=Path(__file__).parent; O=Path('/tmp/ziv'); O.mkdir(exist_ok=True)
W,H=3840,2160
F=str(D/'type/FrankRuhlLibre.ttf')
rows=[r.split('|')[3].strip() for r in (D/'README.md').read_text().splitlines() if re.match(r'^\| (Opening|[1-6]|Closing) \|',r)]
assert len(rows)==8
title=rows[0].split(': ')[1].split(' / ')[0]
cards=[rows[0].split(': ')[1].split(' / ')]+[x.split(' / ') for x in rows[1:6]]+[[rows[6].split(' (')[0]],[rows[7].split(', with')[0],rows[7].split('readable: ')[1].split(' Fade')[0]]]
assert sum('ישראל זיו' in l for c in cards for l in c)==1
T=[0,3.24,6.24,10.76,13.24,15.76,18.76,21.24,26]
a=cv2.imread(str(D/'materials/cover-front.jpg'),cv2.IMREAD_GRAYSCALE)
def sm(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def grade(a):return np.interp(a,[0,20,45,75,105,145,185,225,255],[10,17,30,49,68,88,111,135,156]).astype('uint8')
# The only visible landscape is from the supplied photograph, below the printed lettering.
def scenic():
    crop=a[1930:];cw=round(W*1.065);layer=cv2.resize(crop,(cw,round(crop.shape[0]*cw/a.shape[1])),interpolation=cv2.INTER_CUBIC)
    layer=layer[:,(cw-W)//2:(cw-W)//2+W]
    top=458
    sky=cv2.resize(a[905:1940,1650:],(W,top+200),interpolation=cv2.INTER_CUBIC)
    sky=cv2.GaussianBlur(sky,(0,0),17)
    b=np.empty((H,W),np.uint8);b[:top+200]=sky;b[top+200:]=layer[200:H-top]
    m=sm(np.arange(200)/199)[:,None]
    b[top:top+200]=sky[-200:]*(1-m)+layer[:200]*m
    x=np.linspace(-1,1,W)[None,:];y=np.linspace(-1,1,H)[:,None]
    shadow=1-.19*x*x-.095*y*y-.30*np.exp(-((y+.03)/.41)**2-(x/.82)**4)
    return (grade(b)*shadow+4).astype('uint8')
bg=scenic()
# Subpixel atmospheric drift; the flag's pole edge is pinned. The figure, barrel
# and vehicle are outside both deformation masks and undergo camera motion only.
ry,rx=np.mgrid[0:1460,0:3840].astype('float32')
cloud=(1-sm((ry-530)/280)).astype('float32')
u=(rx+124)/7.96; v=(ry-458)/7.96+403.6
wind=(np.exp(-(((u-72)/23)**2+((v-498)/20)**2)*1.5)*sm((v-u-374)/27)).astype('float32')
def atmosphere(t):
    part=bg.copy()
    phase=t*.80
    mx=rx+cloud*(4.4*math.sin(t*.14))+wind*(3.25*math.sin(phase))
    my=ry+cloud*(1.9*math.sin(t*.22))+wind*(2.15*math.sin(phase+.42))
    part[:1460]=cv2.remap(bg,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return part
def glyph(s,size,maxw):
    while True:
        ft=ImageFont.truetype(F,int(size)); box=ft.getbbox(s,direction='rtl',language='he')
        w,h=box[2]-box[0],box[3]-box[1]
        if w<=maxw:break
        size-=1
    im=Image.new('L',(w,h));ImageDraw.Draw(im).text((-box[0],-box[1]),s,font=ft,fill=255,direction='rtl',language='he')
    return np.array(im)
glyphs=[]
for i,lines in enumerate(cards):
    sizes=([172,77] if i==0 else [199,89] if i==7 else [226] if i==6 else [171]*len(lines))
    glyphs.append([glyph(l,s,1330 if i==0 else 2895) for l,s in zip(lines,sizes)])
def paste(b,m,x,y,alpha):
    h,w=m.shape;v=b[y:y+h,x:x+w]; v[:]=cv2.addWeighted(v,1, m,0,0) if alpha==0 else (v+(240-v.astype('float32'))*(m.astype('float32')*(alpha/255))).astype('uint8')
# A restrained photographic jacket: re-typeset because the original includes red and a second author credit.
def jacket():
    w,h=1440,1980
    g=cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA)
    clean=cv2.GaussianBlur(cv2.resize(a[:2020,1640:],(w,round(h*.53))),(0,0),14)
    n=round(h*.53); m=sm(np.arange(78)/77)[:,None];g[:n-78]=clean[:-78];g[n-78:n]=clean[-78:]*(1-m)+g[n-78:n]*m
    g=grade(g);xx=np.arange(w)[None,:];yy=np.arange(h)[:,None]
    g=np.clip(g*.82+5+12*np.exp(-((xx-16)/8)**2)-9*np.exp(-((xx-31)/8)**2)+3*(1-yy/h),0,255).astype('uint8')
    g[:,0:2]=95;g[:2,:]=84;g[:,-3:]=48
    x=(W-w)//2;y=(H-h)//2
    X=np.linspace(-1,1,W)[None,:];Y=np.linspace(-1,1,H)[:,None]
    b=(10+23*np.exp(-2.2*(X+.18)**2-1.6*(Y+.12)**2)).astype('uint8')
    b[y:y+h,x:x+w]=g
    return b
book=jacket()
U=np.arange(256,dtype=float); cb=np.interp(U,[0,12,35,75,135,200,240,255],[128,134,141,143,140,132,128,128]).astype('uint8');cr=np.interp(U,[0,12,35,75,135,200,240,255],[128,124,119,116,117,124,128,128]).astype('uint8')
def planes(b):
    smol=cv2.resize(b,(W//2,H//2),interpolation=cv2.INTER_AREA);return 16+(b.astype(np.uint16)*219//255).astype('uint8'),cv2.LUT(smol,cb),cv2.LUT(smol,cr)
def make(f):
    t=f/25;i=min(7,np.searchsorted(T,t,side='right')-1);q=t-T[i];end=T[i+1]-t
    z=1.008+.038*t/26
    m=np.float32([[z,0,(1-z)*W*.43+7*math.sin(t/11)],[0,z,(1-z)*H*.72]])
    b=cv2.warpAffine(atmosphere(t),m,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    if t<3.52:
        z2=.978+.019*sm(t/3.5)
        cover=cv2.warpAffine(book,np.float32([[z2,0,(1-z2)*W/2],[0,z2,(1-z2)*H/2]]),(W,H),borderMode=cv2.BORDER_REPLICATE)
        b=cv2.addWeighted(b,1-sm((3.52-t)/.55),cover,sm((3.52-t)/.55),0)
    gs=glyphs[i];gap=52 if i in (0,7) else 47
    y=(H-sum(g.shape[0] for g in gs)-gap*(len(gs)-1))//2
    for j,g in enumerate(gs):
        on=sm((q-j*.105)/(.54 if i==0 else .44));off=1 if i==7 else sm((end-.017-(len(gs)-1-j)*.045)/.245)
        alpha=on*off
        if alpha>.0001:paste(b,g,(W-g.shape[1])//2+round(10*(1-on)),y+round(32*(1-on)-13*(1-off)),alpha)
        y+=g.shape[0]+gap
    fade=min(sm(t/.52),sm((25.96-t)/.96))
    if fade<1:b=cv2.convertScaleAbs(b,alpha=fade)
    return b
def still(b,p):
    yy,uu,vv=planes(b); raw=b''.join(x.tobytes() for x in (yy,uu,vv))
    subprocess.run(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','yuv420p','-s','3840x2160','-colorspace','bt709','-i','-','-frames:v','1','-q:v','2',str(p)],input=raw,check=True)
if __name__=='__main__':
    times=[2,4.7,8.35,12.05,14.55,17.4,20.05,23.7]
    if sys.argv[1]=='stills':
        for i,t in enumerate(times):still(make(round(25*t)),O/f'card-{i:02}.jpg')
        g=glyph(title,225,1800);strip=cv2.resize(bg[600:1040],(2304,256));paste(strip,g,(2304-g.shape[1])//2,(256-g.shape[0])//2,1)
        rgb=np.stack([np.interp(strip,[0,50,115,240],[5,33,90,242]),np.interp(strip,[0,50,115,240],[10,49,114,242]),np.interp(strip,[0,50,115,240],[18,68,136,242])],axis=-1).astype('uint8');Image.fromarray(rgb).save(O/'elevator-strip.jpg',quality=97,subsampling=0)
    else:
        args=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','yuv420p','-s','3840x2160','-r','25','-i','-','-an','-c:v','libx264','-threads','2','-preset','ultrafast','-crf','13','-maxrate','80M','-bufsize','120M','-g','50','-color_range','tv','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',str(O/'podium-4k.mp4')]
        i=args.index('-crf');j=args.index('-g')
        args[i:j]=['-b:v','48M','-minrate','48M','-maxrate','48M','-bufsize','48M','-x264-params','nal-hrd=cbr']
        pr=subprocess.Popen(args,stdin=subprocess.PIPE)
        for f in range(650):
            for plane in planes(make(f)):pr.stdin.write(memoryview(plane))
        pr.stdin.close();assert pr.wait()==0
