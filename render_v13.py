# Lobby v13: built from render_v12.py. Clean whole-line RTL reveals, each sentence once,
# book-style condensed bold type, book red, drifting clouds (heavier toward Israel),
# "הדוברים" headline, animated power-numbers slide, consistent Ziv Koren credit.
import sys, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
cv2.setNumThreads(1)
R='/workspace/israel-ziv-launch/'
W,H=1920,1080
OUT=sys.argv[1]; FPS=24
NOTO=R+'fonts/NotoSansHebrew-VF.ttf'
WHT=(246,243,238); RED=(238,50,39); BLUE=(88,132,230)
def font(sz,wg=600,wd=62):
    f=ImageFont.truetype(NOTO,int(round(sz)),layout_engine=ImageFont.Layout.RAQM)
    f.set_variation_by_axes([wg,wd]); return f
def cl01(x): return min(max(x,0.0),1.0)
def smooth(x): x=cl01(x); return x*x*(3-2*x)
def eo(x): x=cl01(x); return 1-(1-x)**3
# ---------------- timeline (seconds)
T_OPEN=(0.0,5.6)
QS=[ # (lines, red words, blue words, start, end)
 (['"שבעה באוקטובר לא נולד','בליל שישה באוקטובר."'],{'"שבעה','באוקטובר'},set(),5.6,9.6),
 (['"המדינה, שבנתה מודיעין מהנחשבים בעולם,','קיבלה את הבשורה','על המלחמה הקשה בתולדותיה בווטסאפ."'],{'על','המלחמה','הקשה','בתולדותיה','בווטסאפ."'},set(),9.6,15.0),
 (['"מרוב שפחדנו ממלחמות,','בנינו את המלחמה הבאה"'],{'המלחמה','הבאה"'},set(),15.0,19.0),
 (['"הלכידות הישראלית לא מתה,','היא הופקרה."'],{'היא','הופקרה."'},set(),19.0,23.0),
 (['"ביום שבו קרסה ישראל הרשמית','גם קמה, בתוך שעות,','עוד ישראל אמיתית."'],set(),{'ישראל'},23.0,28.6),
]
T_SPK=(28.6,37.6)      # was 27.0-41.0 (14.0 s) in v12; now 9.0 s
T_NUM=(37.6,44.6)
T_CL=(44.6,48.6)
TEND=T_CL[1]; N=int(round(TEND*FPS))
NA,NB=(int(sys.argv[2]),int(sys.argv[3])) if len(sys.argv)>3 else (0,N)
T_FLAG=QS[4][3]+1.2    # flag footage enters during the Israel quote
# ---------------- text helpers
def shadow_rgba(lay,sig=12,op=0.85,halo=None):
    a=lay[...,3]/255.0
    sh=cv2.GaussianBlur(a,(0,0),sig)*op
    if halo: sh=np.maximum(sh,cv2.GaussianBlur(a,(0,0),halo[0])*halo[1])
    out_a=a+sh*(1-a)
    out=np.zeros_like(lay); out[...,:3]=np.where(out_a[...,None]>1e-4,lay[...,:3]*a[...,None]/np.maximum(out_a[...,None],1e-4),0)
    out[...,3]=out_a*255; return out
def line_layer(words,f,y_top,red,blue):
    sp=f.getlength(' ')
    ws=[f.getlength(w,direction='rtl') for w in words]; tot=sum(ws)+sp*(len(words)-1)
    lay=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(lay)
    bb=f.getbbox('ה',direction='rtl'); x=(W+tot)/2
    for w,wl in zip(words,ws):
        x-=wl; c=RED if w in red else BLUE if w in blue else WHT
        d.text((x,y_top-bb[1]),w,font=f,fill=c+(255,),direction='rtl',language='he')
        x-=sp
    return np.asarray(lay).astype(np.float32),tot
CAP=0.068
def build_quote(lines,red,blue):
    sz=200; f=font(sz,640); capr=(lambda b:(b[3]-b[1])/sz)(f.getbbox('ה',direction='rtl'))
    size=H*CAP/capr
    while True:
        fw=font(size,640); fr=font(size,860)
        def wid(L): return sum((fr if w in red else fw).getlength(w,direction='rtl') for w in L.split(' '))+fw.getlength(' ')*(len(L.split(' '))-1)
        if max(wid(L) for L in lines)<=0.84*W: break
        size*=0.97
    cp=size*capr; pitch=cp*1.85; block=pitch*(len(lines)-1)+cp; y=(H-block)/2
    items=[]
    for li,L in enumerate(lines):
        words=L.split(' ')
        # draw with per-word font weight (red words heavier, like the cover)
        sp=fw.getlength(' '); ws=[(fr if w in red else fw).getlength(w,direction='rtl') for w in words]
        tot=sum(ws)+sp*(len(words)-1)
        lay=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(lay); bb=fw.getbbox('ה',direction='rtl'); x=(W+tot)/2
        for w,wl in zip(words,ws):
            x-=wl; c=RED if w in red else BLUE if (w in blue and li==len(lines)-1) else WHT
            d.text((x,y-bb[1]),w,font=(fr if w in red else fw),fill=c+(255,),direction='rtl',language='he'); x-=sp
        a=shadow_rgba(np.asarray(lay).astype(np.float32),sig=H*0.010,op=0.9,halo=(H*0.03,0.55))
        items.append(dict(rgba=a,x0=(W-tot)/2,x1=(W+tot)/2,y=y,cp=cp))
        y+=pitch
    return items
def reveal_mask(x0,x1,p,soft=140):
    # right-to-left soft wipe across the line's own extent: p=0 hidden, p=1 fully shown
    edge=x1-(x1-x0+soft)*p+soft*0.0
    xs=np.arange(W,dtype=np.float32)
    return np.clip((xs-edge)/soft+0.0,0,1)[None,:,None] if p<1 else None
def comp(fr,rgba,alpha,mask=None,rows=None):
    if alpha<=0.002: return
    a=rgba[...,3:4]/255.0*alpha
    if mask is not None: a=a*mask
    fr[:]=fr*(1-a)+rgba[...,:3]*a
# ---------------- opening lettering (cut from the cover art; exact book letters)
sys.path.insert(0,R+'work')
import v9e_lib as EL
def open_items():
    ims=[EL.title_row(150),EL.rsz(EL.cut('doch'),74/EL.cut('doch').shape[0]),EL.name_row(56,0.78)]
    gaps=[36,44]; y=H*0.10; out=[]
    for li,im in enumerate(ims):
        big=np.zeros((H,W,4),np.float32); h,w=im.shape[:2]; x=int(round((W-w)/2)); yy=int(round(y))
        big[yy:yy+h,x:x+w]=im
        out.append(dict(rgba=shadow_rgba(big,sig=H*0.010,op=0.8),x0=x,x1=x+w)); y+=h+(gaps[li] if li<2 else 0)
    return out
OPEN=open_items()
QITEMS=[build_quote(*q[:3]) for q in QS]
# ---------------- speakers lineup with headline (names/titles verbatim from speakers-program-poster.pdf, as in v12)
LINEUP=[('מר אהוד אולמרט',['ראש ממשלת ישראל ה-12']),
 ('רא״ל (במיל׳) גבי אשכנזי',['הרמטכ״ל ה-19 של צה״ל ושר החוץ לשעבר']),
 ('מר ראובן ריבלין',['נשיא המדינה ה-10']),
 ('אלוף (במיל׳) ישראל זיו',['ראש אגף המבצעים בצה״ל לשעבר ומחבר הספר','שיחה עם יואב לימור, עיתונאי ערוץ 12']),
 ('גב׳ אילה פרוקצ׳יה',['שופטת בית המשפט העליון בדימוס']),
 ('אלוף (במיל׳) איציק בן ישראל',['ראש מחלקת המחקר בלמד״ן וחה״כ לשעבר;','פרופ׳ אמריטוס, אוניברסיטת תל אביב']),
 ('עו״ד בנצי ליברמן',['ראש המועצה האזורית שומרון, יו״ר מועצת יש״ע,','ראש מנהלת תנופה ויו״ר רמ״י לשעבר']),
 ('פרופ׳ קרין נהון',['דיקנית בית ספר סמי עופר לתקשורת,','אוניברסיטת רייכמן']),
 ('מאיה להט-קרמן',['הוצאת כנרת-זמורה']),
 ('הרב יצחק שפירא',[])]
def build_lineup():
    NS,TS_=44,29; fN=font(NS,720,80); fT=font(TS_,460,80); fHd=font(96,880,62)
    colw=600; gapc=80; xR=1830
    cols=[LINEUP[:5],LINEUP[5:]]
    nh=NS*1.40; th=TS_*1.48; sg=24
    def colheight(c): return sum(nh+th*len(t)+sg for _,t in c)-sg
    ch=max(colheight(c) for c in cols)
    hd_h=96*0.72; hd_gap=56
    total=hd_h+hd_gap+ch; top=(H-total)/2
    head=Image.new('RGBA',(W,H),(0,0,0,0)); dh=ImageDraw.Draw(head)
    bb=fHd.getbbox('ה',direction='rtl'); wH=fHd.getlength('הדוברים',direction='rtl')
    dh.text((xR-wH,top-bb[1]),'הדוברים',font=fHd,fill=RED+(255,),direction='rtl',language='he')
    hb=top+(bb[3]-bb[1])
    rule_y=hb+22
    body=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(body)
    y0=top+hd_h+hd_gap; xs=[xR,xR-colw-gapc]
    for ci,c in enumerate(cols):
        y=y0; xr=xs[ci]
        for nm,tl in c:
            wN=fN.getlength(nm,direction='rtl'); assert wN<=colw,(nm,wN)
            d.text((xr-wN,y),nm,font=fN,fill=WHT+(255,),direction='rtl',language='he'); yy=y+nh
            for l in tl:
                wT=fT.getlength(l,direction='rtl'); assert wT<=colw,(l,wT)
                d.text((xr-wT,yy),l,font=fT,fill=(226,221,214,255),direction='rtl',language='he'); yy+=th
            y=yy+sg
    xd=xR-colw-gapc/2; d.line([(xd,y0),(xd,y0+ch)],fill=(246,243,238,80),width=2)
    x_left=xR-2*colw-gapc
    panel=(x_left-70,top-60,xR+70,y0+ch+60)
    H_=shadow_rgba(np.asarray(head).astype(np.float32),sig=10,op=0.8)
    B_=shadow_rgba(np.asarray(body).astype(np.float32),sig=8,op=0.8)
    return H_,B_,panel,(x_left,xR,rule_y),wH
SPK_HEAD,SPK_BODY,SPK_PANEL,SPK_RULE,SPK_HW=build_lineup()
_pm=np.zeros((H,W),np.float32); px0,py0,px1,py1=[int(v) for v in SPK_PANEL]; _pm[py0:py1,px0:px1]=1
SPK_PANEL_A=(cv2.GaussianBlur(_pm,(0,0),40)*0.66)[...,None]
# ---------------- power numbers (figures as confirmed in v12 / commit 2334dd5)
NUMS=[('כ־',100,'','מרואיינים'),('',300,'+','שעות ראיונות'),('כ־',700,'','ציטוטים ועדויות'),('',22,'','פרקים')]  # right-to-left order
fNum=font(150,860,62); fLab=font(40,560,80); fTitle=font(46,700,80)
COLX=[W/2+3*W*0.105*1.0, W/2+W*0.105, W/2-W*0.105, W/2-3*W*0.105]
COLX=[1560,1120,800,360]
COLX=[W*0.5+W*0.345, W*0.5+W*0.115, W*0.5-W*0.115, W*0.5-W*0.345]
NUM_BASE=H*0.56
_nb=fNum.getbbox('0'); NUM_H=_nb[3]-_nb[1]
def num_text(pre,v,suf): return (pre+str(v)+suf)
def draw_numbers(t):
    lay=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(lay)
    s=T_NUM[0]
    # title + red rule
    ta=smooth((t-(s+0.3))/0.6)
    if ta>0:
        tw=fTitle.getlength('דו״ח חקירה אישי ולאומי',direction='rtl'); bb=fTitle.getbbox('ה',direction='rtl')
        d.text(((W-tw)/2,H*0.20-bb[1]+(1-eo((t-(s+0.3))/0.8))*18),'דו״ח חקירה אישי ולאומי',font=fTitle,fill=WHT+(int(255*ta),),direction='rtl',language='he')
    rl=eo((t-(s+0.5))/0.9)
    if rl>0:
        half=160*rl; d.rectangle([W/2-half,H*0.20+64,W/2+half,H*0.20+67],fill=RED+(255,))
    for i,(pre,v,suf,lab) in enumerate(NUMS):
        st=s+0.7+0.28*i; cx=COLX[i]
        # vertical hairline dividers grow from the middle (between columns)
        if i<3:
            g=eo((t-(s+0.5+0.15*i))/0.9)
            if g>0:
                xd=(COLX[i]+COLX[i+1])/2; hh=150*g
                d.line([(xd,NUM_BASE-hh),(xd,NUM_BASE+hh*0.55)],fill=(246,243,238,int(90*g)),width=2)
        p=eo((t-st)/0.9)
        if p<=0: continue
        cnt=eo((t-st)/1.9); val=int(round(v*cnt))
        final=num_text(pre,v,suf); cur=num_text(pre,val,suf)
        direc='ltr' if suf=='+' or pre=='' else 'rtl'
        fw=fNum.getlength(final,direction=direc); xr=cx+fw/2
        cw=fNum.getlength(cur,direction=direc)
        rise=(1-p)*NUM_H*0.9
        # number on its own layer so it can be clipped at the baseline (rises from behind a line)
        nl=Image.new('RGBA',(W,H),(0,0,0,0)); dn=ImageDraw.Draw(nl)
        dn.text((xr-cw,NUM_BASE-_nb[3]+rise),cur,font=fNum,fill=WHT+(255,),direction=direc,language='he')
        na=np.array(nl); na[int(NUM_BASE)+4:,:,3]=0; na[...,3]=(na[...,3]*smooth((t-st)/0.5)).astype(np.uint8)
        lay.alpha_composite(Image.fromarray(na))
        # red bar draws right-to-left under the number
        bl=eo((t-(st+0.35))/0.7)
        if bl>0:
            bw=110*bl; d.rectangle([cx+55-bw,NUM_BASE+24,cx+55,NUM_BASE+30],fill=RED+(255,))
        la=smooth((t-(st+0.6))/0.6)
        if la>0:
            lw=fLab.getlength(lab,direction='rtl'); bb=fLab.getbbox('מ',direction='rtl')
            d.text((cx-lw/2,NUM_BASE+58-bb[1]+(1-eo((t-(st+0.6))/0.7))*14),lab,font=fLab,fill=(236,231,224,int(255*la)),direction='rtl',language='he')
    a=np.asarray(lay).astype(np.float32)
    return shadow_rgba(a,sig=10,op=0.85)
# ---------------- credit (Ziv Koren photographed the cover image all backgrounds come from)
def build_credit():
    lay=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(lay)
    d.text((W-58,H-40),'צילום: זיו קורן',font=font(25,520,80),fill=(236,232,226,205),anchor='rs',direction='rtl',language='he')
    return shadow_rgba(np.asarray(lay).astype(np.float32),sig=4,op=0.9)
CRED=build_credit()
# ---------------- backgrounds (reused from v12: same footage, same book cloud colour)
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
rv=np.sqrt(((xx-W/2)/(W*0.62))**2+((yy-H/2)/(H*0.62))**2)
VIG=np.clip(1-0.80*np.clip(rv-0.35,0,1)**1.3,0,1)[...,None].astype(np.float32)
_gy=np.linspace(0,1,H)[:,None,None].astype(np.float32)
TINT=(np.array([0.93,0.94,1.08],np.float32)*(1-_gy)+np.array([1.13,0.99,0.87],np.float32)*_gy)
def grade_dark(f):
    g=f/255.0; l=g.mean(-1,keepdims=True); g=l+(g-l)*0.60
    g=np.clip(g*0.95,0,1)**1.40
    return np.clip(g*TINT,0,1)*255*VIG
PLATE=np.asarray(Image.open(R+'materials/cover-front.jpg').convert('RGB').crop((0,1980,2460,3364)).resize((W,H),Image.LANCZOS)).astype(np.float32)
_l=PLATE.mean(-1,keepdims=True); PLATE=_l+(PLATE-_l)*0.56; PLATE=(np.clip(PLATE/255,0,1)**1.16*0.76*255).astype(np.float32)
PLATE=(PLATE*(1-0.22*np.exp(-(((xx-W/2)/(W*0.34))**2+((yy-H*0.30)/(H*0.22))**2)))[...,None]).astype(np.float32)
CLOSE=np.asarray(Image.open(R+'v9/ending_f_full_v10b.png').convert('RGB')).astype(np.float32)
if CLOSE.shape[:2]!=(H,W): CLOSE=cv2.resize(CLOSE,(W,H),interpolation=cv2.INTER_LANCZOS4)
_c=CLOSE; _txt=((_c[...,0]>170)&(_c[...,1]<110))|(_c.min(-1)>185)
CLOSE_TXT=cv2.GaussianBlur(cv2.dilate(_txt.astype(np.uint8),np.ones((9,9),np.uint8)).astype(np.float32),(0,0),3)[...,None]
LSKY=np.load(R+'work/covlut_sky.npy'); LSUN=np.load(R+'work/covlut_sun.npy')
def _lut(L,l): return np.stack([np.interp(l,L[:,0],L[:,k]) for k in (1,2,3)],-1).astype(np.float32)
_wy=np.clip((yy/H-0.10)/0.75,0,1)[...,None].astype(np.float32)
def bookclouds(fr,strength,bright):
    g=np.clip(fr/255.0,0,1); l=g.mean(-1)
    tgt=(_lut(LSKY,np.clip(l,0,0.84))*(1-_wy)+_lut(LSUN,np.clip(l,0,0.93))*_wy)*bright
    m=(np.clip(l*5,0,1)*(1-np.clip((l-0.85)*6,0,1)))[...,None]*strength
    return np.clip(g*(1-m)+tgt*m,0,1)*255
def flaggrade(f):
    g=f/255.0; l=g.mean(-1,keepdims=True); g=l+(g-l)*0.8
    g=np.clip(g,0,1)**1.42*0.93; g=g*TINT**0.5
    return np.clip(g,0,1)*255*VIG
# drifting cloud layer: real cloud texture taken from the flag footage's open sky, tiled, moving slowly
def _cloudtex():
    # real cloud texture from the cover photograph's open sky (Ziv Koren), tiled seamlessly and drifted
    f=np.asarray(Image.open(R+'materials/cover-front.jpg').convert('L')).astype(np.float32)/255.0
    sky=cv2.GaussianBlur(f[1950:2600,1150:2460],(0,0),2.0)
    sky=cv2.resize(sky,(1600,800),interpolation=cv2.INTER_CUBIC)
    hp=sky-cv2.GaussianBlur(sky,(0,0),60); hp=np.clip(hp/(hp.std()+1e-6),-2.5,2.5)
    t=np.concatenate([hp,hp[:,::-1]],1); t=np.concatenate([t,t[::-1]],0)   # seamless by mirroring
    lo=cv2.GaussianBlur(np.random.RandomState(3).rand(400,800).astype(np.float32),(0,0),40); lo=(lo-lo.mean())/(lo.std()+1e-6)
    lo=cv2.resize(lo,(t.shape[1],t.shape[0]),interpolation=cv2.INTER_CUBIC)
    return t.astype(np.float32),lo.astype(np.float32)
CT,CLO=_cloudtex()
SKYW=np.clip(1-(yy/H-0.15)/0.75,0.15,1)[...,None]
def heavy(t):
    # 0 at the first quote -> builds through quotes 3-4 -> 1.0 at the Israel quote, stays through speakers, eases for numbers/close
    return 0.15+0.85*smooth((t-12.0)/12.0)-0.45*smooth((t-T_NUM[0])/2.0)
def drift(fr,t,amt=1.0,exclude=None):
    hv=heavy(t)
    ox=int(t*34)%(CT.shape[1]-W); oy=int(60+t*4)%(CT.shape[0]-H)
    a=CT[oy:oy+H,ox:ox+W]
    ox2=int(t*16+900)%(CLO.shape[1]-W); b=CLO[200:200+H,ox2:ox2+W]
    l=fr.mean(-1,keepdims=True)/255.0
    m=np.clip((l-0.04)*6,0,1)*SKYW*amt          # skip silhouettes / black
    if exclude is not None: m=m*(1-exclude)
    k=(0.10+0.10*hv)
    mod=1+k*a[...,None]+(0.10+0.16*hv)*b[...,None]-0.18*hv
    return np.clip(fr*(1+(mod-1)*m),0,255)
def reader(path,start):
    return subprocess.Popen(['ffmpeg','-loglevel','error','-ss',f'{max(start,0):.4f}','-i',path,'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
FS=W*H*3
BG=R+'v2/bg2.mp4'; FB=R+'v9/flagbg.mp4'
def camz(img,t,s,e,z0,z1,a0,b0,a1,b1):
    p=smooth((t-s)/(e-s)); z=z0+(z1-z0)*p; cx=(a0+(a1-a0)*p)*W; cy=(b0+(b1-b0)*p)*H
    cw,ch=W/z,H/z; cx=min(max(cx,cw/2),W-cw/2); cy=min(max(cy,ch/2),H-ch/2)
    M=np.float32([[z,0,-(cx-cw/2)*z],[0,z,-(cy-ch/2)*z]])
    return cv2.warpAffine(img,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
CAMQ=[(1.10,1.16,.46,.44,.40,.44),(1.00,1.06,.50,.52,.47,.52),(1.05,1.12,.47,.50,.44,.48),(1.08,1.14,.52,.46,.48,.47),(1.12,1.18,.44,.48,.42,.47)]
CAMF=(1.30,1.40,.50,.36,.50,.44)
QSCRIM=(0.42*np.exp(-(((xx-W/2)/(W*0.40))**2+((yy-H/2)/(H*0.26))**2)))[...,None].astype(np.float32)
bp=None; last=None; fp=None; lastf=None
enc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','24','-i','-',
 '-c:v','libx264','-preset','medium','-crf','17','-pix_fmt','yuv420p','-profile:v','high','-movflags','+faststart',OUT],stdin=subprocess.PIPE)
for n in range(NA,NB):
    t=n/FPS
    # ---- background
    need_dark=QS[0][3]-0.6<=t<T_FLAG+0.8
    need_flag=t>=T_FLAG-0.2 and t<T_CL[0]+1.0
    darkbg=flagbg=None
    if need_dark:
        if bp is None: bp=reader(BG,t-QS[0][3]+0.6)
        raw=bp.stdout.read(FS)
        if len(raw)==FS: last=np.frombuffer(raw,np.uint8).reshape(H,W,3).astype(np.float32)
        qi=max([i for i,q in enumerate(QS) if t>=q[3]-0.6] or [0])
        q=QS[qi]; darkbg=bookclouds(grade_dark(camz(last,t,q[3]-0.6,q[4],*CAMQ[qi])),0.85,0.95)
    if need_flag:
        if fp is None: fp=reader(FB,t-T_FLAG+0.2)
        raw=fp.stdout.read(FS)
        if len(raw)==FS: lastf=np.frombuffer(raw,np.uint8).reshape(H,W,3).astype(np.float32)
        flagbg=bookclouds(flaggrade(camz(lastf,t,T_FLAG,T_NUM[1],*CAMF)),0.80,1.05)
    if t<T_OPEN[1]:
        pp=t/T_OPEN[1]; z=1.0+0.05*pp; cw,ch=W/z,H/z; cx=W/2+(pp-0.5)*W*0.015; cy=H/2
        M=np.float32([[z,0,-(cx-cw/2)*z],[0,z,-(cy-ch/2)*z]])
        fr=drift(cv2.warpAffine(PLATE,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT),t,0.8)*VIG
        if t>T_OPEN[1]-0.6 and darkbg is not None:
            w_=smooth((t-(T_OPEN[1]-0.6))/0.6); fr=fr*(1-w_)+drift(darkbg,t)*w_
    elif t<T_FLAG:
        fr=drift(darkbg,t)
    elif t<T_SPK[0]:
        w_=smooth((t-T_FLAG)/0.8); fr=drift(darkbg,t)*(1-w_)+drift(flagbg,t)*w_ if darkbg is not None and w_<1 else drift(flagbg,t)
    elif t<T_NUM[0]:
        fr=drift(flagbg,t)
    elif t<T_CL[0]:
        fr=drift(flagbg,t)*(1-0.30*smooth((t-T_NUM[0])/0.6))
    else:
        pc=cl01((t-T_CL[0])/(T_CL[1]-T_CL[0])); z=1.0+0.025*smooth(pc); cw,ch=W/z,H/z
        M=np.float32([[z,0,-(W/2-cw/2)*z],[0,z,-(H/2-ch/2)*z]])
        cf=drift(cv2.warpAffine(CLOSE,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT),t,0.9,cv2.warpAffine(CLOSE_TXT,M,(W,H))[...,None])
        a=smooth((t-T_CL[0])/0.9)
        prev=drift(flagbg,t)*0.70 if flagbg is not None else cf*0
        fr=cf*a+prev*(1-a)
    # ---- text
    if t<T_OPEN[1]:
        ex=1-smooth((t-(T_OPEN[1]-0.6))/0.5)
        for j,(it,dt) in enumerate(zip(OPEN,(0.6,2.3,2.9))):
            p=smooth((t-dt)/(1.1 if j==0 else 0.8))
            if p<=0: continue
            comp(fr,it['rgba'],min(1,p*1.6)*ex,reveal_mask(it['x0'],it['x1'],p,220 if j==0 else 140))
    for qi,(q,items) in enumerate(zip(QS,QITEMS)):
        s,e=q[3],q[4]
        if not (s-0.1<=t<=e+0.05): continue
        sc=smooth((t-s)/0.5)*(1-smooth((t-(e-0.5))/0.5))
        fr[:]=fr*(1-QSCRIM*sc)
        ex=1-smooth((t-(e-0.55))/0.5)
        for li,it in enumerate(items):
            st=s+0.25+0.42*li; p=smooth((t-st)/0.75)
            if p<=0: continue
            comp(fr,it['rgba'],min(1,p*1.5)*ex,reveal_mask(it['x0'],it['x1'],p,180))
    if T_SPK[0]-0.1<=t<=T_SPK[1]+0.05:
        s,e=T_SPK
        sc=smooth((t-s)/0.5)*(1-smooth((t-(e-0.5))/0.5)); fr[:]=fr*(1-SPK_PANEL_A*sc)
        ex=1-smooth((t-(e-0.5))/0.45)
        hp=smooth((t-(s+0.15))/0.6)
        xr=SPK_RULE[1]; comp(fr,SPK_HEAD,min(1,hp*1.5)*ex,reveal_mask(xr-SPK_HW,xr,hp,120))
        rl=eo((t-(s+0.4))/0.8)
        if rl>0 and ex>0:
            x_left,xR,ry=SPK_RULE; xl=xR-(xR-x_left)*rl
            fr[int(ry):int(ry)+3,int(xl):int(xR)]=fr[int(ry):int(ry)+3,int(xl):int(xR)]*(1-ex)+np.array(RED,np.float32)*ex
        bpp=smooth((t-(s+0.55))/0.7); comp(fr,SPK_BODY,bpp*ex)
    if T_NUM[0]<=t<=T_NUM[1]+0.05:
        ex=1-smooth((t-(T_NUM[1]-0.45))/0.45)
        comp(fr,draw_numbers(t),ex)
    comp(fr,CRED,smooth((t-1.2)/1.0))
    g=1.0
    if t<0.4: g=smooth(t/0.4)
    if t>=TEND-1.0: g=1-smooth((t-(TEND-1.0))/0.9)
    enc.stdin.write(np.clip(fr*g,0,255).astype(np.uint8).tobytes())
enc.stdin.close(); enc.wait(); print('done',OUT,NA,NB,file=sys.stderr)
