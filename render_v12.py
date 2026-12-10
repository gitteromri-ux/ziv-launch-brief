import sys, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import uniform_filter1d
cv2.setNumThreads(2)
R='/workspace/israel-ziv-launch/'
W,H=(1920,1080) if sys.argv[1]=='hd' else (3840,2160)
OUT=sys.argv[2]; FPS=24; N=int(round(51.6*FPS))
NA,NB=(int(sys.argv[3]),int(sys.argv[4])) if len(sys.argv)>4 else (0,N)
FONT='/usr/share/fonts/truetype/sand-box/google/Frank Ruhl Libre/FrankRuhlLibre-VariableFont_wght.ttf'
SANS=R+'fonts/NotoSansHebrew-VF.ttf'
WHT=(242,238,230); QW=420; BLUE=(72,116,214); GOLD=BLUE; RED=(238,50,39)
BOOK=R+'fonts/NotoSansHebrew-VF.ttf'
def font(sz,wg=500,path=BOOK):
    f=ImageFont.truetype(path,int(sz),layout_engine=ImageFont.Layout.RAQM)
    try: f.set_variation_by_axes([wg,62.5])
    except Exception: pass
    return f
CAPR=(lambda b:(b[3]-b[1])/100)(font(100).getbbox('ה',direction='rtl'))
def shadowed(im,glow=None):
    a=np.array(im)[:,:,3]
    sh=Image.fromarray(a).filter(ImageFilter.GaussianBlur(H*0.010))
    base=np.zeros(a.shape+(4,),np.uint8); base[...,3]=(np.array(sh).astype(float)*0.75).astype(np.uint8)
    b=Image.fromarray(base,'RGBA')
    if glow:
        g=np.array(Image.fromarray(a).filter(ImageFilter.GaussianBlur(H*0.022))).astype(float)
        gl=np.zeros(a.shape+(4,),np.uint8); gl[...,:3]=glow; gl[...,3]=np.clip(g*0.85,0,255).astype(np.uint8)
        b.alpha_composite(Image.fromarray(gl,'RGBA'))
    b.alpha_composite(im); return np.asarray(b)
def bbox(arr,pad):
    ys,xs=np.nonzero(arr[...,3]>0)
    return max(ys.min()-pad,0),min(ys.max()+pad,arr.shape[0]),max(xs.min()-pad,0),min(xs.max()+pad,arr.shape[1])
def mkitem(full_w,full_c,line,idx,hl,clip_y,pad=None):
    pad=pad or int(H*0.05)
    y0,y1,x0,x1=bbox(full_c,pad)
    w=full_w[y0:y1,x0:x1].astype(np.float32); c=full_c[y0:y1,x0:x1].astype(np.float32)
    mb=uniform_filter1d(c,size=max(3,int(H*0.06)),axis=1)
    bl=cv2.GaussianBlur(c,(0,0),H*0.007)
    return dict(w=w,c=c,mb=mb,bl=bl,x=x0,y=y0,line=line,idx=idx,hl=hl,clip=clip_y,glow=None)
def build(lines,cap,maxw=0.86,pitch=1.95,QW=QW):
    scale=1.0
    while True:
        f=font(H*cap/CAPR*scale,QW); fh=f; fq=font(H*cap/CAPR*scale*1.25,QW); fL=font(H*cap/CAPR*scale,700); sp=f.getlength(' ')
        ws=[sum((fq if h=='q' else fL if h in ('redL','redB') else f).getlength(t,direction='rtl') for t,h in L)+sum((sp*0.3 if (h=='q' or (j+1<len(L) and L[j+1][1]=='q')) else sp) for j,(t,h) in enumerate(L[:-1])) for L in lines]
        if max(ws)<=maxw*W or scale<0.4: break
        scale*=0.97
    cp=H*cap*scale; p=cp*pitch; block=p*(len(lines)-1)+cp
    y=(H-block)/2; items=[]; linfo=[]
    bb=f.getbbox('ה',direction='rtl')
    K=0.0
    for li,(L,wl) in enumerate(zip(lines,ws)):
        x=(W+wl)/2-K*cp*0.5; linfo.append(((W+wl)/2,wl))
        ybase=y+cp
        for wi,(t,h) in enumerate(L):
            ff=fq if h=='q' else fL if h in ('redL','redB') else f; w=ff.getlength(t,direction='rtl'); x-=w
            c={'blue':BLUE,'red':RED,'redL':RED,'redB':RED}.get(h,WHT)
            yy=y-bb[1]
            if h=='q':
                qb=fq.getbbox('"'); yy+=bb[1]-qb[1]
            im=Image.new('RGBA',(W,H),(0,0,0,0)); ImageDraw.Draw(im).text((x,yy),t,font=ff,fill=c+(255,),direction='rtl')
            a=np.asarray(im).astype(np.float32)
            M=np.float32([[1,-K,K*ybase],[0,1,0]])
            a=cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            im=Image.fromarray(np.clip(a,0,255).astype(np.uint8),'RGBA')
            fc=shadowed(im)
            items.append(mkitem(fc,fc,li,wi,None if h=='q' else h,y+cp*1.6))
            nxt=L[wi+1][1] if wi+1<len(L) else None
            x-=sp*0.3 if (h=='q' or nxt=='q') else sp
        y+=p
    return items,linfo

# ---- opening: the cover's full lettering block, cut from the cover art (exact text + arrangement)
sys.path.insert(0,R+'work')
import v9e_lib as EL
def open_items_w():
    spec=[([('כך נפלנו',EL.RED),(' ',EL.WHT),('כך נקום',EL.WHT)],104,380,1240,0),
          ([('דו״ח חקירה אישי ולאומי',EL.WHT)],56,380,1000,0),
          ([('של אלוף (במיל׳) ישראל זיו',EL.WHT)],56,380,900,0)]
    ims=[EL.title_row(150),EL.rsz(EL.cut('doch'),74/EL.cut('doch').shape[0]),EL.name_row(56,0.78)]
    gaps=[36,44]; tot=sum(i.shape[0] for i in ims)+sum(gaps); y=H*0.10; out=[]
    for li,im in enumerate(ims):
        big=np.zeros((H,W,4),np.float32); h,w=im.shape[:2]; x=int(round((W-w)/2)); yy_=int(round(y))
        big[yy_:yy_+h,x:x+w]=im
        full=shadowed(Image.fromarray(np.clip(big,0,255).astype(np.uint8),'RGBA'))
        out.append(mkitem(full,full,li,0,None,H)); y+=h+(gaps[li] if li<2 else 0)
    return out
C=0.072
def L(s,hl={}): return [(w,hl.get(w)) for w in s.split(' ')]
def Q(lines,o=True,c=True):
    if o: lines[0]=[('"','q')]+lines[0]
    if c: lines[-1]=lines[-1]+[('"','q')]
    return lines
# ---- speakers (exact text from speakers-program-poster.pdf, in programme order)
SPK=[('מר ראובן ריבלין',['נשיא המדינה ה-10'],1.3),
 ('מאיה להט-קרמן',['הוצאת כנרת-זמורה'],1.3),
 ('הרב יצחק שפירא',[],1.2),
 ('פרופ׳ קרין נהון',['דיקנית בית ספר סמי עופר לתקשורת, אוניברסיטת רייכמן'],1.4),
 ('עו״ד בנצי ליברמן',['ראש המועצה האזורית שומרון, יו״ר מועצת יש״ע,','ראש מנהלת תנופה ויו״ר רמ״י לשעבר'],1.6),
 ('אלוף (במיל׳) איציק בן ישראל',['ראש מחלקת המחקר בלמד״ן וחה״כ לשעבר;','פרופ׳ אמריטוס, אוניברסיטת תל אביב'],1.6),
 ('גב׳ אילה פרוקצ׳יה',['שופטת בית המשפט העליון בדימוס'],1.3),
 ('רא״ל (במיל׳) גבי אשכנזי',['הרמטכ״ל ה-19 של צה״ל ושר החוץ לשעבר'],1.4),
 ('מר אהוד אולמרט',['ראש ממשלת ישראל ה-12'],1.3),
 ('אלוף (במיל׳) ישראל זיו',['ראש אגף המבצעים בצה״ל לשעבר ומחבר הספר','שיחה עם יואב לימור, עיתונאי ערוץ 12'],1.6)]
def textline(text,sz,wg,ytop,li):
    f=font(sz,wg); bb=f.getbbox('ה',direction='rtl')
    w=f.getlength(text,direction='rtl')
    while w>0.86*W: sz*=0.97; f=font(sz,wg); bb=f.getbbox('ה',direction='rtl'); w=f.getlength(text,direction='rtl')
    im=Image.new('RGBA',(W,H),(0,0,0,0)); ImageDraw.Draw(im).text(((W-w)/2,ytop-bb[1]),text,font=f,fill=WHT+(255,),direction='rtl')
    fc=shadowed(im); return mkitem(fc,fc,li,0,None,H)
def speaker_items(name,titles):
    nc=0.058; tc=0.031; ncp=H*nc; tcp=H*tc
    gap=ncp*0.95; tp=tcp*1.95
    block=ncp+(gap+tcp+tp*(len(titles)-1) if titles else 0)
    y=(H-block)/2-H*0.01; out=[textline(name,H*nc/CAPR,430,y,0)]
    ty=y+ncp+gap
    for j,tl in enumerate(titles): out.append(textline(tl,H*tc/CAPR,340,ty+tp*j,1))
    return out
CARDS=[]
TT=[0.0,5.6,9.4,14.2,17.8,22.4,27.0]
CARDS.append(dict(it=open_items_w(),s=TT[0],e=TT[1],k='open'))
CARDS.append(dict(it=build(Q([L('שבעה באוקטובר לא נולד',{'שבעה':'red','באוקטובר':'red'}),L('בליל שישה באוקטובר.')],True,True),C)[0],s=TT[1],e=TT[2],k=''))
_R={w:'redB' for w in 'על המלחמה הקשה בתולדותיה'.split()}; _R['בווטסאפ.']='redL'
CARDS.append(dict(it=build(Q([L('המדינה, שבנתה מודיעין מהנחשבים בעולם,'),L('קיבלה את הבשורה'),L('על המלחמה הקשה בתולדותיה בווטסאפ.',_R)],True,True),C,maxw=0.88)[0],s=TT[2],e=TT[3],k=''))
# restored (v8b): text verbatim from materials/quotes.txt #1
CARDS.append(dict(it=build(Q([L('מרוב שפחדנו ממלחמות,'),L('בנינו את המלחמה הבאה',{'המלחמה':'red','הבאה':'red'})],True,True),C)[0],s=TT[3],e=TT[4],k=''))
CARDS.append(dict(it=build(Q([L('ביום שבו קרסה ישראל הרשמית'),L('גם קמה, בתוך שעות,'),L('עוד ישראל אמיתית.',{'ישראל':'blue'})],True,True),C)[0],s=TT[4],e=TT[5],k='isr'))
CARDS.append(dict(it=build(Q([L('עוד ישראל אמיתית',{'ישראל':'blue'})],False,True),0.104,maxw=0.88,QW=700)[0],s=TT[5],e=TT[6],k='pay'))
ts=TT[6]
for nm,tl,d in SPK:
    CARDS.append(dict(it=[],s=ts,e=ts+d,k='spk')); ts+=d
TNUM=ts; ts+=7.0
CARDS.append(dict(it=[],s=TNUM,e=ts,k='num'))
TCL=ts; TEND=N/FPS
CARDS.append(dict(it=[],s=TCL,e=TEND,k='close'))
ISPK0=6; ICL=len(CARDS)-1; INUM=ICL-1; FLAGRANGE=range(5,INUM)
print('TCL',TCL,'TEND',TEND,file=sys.stderr)
def cl01(x): return min(max(x,0.0),1.0)
def smooth(x): x=cl01(x); return x*x*(3-2*x)
def eo(x): x=cl01(x); return 1-(1-x)**3
for c in CARDS:
    it=c['it']; s0=c['s']
    if c['k']=='open':
        b=s0+0.35
        for j,dt in enumerate((0,2.7,3.2)): it[j]['tin']=b+dt
    elif c['k']=='spk':
        for i in it: i['tin']=s0+0.02+0.12*i['line']
    else:
        for i in it:
            i['tin']=s0+0.05+0.45*i['line']+(0.85 if i['hl']=='redL' else 0)
    if c['k']=='pay':
        for i in it: i['tin']=s0-2.0
    c['settle']=(max(i['tin'] for i in it)+0.75) if it else s0
def _union(items):
    x0=min(i['x'] for i in items); y0=min(i['y'] for i in items)
    x1=max(i['x']+i['c'].shape[1] for i in items); y1=max(i['y']+i['c'].shape[0] for i in items)
    return ((x0+x1)/2,(y0+y1)/2),(y1-y0)
_it4=CARDS[4]['it']
for _j,_i in enumerate(_it4): _i['keep']=(_i['line']==2 and _j!=len(_it4)-1)
ISR_C1,_h1=_union([i for i in _it4 if i['keep']]); ISR_C2,_h2=_union(CARDS[5]['it'][:-1]); ISR_K=_h2/_h1
print('ISR',ISR_C1,ISR_C2,ISR_K,file=sys.stderr)

# ---- v10d: ONE static lineup card beside the flag (all speakers at once, ordered by prominence)
# text verbatim from materials/speakers-program-poster.pdf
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
    NS,TS_=42,28; fN=font(NS,560); fT=font(TS_,400)
    colw=560; gapc=70; xR=1830; ncol=2
    cols=[LINEUP[:5],LINEUP[5:]]
    layer=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(layer)
    nh=NS*1.45; th=TS_*1.50; sg=26
    def colheight(c): return sum(nh+th*len(t)+sg for _,t in c)-sg
    ch=max(colheight(c) for c in cols); y0=(H-ch)/2+H*0.012
    xs=[xR, xR-colw-gapc]
    pos=[]
    for ci,c in enumerate(cols):
        y=y0; xr=xs[ci]
        for nm,tl in c:
            wN=fN.getlength(nm,direction='rtl'); assert wN<=colw,(nm,wN)
            d.text((xr-wN,y),nm,font=fN,fill=WHT+(255,),direction='rtl'); pos.append((nm,xr-wN,y,wN))
            yy=y+nh
            for l in tl:
                wT=fT.getlength(l,direction='rtl'); assert wT<=colw,(l,wT)
                d.text((xr-wT,yy),l,font=fT,fill=(224,219,210,255),direction='rtl'); yy+=th
            y=yy+sg
    # thin divider between columns
    xd=xs[1]+(-gapc/2)+gapc*0+colw*0
    xd=xR-colw-gapc/2
    d.line([(xd,y0),(xd,y0+ch)],fill=(242,238,230,70),width=2)
    a=np.array(layer)[:,:,3]
    sh=cv2.GaussianBlur(a.astype(np.float32),(0,0),H*0.012)*0.80
    # soft scrim panel behind the card for legibility
    px0,px1,py0,py1=xR-2*colw-gapc-60,xR+60,y0-50,y0+ch+50
    pan=np.zeros((H,W),np.float32); pan[int(py0):int(py1),int(px0):int(px1)]=1
    pan=cv2.GaussianBlur(pan,(0,0),38)*0.62
    base=np.zeros((H,W,4),np.float32); base[...,3]=np.clip(np.maximum(sh,pan*255),0,255)
    out=base.copy(); la=np.array(layer).astype(np.float32); al=la[...,3:4]/255.0
    out[...,:3]=out[...,:3]*(1-al)+la[...,:3]*al
    out[...,3]=np.clip(base[...,3]*(1-al[...,0])+la[...,3],0,255)
    return out,(px0,py0,px1,py1)
LINE_RGBA,LINE_BOX=build_lineup()
def _inkimg(text,sz,wg,col):
    f=font(sz,wg); im=Image.new('RGBA',(int(sz*len(text)*1.2)+200,int(sz*2.2)),(0,0,0,0))
    ImageDraw.Draw(im).text((100,int(sz*0.4)),text,font=f,fill=col+(255,),direction=('ltr' if text=='300+' else 'rtl'))
    a=np.array(im); m=a[...,3]>30; ys=np.nonzero(m.any(1))[0]; xs=np.nonzero(m.any(0))[0]
    return a[ys.min():ys.max()+1,xs.min():xs.max()+1]
def _fit(text,wg,col,target_h,ref):
    f=font(200,wg); bb=f.getbbox(ref,direction='rtl'); h=bb[3]-bb[1]
    return _inkimg(text,200*target_h/h,wg,col)
NUMCOL=(254,248,236); LABCOL=(249,241,236); RULECOL=(189,167,158)
def build_numbers():
    lay=Image.new('RGBA',(W,H),(0,0,0,0))
    def put(a,cx,top):
        im=Image.fromarray(a); lay.alpha_composite(im,(int(round(cx-a.shape[1]/2)),int(round(top))))
    put(_fit('דו״ח חקירה אישי ולאומי',420,(252,251,251),36,'ה'),960,134)
    cells=[(1325,330,511,468,'כ־100','מרואיינים'),(595,330,511,468,'300+','שעות ראיונות'),
           (1325,655,836,791,'כ־700','ציטוטים ועדויות'),(595,655,836,791,'22','פרקים')]
    d=ImageDraw.Draw(lay)
    for cx,ty,ly,ry,num,lab in cells:
        put(_fit(num,700,NUMCOL,101,'0'),cx,ty)
        d.rectangle([cx-29,ry-1,cx+29,ry],fill=RULECOL+(255,))
        put(_fit(lab,400,LABCOL,22,'מ'),cx,ly+4)
    a=np.array(lay).astype(np.float32)
    sh=cv2.GaussianBlur(a[...,3],(0,0),H*0.010)*0.55
    out=np.zeros_like(a); al=a[...,3:4]/255.0
    out[...,:3]=a[...,:3]; out[...,3]=np.clip(a[...,3]+sh*(1-al[...,0]),0,255)
    return out
NUM_RGBA=build_numbers()
_c=Image.open(R+'materials/cover-front.jpg').convert('RGB').crop((1250,1990,2460,2670)).resize((W,H),Image.LANCZOS)
NUMBG=np.asarray(_c).astype(np.float32)
NUMBG=cv2.GaussianBlur(NUMBG,(0,0),5)
_nl=NUMBG.mean(-1,keepdims=True); NUMBG=_nl+(NUMBG-_nl)*0.75
NUMBG=np.clip(NUMBG*0.42,0,255)*np.array([1.0,0.80,0.95],np.float32)
_NV=[False]
def num_frame(t):
    global NUMBG
    if not _NV[0]: NUMBG=NUMBG*VIG; _NV[0]=True
    pc=cl01((t-TNUM)/7.0); z=1.0+0.03*smooth(pc); cw,ch=W/z,H/z
    M=np.float32([[z,0,-(W/2-cw/2)*z],[0,z,-(H/2-ch/2)*z]])
    fr=cv2.warpAffine(NUMBG,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    a=smooth((t-(TNUM+0.35))/0.9)
    if a>0.002:
        L_=NUM_RGBA
        if a<0.98: L_=cv2.GaussianBlur(NUM_RGBA,(0,0),max(0.01,6.0*(1-a)))
        al=L_[...,3:4]/255.0*a; fr=fr*(1-al)+L_[...,:3]*al
    return fr
def build_credit():
    S=2; lay=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(lay)
    d.text((round(W*.965),round(H*.965)),'קרדיט צילום: זיו קורן',font=font(26,420),fill=(239,237,235,255),anchor='rs',direction='rtl',language='he',stroke_width=S,stroke_fill=(35,31,37,255))
    return np.array(lay).astype(np.float32)
CRED=build_credit()
LA0=TT[6]+0.05; LFI=0.5
def lineup_alpha(t):
    return smooth((t-LA0)/LFI)*(1-smooth((t-(TNUM-0.35))/0.45))
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
rv=np.sqrt(((xx-W/2)/(W*0.62))**2+((yy-H/2)/(H*0.62))**2)
VIG=np.clip(1-0.80*np.clip(rv-0.35,0,1)**1.3,0,1)[...,None].astype(np.float32)
CAMS={1:(1.40,1.48,.30,.35,.36,.35),2:(1.00,1.05,.50,.52,.47,.52),3:(1.05,1.12,.47,.50,.44,.48),4:(1.12,1.18,.44,.48,.42,.47)}
CAMF=(1.30,1.40,.50,.36,.50,.44)
FLAG=(0.45,0.31)
def cardat(t):
    for i in range(1,len(CARDS)):
        if t<(CARDS[i]['s']+CARDS[i-1]['e'])/2: return i-1
    return len(CARDS)-1
def cam(img,ci,t):
    if ci in FLAGRANGE or ci>=INUM: s,e=TT[5],TNUM; z0,z1,a0,b0,a1,b1=CAMF
    else: c=CARDS[ci]; s,e=c['s'],c['e']; z0,z1,a0,b0,a1,b1=CAMS[ci]
    p=smooth((t-s)/(e-s))
    z=z0+(z1-z0)*p; cx=(a0+(a1-a0)*p)*W; cy=(b0+(b1-b0)*p)*H
    cw,ch=W/z,H/z; cx=min(max(cx,cw/2),W-cw/2); cy=min(max(cy,ch/2),H-ch/2)
    M=np.float32([[z,0,-(cx-cw/2)*z],[0,z,-(cy-ch/2)*z]])
    return cv2.warpAffine(img,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
_gy=np.linspace(0,1,H)[:,None,None].astype(np.float32)
# v9: a touch more of the cover's sunset/cloud colour, a little less dark (still muted, not saturated)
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
SCRIM=(0.50*np.exp(-(((xx-W/2)/(W*0.36))**2+((yy-H/2)/(H*0.20))**2)))[...,None].astype(np.float32)
CLOUD=np.array([1.0,0.70,0.52],np.float32)   # sunset cloud tone from the cover
LSKY=np.load(R+'work/covlut_sky.npy'); LSUN=np.load(R+'work/covlut_sun.npy')
def _lut(L,l):
    return np.stack([np.interp(l,L[:,0],L[:,k]) for k in (1,2,3)],-1).astype(np.float32)
_wy=np.clip((yy/H-0.10)/0.75,0,1)[...,None].astype(np.float32)
def bookclouds(fr,strength,bright):
    g=np.clip(fr/255.0,0,1); l=g.mean(-1)
    tgt=(_lut(LSKY,np.clip(l,0,0.84))*(1-_wy)+_lut(LSUN,np.clip(l,0,0.93))*_wy)*bright
    m=(np.clip(l*5,0,1)*(1-np.clip((l-0.85)*6,0,1)))[...,None]*strength
    return np.clip(g*(1-m)+tgt*m,0,1)*255
def light_break(f,t,amt,fx,fy):
    g=f/255.0; l=g.mean(-1,keepdims=True); g=l+(g-l)*0.8
    g=np.clip(g,0,1)**(1.42-0.40*amt)*(0.93+0.12*amt)
    d=np.sqrt(((xx-fx*W)/W)**2+((yy-fy*H)/W)**2)
    bloom=(0.6*np.exp(-(d/0.07)**2)+0.5*np.exp(-(d/0.22)**2))[...,None]
    ang=np.arctan2(yy-fy*H,xx-fx*W)
    rays=(0.5+0.5*np.sin(ang*11)*np.sin(ang*4))**2.2*np.exp(-d/0.55)
    sky=np.clip(1-yy/(H*0.75),0,1)[...,None]
    lowsky=np.clip(yy/(H*0.75),0,1)[...,None]*sky*4   # band around the horizon / lower clouds
    cool=np.array([0.84,0.92,1.0],np.float32)
    lum=g.mean(-1,keepdims=True)
    cloud=np.clip(lum*2.2,0,1)*(1-np.clip((lum-0.75)*3,0,1))
    g=g*(1+amt*0.40*sky*cool)+amt*(0.50*bloom+0.20*rays[...,None])*cool
    band=np.exp(-((yy/H-0.62)/0.22)**2)[...,None]
    g=g*(1+(0.55+0.15*amt)*cloud*(0.35+0.65*band)*(CLOUD-0.74))
    g=g*TINT**(0.5)
    v=np.clip(1-(0.80-0.45*amt)*np.clip(rv-0.35,0,1)**1.3,0,1)[...,None]
    return np.clip(g,0,1)*255*np.clip(v+0.25*amt,0,1)
def reader(path,start):
    return subprocess.Popen(['ffmpeg','-loglevel','error','-ss',f'{max(start,0):.4f}','-i',path,'-vf',f'scale={W}:{H}:flags=lanczos','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
FS=W*H*3
BG=R+'v2/bg2.mp4'; FB=R+'v9/flagbg.mp4'
# main reader: bg2 at video time t-3 (as v8), used for cards 1-2
bp=None; last=None; bp2=None; last2=None
def draw(fr,arr,x0,y0,alpha):
    h,w=arr.shape[:2]
    xa,ya=max(x0,0),max(y0,0); xb,yb=min(x0+w,W),min(y0+h,H)
    if xb<=xa or yb<=ya: return
    sub=arr[ya-y0:yb-y0,xa-x0:xb-x0]
    al=sub[...,3:4]/255.0*alpha
    reg=fr[ya:yb,xa:xb]; fr[ya:yb,xa:xb]=reg*(1-al)+sub[...,:3]*al
enc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','24','-i','-',
 '-c:v','libx264','-preset','ultrafast','-crf','16','-pix_fmt','yuv420p','-profile:v','high','-movflags','+faststart',OUT],stdin=subprocess.PIPE)
XF=0.9
for n in range(NA,NB):
    t=n/FPS
    ci=cardat(t)
    flagbg=None
    if ci in FLAGRANGE or (ci==4 and t>=TT[5]-0.35) or (ci==INUM and t<TNUM+0.7):
        if bp2 is None: bp2=reader(FB,t-TT[5]+0.35)
        raw2=bp2.stdout.read(FS)
        if len(raw2)==FS: last2=np.frombuffer(raw2,np.uint8).reshape(H,W,3).astype(np.float32)
        v=cam(last2,ci,t)
        amt=smooth((t-(TT[5]-0.05))/1.0)*(1-0.70*smooth((t-(TT[6]-0.4))/0.6))
        flagbg=bookclouds(light_break(v,t,amt,*FLAG),0.80,1.12)
        sc_=smooth((t-(TT[6]-0.3))/0.6)
        if sc_>0: flagbg=flagbg*(1-sc_*SCRIM)
    darkbg=None
    if ci in (1,2,3,4):
        if bp is None: bp=reader(BG,t-5.2)
        raw=bp.stdout.read(FS)
        if len(raw)==FS: last=np.frombuffer(raw,np.uint8).reshape(H,W,3).astype(np.float32)
        darkbg=bookclouds(grade_dark(cam(last,ci,t)),0.85,0.92)
    if ci==ICL:
        pc=cl01((t-TCL)/(TEND-TCL)); z=1.0+0.025*smooth(pc); cw,ch=W/z,H/z
        M=np.float32([[z,0,-(W/2-cw/2)*z],[0,z,-(H/2-ch/2)*z]])
        cf=cv2.warpAffine(CLOSE,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        a=smooth((t-TCL)/XF)
        fr=cf*a+num_frame(t)*(1-a)
    elif ci==0:
        pp=t/TT[1]; z=1.0+0.05*pp; cw,ch=W/z,H/z; cx=W/2+(pp-0.5)*W*0.015; cy=H/2
        M=np.float32([[z,0,-(cx-cw/2)*z],[0,z,-(cy-ch/2)*z]])
        fr=cv2.warpAffine(PLATE,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)*VIG*smooth((t-1.5)/1.1)
    elif ci==INUM:
        w_=smooth((t-TNUM)/0.6); fr=num_frame(t)*w_+(flagbg*(1-w_) if flagbg is not None else 0)
    elif ci==4:
        fr=darkbg
        if flagbg is not None:
            w_=smooth((t-(TT[5]-0.35))/0.4); fr=darkbg*(1-w_)+flagbg*w_
    elif flagbg is not None: fr=flagbg
    else: fr=darkbg
    bs,be=CARDS[1]['s'],CARDS[1]['e']
    blk=smooth((t-(bs-0.2))/0.4)*(1-smooth((t-(be-0.2))/0.4))
    if blk>0: fr=fr*(1-blk)
    for c_i,c in enumerate(CARDS):
        if not (c['s']-(0.3 if c['k']=='pay' else 0.05)<=t<=c['e']+0.05): continue
        k=c['k']; it=c['it']; s0,e=c['s'],c['e']
        if k in ('close','num'): continue
        life=cl01((t-s0)/(e-s0))
        if k=='spk':
            sb=1+0.010*life; ex=1-smooth((t-(e-0.27))/0.25)
        else:
            sb=1+0.025*life
            ex=1-smooth((t-(e-0.45))/0.4) if k=='fast' else 1-smooth((t-(e-0.55))/0.5)
        if k=='isr': ex=1.0; sb=1+0.010*life
        if k=='pay':
            if t<s0-0.25: continue
            ex=ex*smooth((t-(s0-0.25))/0.25)
        if ex<=0.002: continue
        for i in it:
            tin=i['tin']; hl=i['hl']
            dd=1.9 if k=='pay' else (0.34 if k=='spk' else (1.15 if k=='fast' else 0.75))
            if hl=='redL': dd=0.55
            elif c_i==2 and i['line']==2: dd=1.1
            p=eo((t-tin)/dd); a=smooth((t-tin)/dd)*ex
            TITLE=(k=='open' and i['line']==0)
            if TITLE: a=smooth((t-tin)/1.1)*ex
            if a<=0.002: continue
            dy=(1-p)*H*(0.008 if k in('spk','fast','pay') else 0.018); sc=1.0
            if hl=='tred' or hl=='twht': sc=1.06-0.06*p; dy=0
            if TITLE:
                u=t-tin; sc=1.09-0.09*eo(u/2.6); dy=0
            arr=i['c']; S=sc*sb
            h,w=arr.shape[:2]; cxi=i['x']+w/2; cyi=i['y']+h/2
            ncx=W/2+(cxi-W/2)*sb; ncy=H/2+(cyi-H/2)*sb+dy
            if k=='isr':
                u=smooth((t-(e-1.05))/0.8)
                if u>0:
                    if not i['keep']:
                        ncy-=u*H*0.30*(1.0 if i['line']==0 else 0.8); ncx+=u*(cxi-W/2)*0.15; a*=(1-u)
                        if a<=0.002: continue
                    else:
                        kk=1+(ISR_K-1)*u; S=S*kk
                        ncx=ncx+(ISR_C2[0]+(cxi-ISR_C1[0])*ISR_K-ncx)*u
                        ncy=ncy+(ISR_C2[1]+(cyi-ISR_C1[1])*ISR_K-ncy)*u
                        a*=1-smooth((t-(e-0.25))/0.25)
            w2,h2=w*S,h*S
            X0=int(np.floor(ncx-w2/2)); Y0=int(np.floor(ncy-h2/2))
            ow,oh=int(np.ceil(w2))+2,int(np.ceil(h2))+2
            M=np.float32([[S,0,(ncx-w2/2)-X0],[0,S,(ncy-h2/2)-Y0]])
            arr2=cv2.warpAffine(arr,M,(ow,oh),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            if k in ('fast','pay','spk','isr') and p<0.98:
                arr2=cv2.GaussianBlur(arr2,(0,0),max(0.01,5.0*(1-p)))
            if TITLE and (t-tin)<2.0:
                bs_=22.0*(1-smooth((t-tin)/2.0))**1.3
                if bs_>0.3: arr2=cv2.GaussianBlur(arr2,(0,0),bs_)
            if k=='pay' and hl=='blue':
                gl=cv2.GaussianBlur(arr2[...,3]/255.0,(0,0),46)[...,None]
                gi=smooth((t-s0+0.1)/1.2)*ex
                gh,gw=gl.shape[:2]; xa,ya=max(X0,0),max(Y0,0); xb,yb=min(X0+gw,W),min(Y0+gh,H)
                if xb>xa and yb>ya:
                    gsub=gl[ya-Y0:yb-Y0,xa-X0:xb-X0]
                    fr[ya:yb,xa:xb]=fr[ya:yb,xa:xb]+gsub*(0.85*gi)*np.array([255,178,128],np.float32)*0.55
            draw(fr,arr2,X0,Y0,a)
    la_=lineup_alpha(t) if ci!=0 else 0
    if la_>0.002:
        al_=LINE_RGBA[...,3:4]/255.0*la_
        fr=fr*(1-al_)+LINE_RGBA[...,:3]*al_
    ca=smooth((t-1.5)/1.1) if ci==0 else (1-blk)
    if ca>0.002:
        alc=CRED[...,3:4]/255.0*ca; fr=fr*(1-alc)+CRED[...,:3]*alc
    g=1.0
    if t<0.4: g=smooth(t/0.4)
    if t>=TEND-1.0: g=1-smooth((t-(TEND-1.0))/0.9)
    enc.stdin.write(np.clip(fr*g,0,255).astype(np.uint8).tobytes())
enc.stdin.close(); enc.wait(); print('done',OUT,file=sys.stderr)
