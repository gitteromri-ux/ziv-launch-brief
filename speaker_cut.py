"""Speaker edition. Archive rtl-type-on is never overwritten."""
from pathlib import Path
import sys,math,subprocess
import numpy as np, cv2
from PIL import Image,ImageFont,ImageDraw,ImageFilter
cv2.setNumThreads(1)
D=Path(__file__).parent; O=Path('/tmp/ziv-program');O.mkdir(exist_ok=True)
S=int(sys.argv[1]);W,H=1920*S,1080*S
red,white,blue=(243,67,58),(248,246,241),(158,211,247)
def sm(x): x=max(0,min(1,x));return x*x*(3-2*x)
def font(size,weight):
    a=ImageFont.truetype(str(D/'type/heebo/Heebo.ttf'),round(size*S));a.set_variation_by_axes([weight]);return a
fonts={c:font(94,460 if c==red else 400) for c in [red,white,blue]}
qs=[[['“','~שבעה באוקטובר',' לא נולד'],['בליל שישה באוקטובר.”']],
    [['“המדינה, שבנתה מודיעין'],['מהנחשבים בעולם,'],['קיבלה את הבשורה']],
    [['~על המלחמה הקשה'],['~בתולדותיה בוואטסאפ.','”']],
    [['“ביום שבו קרסה ישראל הרשמית'],['גם קמה, בתוך שעות,']],
    [['עוד ','^ישראל',' אמיתית.”']]]
people=[('מר ראובן ריבלין','נשיא המדינה ה־10'),('מאיה להט-קרמן','הוצאת כנרת-זמורה'),('הרב יצחק שפירא','ברכות הפתיחה'),
('פרופ׳ קרין נהון','דיקנית בית ספר סמי עופר לתקשורת, אוניברסיטת רייכמן'),
('עו״ד בנצי ליברמן','יו״ר מועצת יש״ע לשעבר'),('אלוף (במיל׳) איציק בן ישראל','פרופ׳ אמריטוס, אוניברסיטת תל אביב'),
('אילה פרוקצ׳יה','שופטת בית המשפט העליון בדימוס'),('רא״ל (במיל׳) גבי אשכנזי','הרמטכ״ל ה־19 ושר החוץ לשעבר'),
('מר אהוד אולמרט','ראש ממשלת ישראל ה־12'),('אלוף (במיל׳) ישראל זיו','ראש אגף המבצעים בצה״ל לשעבר ומחבר הספר'),
('יואב לימור','עיתונאי ערוץ 12, בשיחה עם ישראל זיו')]
lengths=[1.80,3.0,3.80,2.60,3.60,2.55]+[1.60,1.52,1.44,2.08,1.68,1.92,1.80,1.92,1.84,2.04,1.88]+[2.60]
T=np.cumsum([0]+lengths);TOTAL=round(T[-1]*25)
C=Image.open(D/'materials/cover-front.jpg').convert('RGB');book=Image.new('RGB',(W,H))
bc=C.resize((round(C.width*H*.98/C.height),round(H*.98)),Image.Resampling.LANCZOS);book.paste(bc,((W-bc.width)//2,(H-bc.height)//2))
b=cv2.resize(np.asarray(C)[1936:3320],(1920,1080),interpolation=cv2.INTER_AREA).astype(np.float32)/255
y,x=np.mgrid[0:1080,0:1920];x=x/1920;y=y/1080
def bell(cx,cy,dx,dy):return np.exp(-((x-cx)/dx)**2-((y-cy)/dy)**2)
protect=1-.30*bell(.50,.37,.35,.23); beam=bell(.16,.27,.25,.32);sky=bell(.46,.13,.8,.42)
luma=(b*np.array([.2126,.7152,.0722])).sum(2)[:,:,None];b=b*.90+luma*.10
d=b**.91*(.80*protect[:,:,None]);l=(1-(1-b)**(1.05+.68*beam[:,:,None]))*protect[:,:,None]+(.042*beam+.018*sky)[:,:,None]
def full(a):return Image.fromarray((np.clip(a,0,1)*255).astype('uint8')).resize((W,H),Image.Resampling.BICUBIC)
dark,bright=full(d),full(l);black=Image.new('RGB',(W,H))
def endframe():
    # Actual cover lettering, not retyped. The original photograph fills the 16:9 canvas.
    c=np.asarray(C); src=c[1950:,:]; bg=cv2.resize(src,(1490,1137),interpolation=cv2.INTER_AREA)
    xx=np.arange(1920); u=np.clip((xx-465)/140,0,1);u=u*u*(3-2*u)
    maps=np.clip(xx-430,0,1489);left=cv2.resize(src[:,:310],(780,1137),interpolation=cv2.INTER_AREA)
    pan=left[:1080,np.clip(xx,0,779)]*(1-u[None,:,None])+bg[:1080,maps]*u[None,:,None]
    cshade=np.array([34,29,39]);v=.94*(1/(1+np.exp((x-.43)/.105)))*(1-.18*y)
    p=pan*(1-v[:,:,None])+cshade*v[:,:,None]
    board=full(p/255)
    bounds=(235,240,1620,1930);art=np.asarray(C.crop(bounds)).astype(float)
    Y=np.arange(art.shape[0])[:,None];R,G,B=art.transpose(2,0,1)
    alpha=np.where(Y<505,np.clip((R-np.maximum(G,B)-36)/115,0,1),np.clip((np.minimum(np.minimum(R,G),B)-123)/97,0,1))
    rgba=Image.fromarray(np.dstack((art,alpha*255)).astype('uint8'))
    h=round(H*.72);rgba=rgba.resize((round(rgba.width*h/rgba.height),h),Image.Resampling.LANCZOS)
    board.paste(rgba,(round(W*.095),round(H*.115)),rgba);return board
hero=endframe()
def credit(board):
    a=ImageDraw.Draw(board)
    a.text((W-round(W*.035),H-round(H*.035)),'קרדיט צילום: זיו קורן',font=font(30,420),fill=(239,237,235),anchor='rs',direction='rtl',language='he',stroke_width=S,stroke_fill=(35,31,37))
for cover_frame in (book,hero):credit(cover_frame)
def decode(s):return (s[1:],red if s[0]=='~' else blue) if s[0] in '~^' else (s,white)
def make_row(runs):
    runs=list(map(decode,runs));widths=[fonts[c].getlength(s,direction='rtl') for s,c in runs]
    pos=(W+sum(widths))/2;out=[]
    for (s,c),w in zip(runs,widths):
        ft=fonts[c]
        for n,ch in enumerate(s):
            adv=ft.getlength(s[:n],direction='rtl');a=Image.new('RGBA',(int(150*S),int(154*S)));dr=ImageDraw.Draw(a)
            dr.text((113*S,105*S),ch,font=ft,fill=c,anchor='rs',direction='rtl',language='he')
            a=a.transform(a.size,Image.Transform.AFFINE,(1,.074,-7*S,0,1,0),Image.Resampling.BICUBIC)
            box=a.getbbox();out.append((a.crop(box),round(pos-adv-113*S)+box[0],box[1]) if box else (None,0,0))
        pos-=w
    return out
quotes=[[make_row(row) for row in q] for q in qs]
def quote_layer(i,t):
    q=quotes[i]; chars=[];k=0
    for j,row in enumerate(q):
        for glyph,x,y in row:
            if glyph:chars.append((glyph,x,y,k,j))
            k+=1
        k+=1
    layer=Image.new('RGBA',(W,round((len(q)*120+45)*S)))
    for a,x,y,k,j in chars:
        age=t-.045-k/35.
        if age<0:break
        shift=round((1-sm(age/.12))*14*S);layer.alpha_composite(a,(x,j*117*S+y+shift))
    return layer
def textlayer(name,sub):
    a=Image.new('RGBA',(W,235*S));dr=ImageDraw.Draw(a)
    dr.text((W/2,112*S),name,font=font(96,520),anchor='ms',direction='rtl',fill=white,stroke_width=0)
    dr.text((W/2,198*S),sub,font=font(58,440),anchor='ms',direction='rtl',fill=white);return a
speaker=[textlayer(*r) for r in people]
stills={};shadows={}
def frame(f):
    t=f/25;i=min(len(lengths)-1,int(np.searchsorted(T,t,side='right')-1));q=t-T[i];end=T[i+1]-t
    if i==0:return Image.blend(black,book,min(sm(q/.18),sm(end/.18)))
    if i==len(lengths)-1:return Image.blend(black,hero,min(sm(q/.22),sm(end/.18)))
    mix=sm((t-(T[5]-.24))/1.42)
    base=dark if mix==0 else bright if mix==1 else Image.blend(dark,bright,mix)
    can=base.copy()
    if i<=5:
        count=sum(len(r) for r in quotes[i-1])+len(quotes[i-1]);whole=q>(count/35+.20)
        if whole and i in stills:a=stills[i]
        else:
            a=quote_layer(i-1,q)
            if whole:stills[i]=a
        yy=round(H*.39-a.height*.46);opacity=sm(end/.13)
    else:
        a=speaker[i-6];yy=round(H*.395-a.height*.50+(1-sm(q/.15))*9*S);opacity=min(sm(q/.115),sm(end/.115))
    mask=a.getchannel('A')
    key=(i,'hold') if i>=6 or whole else None
    if key in shadows:shade=shadows[key]
    else:
        shade=mask.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(4*S))
        if key:shadows[key]=shade
    can.paste((15,10,19),(0,yy+2*S,W,yy+2*S+a.height),shade if opacity==1 else shade.point(lambda n:int(n*opacity)))
    if opacity<1:mask=mask.point(lambda n:int(n*opacity))
    can.paste(a,(0,yy),mask)
    if i==1 and q<.18:can=Image.blend(black,can,sm(q/.18))
    if i==len(lengths)-2 and end<.16:can=Image.blend(black,can,sm(end/.16))
    return can
if 'proof' in sys.argv:
    for i in range(len(lengths)):frame(round((T[i+1]-.40)*25)).resize((640,360)).save(O/f'proof-{i:02}.jpg')
else:
    name='speaker-lobby.mp4' if S==1 else 'speaker-podium-4k.mp4'
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','25','-i','-','-vf','scale=out_color_matrix=bt709,format=yuv420p,setsar=1','-c:v','libx264','-threads','2','-preset','ultrafast','-crf','17','-tune','stillimage','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(O/name)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for f in range(TOTAL):p.stdin.write(frame(f).tobytes())
    p.stdin.close();assert p.wait()==0
