"""Speaker edition. Archive rtl-type-on is never overwritten."""
from pathlib import Path
import sys,math,subprocess
import numpy as np, cv2
from PIL import Image,ImageFont,ImageDraw,ImageFilter
cv2.setNumThreads(1)
D=Path(__file__).parent; O=Path('/dev/shm/ziv-flag-review');O.mkdir(exist_ok=True)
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
lengths=[2.88,3.0,7.00,3.40,4.40]+[2.16,2.28,1.84,1.88,2.00,2.36,1.68,1.64,1.36,1.96,2.28]+[2.60]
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
# Lift the actual cloud colours without blowing the lit flag to white.
lit=(1-(1-b)**(1.89+.65*beam[:,:,None]))*.91
lit+=np.array([.089,.087,.090])[None,None,:]*(.48+sky*.46+beam*.12)[:,:,None]
lit=lit+(1-lit)*(.10*sky+.075*beam)[:,:,None]
archive_beam=bell(.17,.28,.31,.39)
archive_protect=1-.53*bell(.52,.52,.34,.23)
archive_sky=bell(.42,.10,.9,.42)
archive_lit=(1-(1-b)**(1.48+1.5*archive_beam[:,:,None]))*archive_protect[:,:,None]+(archive_beam*.26+archive_sky*.12)[:,:,None]*np.array([.88,.89,.97])
lit=np.clip(lit*.32+archive_lit*.68,0,.975)
bottom=1-.80*(np.clip((y-.55)/.43,0,1)**1.28)*(.63+.37*x)
dark,bright=full(d),full(lit);quote_plate=full(d*(1-.40*bell(.38,.47,.54,.24))[:,:,None]);stage=full(lit*bottom[:,:,None]*(1-.40*bell(.77,.78,.34,.12))[:,:,None]);black=Image.new('RGB',(W,H))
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
hero=Image.open(D/'materials/widescreen-v9-end.jpg').convert('RGB').resize((W,H),Image.Resampling.LANCZOS)
def credit(board):
    a=ImageDraw.Draw(board)
    a.text((W-round(W*.035),H-round(H*.035)),'קרדיט צילום: זיו קורן',font=font(30,420),fill=(239,237,235),anchor='rs',direction='rtl',language='he',stroke_width=S,stroke_fill=(35,31,37))
from opening_landscape import make_opening
opening=make_opening(S)
for cover_frame in (opening,hero):credit(cover_frame)
def decode(s):return (s[1:],red if s[0]=='~' else blue) if s[0] in '~^' else (s,white)
def make_row(runs,idx):
    def face(s,c):return font(136,730) if idx==3 else font(122,785) if "וואטסאפ" in s else fonts[c]
    runs=list(map(decode,runs));widths=[face(s,c).getlength(s,direction='rtl') for s,c in runs]
    pos=(W+sum(widths))/2;out=[]
    for (s,c),w in zip(runs,widths):
        ft=face(s,c)
        for n,ch in enumerate(s):
            adv=ft.getlength(s[:n],direction='rtl');a=Image.new('RGBA',(int(182*S),int(174*S)));dr=ImageDraw.Draw(a)
            dr.text((140*S,128*S),ch,font=ft,fill=c,anchor='rs',direction='rtl',language='he')
            a=a.transform(a.size,Image.Transform.AFFINE,(1,.074,-7*S,0,1,0),Image.Resampling.BICUBIC)
            box=a.getbbox();out.append((a.crop(box).resize((max(1,round((box[2]-box[0])*.84)),box[3]-box[1]),Image.Resampling.LANCZOS),round(W/2+(pos-adv-140*S+box[0]-W/2)*.84),box[1]) if box else (None,0,0))
        pos-=w
    return out
quotes=[[make_row(row,idx) for row in q] for idx,q in enumerate(qs)]
def quote_layer(i,t):
    q=quotes[i]; chars=[];k=0
    for j,row in enumerate(q):
        for glyph,x,y in row:
            if glyph:chars.append((glyph,x,y,k,j))
            k+=1
        k+=1
    layer=Image.new('RGBA',(W,round((len(q)*150+35)*S)))
    for a,x,y,k,j in chars:
        onset=.045+k/40.
        if i==1:
            lead=sum(len(r)+1 for r in q[:2]); before=len(qs[1][2][0])
            if k>=lead:onset=.045+lead/40+min(k-lead,before)/29+max(0,k-lead-before)/36+(.32 if k>=lead+before else 0)
        age=t-onset
        if age<0:break
        alpha=sm(age/.24)
        if alpha<1:
            a=a.copy();a.putalpha(a.getchannel('A').point(lambda p:round(p*alpha)))
        layer.alpha_composite(a,(x,j*146*S+y))
    return layer
def ink(s,sz,weight,maxw):
    ft=font(sz,weight);box=ft.getbbox(s,anchor='ls',direction='rtl');w,h=box[2]-box[0],box[3]-box[1]
    a=Image.new('RGBA',(w+16*S,h+16*S));ImageDraw.Draw(a).text((8*S-box[0],8*S-box[1]),s,anchor='ls',direction='rtl',font=ft,fill=white)
    return a.resize((round(min(maxw*S,a.width*.93)),a.height),Image.Resampling.LANCZOS)
speaker=[(ink(n,121,650,1470),ink(r,66,485,1590) if r else None) for n,r in people]
stills={};shadows={}
def pasteink(can,im,xright,ybottom,alpha):
    if im is None or alpha<=0:return
    alpha=min(1.,alpha);mask=im.getchannel('A')
    if alpha<1:mask=mask.point(lambda n:int(n*alpha))
    can.paste(im,(round(xright-im.width),round(ybottom-im.height)),mask)
def speakerpass(can,n,q,end):
    nm,role=speaker[n]; X=W*.908
    # RTL name enters first. Role follows on a separate baseline. Both travel
    # out in the opposite direction against one uninterrupted photographic plate.
    for k,(im,by) in enumerate([(nm,.809 if role else .848),(role,.898)]):
        on=sm((q-k*.070)/(.245 if k==0 else .22));off=sm(end/(.20 if k==0 else .16))
        xx=X+(1-on)*80*S-(1-off)*58*S
        pasteink(can,im,xx,H*by+(1-on)*13*S-(1-off)*9*S,on*off)
    return can
def frame(f):
    t=f/25;i=min(len(lengths)-1,int(np.searchsorted(T,t,side='right')-1));q=t-T[i];end=T[i+1]-t
    if i==0:return opening if end>=.18 else Image.blend(black,opening,sm(end/.18))
    if i==len(lengths)-1:
        can=Image.blend(stage,hero,sm(q/.40)) if q<.40 else hero
        return can
    if i>=5:
        # Stationary, bright sky; only a neutral bottom scrim is introduced.
        n=i-5;start=sm((t-T[5])/.34);can=stage.copy() if start==1 else Image.blend(bright,stage,start)
        edge=min(sm((t-T[5])/.34),sm((T[-2]-t)/.23))
        dr=ImageDraw.Draw(can);xr=round(W*.934);cy=round(H*.803);half=round(94*S*edge)
        if half:dr.rounded_rectangle((xr,cy-half,xr+3*S,cy+half),radius=S,fill=(229,224,211))
        speakerpass(can,n,q,end)
        # Keep the lit exposure through the final speaker; dissolve to the cover, never dip to black here.
        return can
    mix=sm((t-(T[4]-.32))/1.38)
    base=quote_plate if i==2 else dark if mix==0 else bright if mix==1 else Image.blend(dark,bright,mix);can=base.copy()
    idx=i-1;count=sum(len(r) for r in quotes[idx])+len(quotes[idx]);whole=q>((4.60 if i==2 else count/40)+.22)
    if whole and i in stills:a,shade=stills[i]
    else:
        a=quote_layer(idx,100 if i in (3,4) else q);m=a.getchannel('A');shade=m.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(4*S))
        if whole:stills[i]=(a,shade)
    on=sm(q/(.64 if i==4 else .40)) if i in (3,4) else 1.
    yy=round(H*.40-a.height*.48+(1-on)*17*S);opacity=sm(end/.16)*on;mask=a.getchannel('A')
    can.paste((15,10,19),(0,yy+2*S,W,yy+2*S+a.height),shade if opacity==1 else shade.point(lambda n:int(n*opacity)))
    can.paste(a,(0,yy),mask if opacity==1 else mask.point(lambda n:int(n*opacity)))
    if i==1 and q<.18:can=Image.blend(black,can,sm(q/.18))
    return can
if 'proof' in sys.argv:
    for i in range(len(lengths)):frame(round((T[i+1]-.40)*25)).resize((640,360)).save(O/f'proof-{i:02}.jpg')
else:
    name='event-lobby-1080.mp4' if S==1 else 'event-podium-4k.mp4'
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','25','-i','-','-vf','scale=out_color_matrix=bt709,format=yuv420p,setsar=1','-c:v','libx264','-threads','2','-preset','ultrafast','-crf','17','-tune','stillimage','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(O/name)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for f in range(TOTAL):p.stdin.write(frame(f).tobytes())
    p.stdin.close();assert p.wait()==0
