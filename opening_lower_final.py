"""One-line cover-art opening. Use the cover lettering and retain its proportions."""
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageFont,ImageDraw
D=Path(__file__).parent
def make_opening(S):
    c=cv2.imread(str(D/'materials/cover-front.jpg'))
    b=cv2.imread(str(D/'materials/widescreen-v9-end.jpg'))
    yy,xx=np.mgrid[:1080,:1920]
    B,G,R=b.astype(float).transpose(2,0,1)
    window=(xx>716)&(xx<1210)&(yy>72)&(yy<629)
    ink=((np.minimum(np.minimum(R,G),B)>162)|((R-np.maximum(G,B)>59)&(yy<235)))&window
    mask=cv2.dilate(ink.astype('uint8')*255,np.ones((9,9),np.uint8))
    b=cv2.inpaint(b,mask,9,cv2.INPAINT_TELEA)
    board=Image.fromarray(cv2.cvtColor(b,cv2.COLOR_BGR2RGB)).resize((1920*S,1080*S),Image.Resampling.LANCZOS).convert('RGBA')
    # Neutral photographic burn in the lower half. No condensed font, no horizontal scaling.
    shade=np.clip(.30*np.exp(-((yy-697)/265)**2),0,1)
    alpha=Image.fromarray((shade*255).astype('uint8')).resize(board.size,Image.Resampling.BICUBIC)
    dim=Image.new('RGBA',board.size,(21,18,23));dim.putalpha(alpha);board=Image.alpha_composite(board,dim)
    # Pull title, descriptor and author directly from the printed cover.
    def art(box,red=False):
        x0,y0,x1,y1=box
        a=cv2.cvtColor(c[y0:y1,x0:x1],cv2.COLOR_BGR2RGB).astype(float);r,g,b=a.transpose(2,0,1)
        m=np.clip((r-np.maximum(g,b)-20)/145 if red else (np.minimum(np.minimum(r,g),b)-70)/146,0,1)
        m=m*m*(3-2*m);ys,xs=np.where(m>.12);sl=np.s_[max(0,ys.min()-1):ys.max()+2,max(0,xs.min()-1):xs.max()+2]
        return Image.fromarray(np.dstack((a,m*255))[sl].astype('uint8'))
    words=[]
    for box,color in [((175,225,1740,748),True),((175,749,1740,1185),False)]:
        a=art(box,color);cols=np.where(np.asarray(a)[:,:,3].max(0)>40)[0]
        gaps=np.diff(cols);split=(int(cols[np.argmax(gaps)])+int(cols[np.argmax(gaps)+1]))//2
        # Both words retain their original cap-height, baseline, proportions and ink.
        words.extend([a.crop((split+1,0,a.width,a.height)),a.crop((0,0,split+1,a.height))])
    def trim(im):
        b=im.getchannel('A').getbbox();return im.crop((b[0],0,b[2],im.height))
    words=list(map(trim,words))
    scale=205*S/max(a.height for a in words)
    words=[a.resize((round(a.width*scale),round(a.height*scale)),Image.Resampling.LANCZOS) for a in words]
    target=round(1630*S);gap=(target-sum(a.width for a in words))/3
    pos=(1920*S+target)/2
    for a in words:
        pos-=a.width;board.alpha_composite(a,(round(pos),round(655*S-a.height)));pos-=gap
    def sized(a,height):
        h=round(height*S);return a.resize((round(a.width*h/a.height),h),Image.Resampling.LANCZOS)
    desc=sized(art((210,1195,1420,1380)),78)
    rank=sized(art((210,1390,1330,1560)),67)
    author=sized(art((210,1590,1400,1935)),75)
    board.alpha_composite(desc,((1920*S-desc.width)//2,round(706*S)))
    span=rank.width+author.width+30*S;x=(1920*S-span)//2
    board.alpha_composite(author,(x,round(875*S)-author.height))
    board.alpha_composite(rank,(x+author.width+30*S,round(875*S)-rank.height))
    return board.convert('RGB')
