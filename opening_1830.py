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
    def phrase(y0,y1,isred):
        a=cv2.cvtColor(c[y0:y1,175:1740],cv2.COLOR_BGR2RGB).astype(float);r,g,b=a.transpose(2,0,1)
        m=np.clip((r-np.maximum(g,b)-20)/145 if isred else (np.minimum(np.minimum(r,g),b)-62)/150,0,1)
        m=m*m*(3-2*m);ys,xs=np.where(m>.12);sl=np.s_[ys.min()-1:ys.max()+2,xs.min()-1:xs.max()+2]
        return Image.fromarray(np.dstack((a,m*255))[sl].astype('uint8'))
    red,white=phrase(225,748,True),phrase(749,1185,False)
    scale=(1430-94)*S/(red.width+white.width)
    red,white=[a.resize((round(a.width*scale),round(a.height*scale)),Image.Resampling.LANCZOS) for a in (red,white)]
    baseline=round(304*S);x=round((1920*S-red.width-white.width-94*S)/2)
    for im,px in [(white,x),(red,x+white.width+94*S)]:board.alpha_composite(im,(px,baseline-im.height))
    def art(box,red=False):
        x0,y0,x1,y1=box
        a=cv2.cvtColor(c[y0:y1,x0:x1],cv2.COLOR_BGR2RGB).astype(float);r,g,b=a.transpose(2,0,1)
        m=np.clip((r-np.maximum(g,b)-20)/145 if red else (np.minimum(np.minimum(r,g),b)-70)/146,0,1)
        m=m*m*(3-2*m);ys,xs=np.where(m>.12);sl=np.s_[max(0,ys.min()-1):ys.max()+2,max(0,xs.min()-1):xs.max()+2]
        return Image.fromarray(np.dstack((a,m*255))[sl].astype('uint8'))
    def sized(a,height):
        h=round(height*S);return a.resize((round(a.width*h/a.height),h),Image.Resampling.LANCZOS)
    desc=sized(art((210,1195,1420,1380)),72)
    rank=sized(art((210,1390,1330,1560)),61)
    author=sized(art((210,1590,1400,1935)),70)
    board.alpha_composite(desc,((1920*S-desc.width)//2,round(354*S)))
    span=rank.width+author.width+30*S;x=(1920*S-span)//2
    board.alpha_composite(author,(x,round(529*S)-author.height))
    board.alpha_composite(rank,(x+author.width+30*S,round(529*S)-rank.height))
    return board.convert('RGB')
