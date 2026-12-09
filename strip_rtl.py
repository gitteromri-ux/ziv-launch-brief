"""9:1 elevator ribbon. Original title is a single photographic crop, never typeset."""
import cv2,numpy as np,subprocess
from PIL import Image
from pathlib import Path
cv2.setNumThreads(1)
D=Path(__file__).parent; O=Path('/dev/shm/ziv-hebrew');O.mkdir(exist_ok=True,parents=True)
W,H,N=2304,256,650
C=cv2.imread(str(D/'materials/cover-front.jpg')); wide=cv2.imread(str(D/'materials/widescreen-v9-end.jpg'))
ys,xs=np.mgrid[:H,:W].astype('float32');X=xs/W;Y=ys/H
def sm(x):
    a=np.clip(x,0,1);return a*a*(3-2*a)
def ga(x,y,w,h):return np.exp(-((X-x)/w)**2-((Y-y)/h)**2)
# Remove the ending frame's overprinted author area using the registered,
# unlettered matching photograph from the source cover, not generated imagery.
M=np.float32([[.74843867*.4,.00006281532*.4,591.108016],[-.00006281532*.4,.74843867*.4,-55.60946]])
plate=cv2.warpAffine(C,M,(1920,1080),flags=cv2.INTER_AREA)
vv,uu=np.mgrid[:1080,:1920];m=(sm((uu-602)/38)*sm((1295-uu)/45)*sm((vv-512)/14)*sm((775-vv)/45))[:,:,None]
wide=np.uint8(np.clip(wide*(1-m)+plate*m,0,255))
# Both title phrases are lifted from the original cover. Each stays unwarped.
def isolate(y0,y1,red):
    a=C[y0:y1,175:1740].astype('float32');B,G,R=a.transpose(2,0,1)
    strength=(R-np.maximum(B,G)-18)/145 if red else (np.minimum(np.minimum(R,G),B)-64)/148
    m=sm(strength).astype('float32');yy,xx=np.where(m>.25)
    r=(slice(max(0,yy.min()-2),min(m.shape[0],yy.max()+3)),slice(max(0,xx.min()-2),min(m.shape[1],xx.max()+3)))
    return a[r],m[r]
red,ar=isolate(225,748,True);white,aw=isolate(749,1185,False)
scale=150/max(red.shape[0],white.shape[0])
def resize(a):return cv2.resize(a,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
red,ar,white,aw=map(resize,(red,ar,white,aw))
gap=92; bh=max(red.shape[0],white.shape[0]);bw=white.shape[1]+gap+red.shape[1]
mark=np.zeros((bh,bw,3),'float32');ma=np.zeros((bh,bw,1),'float32')
for x,a,m in [(0,white,aw),(white.shape[1]+gap,red,ar)]:
    y=bh-a.shape[0];w=a.shape[1];mark[y:,x:x+w]=a;ma[y:,x:x+w,0]=m
print('title box',bw,bh,'pixels',flush=True)
# Camera follows one continuous registered panorama. No panels or type box.
from scipy.interpolate import PchipInterpolator
col=xs[0]; ux=PchipInterpolator([0,240,520,760,1000,1450,1900,2303],[290,790,1310,1480,1580,1710,1810,1910])(col).astype('float32')[None,:]
rise=sm((ux-1300)/400)
camY=(535-48*rise);camScale=(1.87-.30*rise)
def glyphs(art,alpha):
    p=np.where(np.any(alpha>.15,axis=0))[0];g=np.split(p,np.where(np.diff(p)>1)[0]+1)
    cuts=[0]+[(int(a[-1])+int(b[0]))//2 for a,b in zip(g,g[1:])]+[alpha.shape[1]]
    return [(l,art[:,l:r],alpha[:,l:r]) for l,r in reversed(list(zip(cuts,cuts[1:])))]
rletters=glyphs(red,ar);wletters=glyphs(white,aw)
assert len(rletters)==7 and len(wletters)==6
def letters(bg,items,x,y,t,onsets,exit):
    for (offset,art,alpha),on in zip(items,onsets):
        age=t-on
        if age<=0:continue
        u=sm(age/.13);m=(alpha*u*sm(exit))[:,:,None];h,w=alpha.shape
        xx=round(x+offset);yy=round(y+5*(1-u))
        bg[yy:yy+h,xx:xx+w]=bg[yy:yy+h,xx:xx+w]*(1-m)+art*m
def frame(i):
    t=i/25;cycle=t/26;drift=(1-np.cos(2*np.pi*cycle))/2
    sky=sm((X-.24)/.16)*(1-sm((Y-.51)/.20))
    breeze=np.sin(2*np.pi*cycle+.72*X)-np.sin(.72*X)
    px=(ux+12*drift+4*np.sin(2*np.pi*cycle)+sky*(13*breeze+5*drift)).astype('float32')
    py=(camY+ys*camScale-9*drift+sky*4*breeze).astype('float32')
    bg=cv2.remap(wide,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101).astype('float32')
    # Moving exposure follows the sunset; original cloud hue is retained.
    light=.19*np.exp(-((X-(.10+.80*drift))/.18)**2)*(.65+.35*(1-Y))
    # Hope cue: a sustained, feathered exposure rise behind the WHITE phrase.
    # A weaker photographic sweep keeps travelling through it as the title holds.
    riseCue=sm((t-1.35)/1.45)*sm((26-t)/1.40)
    hope=np.exp(-((X-.39)/.15)**2-((Y-.43)/.82)**2)
    gain=.87+.12*(1-X)+light-.15*sm((X-.35)/.48)+riseCue*hope*(.48+.10*np.sin(4*np.pi*cycle))
    bg*=np.minimum(gain,255/np.maximum(1,bg.max(axis=2)))[:,:,None]
    left=(W-bw)/2
    # Red phrase leads; white phrase answers; both then settle on one baseline.
    yy=(H-bh)/2
    letters(bg,rletters,left+white.shape[1]+gap,yy+bh-red.shape[0],t,[.15,.31,.57,.73,.89,1.05,1.21],(26-t)/1.05)
    letters(bg,wletters,left,yy+bh-white.shape[0],t,[1.52,1.69,1.98,2.15,2.32,2.49],(25.6-t)/1.1)
    return np.uint8(np.clip(bg,0,255))
if __name__=='__main__':
    cv2.imwrite(str(O/'center-strip-static-2304x256.jpg'),frame(325),[cv2.IMWRITE_JPEG_QUALITY,97])
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','2304x256','-r','25','-i','-','-vf','scale=out_color_matrix=bt709,format=yuv420p,setsar=1','-an','-c:v','libx264','-preset','veryfast','-threads','2','-crf','15','-maxrate','7M','-bufsize','14M','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(O/'hebrew-strip.mp4')],stdin=subprocess.PIPE)
    for i in range(N):proc.stdin.write(frame(i).tobytes())
    proc.stdin.close();assert proc.wait()==0
