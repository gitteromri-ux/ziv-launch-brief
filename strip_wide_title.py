"""9:1 elevator ribbon. Original title is a single photographic crop, never typeset."""
import cv2,numpy as np,subprocess
from PIL import Image
from pathlib import Path
cv2.setNumThreads(1)
D=Path(__file__).parent; O=Path('/dev/shm/ziv-strip-wide');O.mkdir(exist_ok=True,parents=True)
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
scale=226/max(red.shape[0],white.shape[0])
def resize(a):return cv2.resize(a,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
red,ar,white,aw=map(resize,(red,ar,white,aw))
gap=100; bh=max(red.shape[0],white.shape[0]);bw=white.shape[1]+gap+red.shape[1]
mark=np.zeros((bh,bw,3),'float32');ma=np.zeros((bh,bw,1),'float32')
for x,a,m in [(0,white,aw),(white.shape[1]+gap,red,ar)]:
    y=bh-a.shape[0];w=a.shape[1];mark[y:,x:x+w]=a;ma[y:,x:x+w,0]=m
print('title box',bw,bh,'pixels',flush=True)
# High-resolution real cloud texture at the right, no tank repetition.
clouds=C[2210:2660,1460:2450].astype('float32')
# The letter bed is the dark upper sky from the cover, not a navy overlay.
upper=cv2.resize(C[175:740,1720:2410],(W,H),interpolation=cv2.INTER_CUBIC).astype('float32')
veil=(.75*np.exp(-((X-.61)/.355)**6))[:,:,None]
def frame(i):
    t=i/25.;phase=(1-np.cos(2*np.pi*t/26))/2
    cx=((xs-785)*.60+12+12*phase).astype('float32');cy=(ys*.86+50-8*phase).astype('float32')
    sky=cv2.remap(clouds,cx,cy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    z=.421+.006*phase
    px=(xs/z+2+4*(1-phase)).astype('float32');py=((ys-.45*np.maximum(ys-195,0))/z+535-3*phase).astype('float32')
    photo=cv2.remap(wide,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype('float32')
    blend=sm((865-xs)/315)[:,:,None];bg=photo*blend+sky*(1-blend)
    # Exposure only. An identical factor on R, G and B retains the source hue;
    # soft highlight headroom prevents channel clipping in the sunset.
    field=ga(.17+.62*phase,.32,.17,.95)
    exposure=1+.13*phase*field-.13*ga(.50,.48,.12,1.4)
    exposure=np.minimum(exposure,255/np.maximum(1,bg.max(axis=2)))
    bg=bg*exposure[:,:,None];bg=bg*(1-veil)+upper*veil
    entry=sm(t/.68);leave=sm((26-t)/.52);yy=round((H-bh)/2+7*(1-entry));xx=round(W*.604-bw/2)
    bg[yy:yy+bh,xx:xx+bw]=bg[yy:yy+bh,xx:xx+bw]*(1-ma*entry*leave)+mark*ma*entry*leave
    return np.uint8(np.clip(bg,0,255))
if __name__=='__main__':
    cv2.imwrite(str(O/'wide-title-strip-static-2304x256.jpg'),frame(325),[cv2.IMWRITE_JPEG_QUALITY,97])
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','2304x256','-r','25','-i','-','-vf','scale=out_color_matrix=bt709,format=yuv420p,setsar=1','-an','-c:v','libx264','-preset','veryfast','-threads','2','-crf','15','-maxrate','7M','-bufsize','14M','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(O/'wide-title-strip-2304x256.mp4')],stdin=subprocess.PIPE)
    for i in range(N):proc.stdin.write(frame(i).tobytes())
    proc.stdin.close();assert proc.wait()==0
