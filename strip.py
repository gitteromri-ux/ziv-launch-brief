from pathlib import Path
import cv2,numpy as np,subprocess
from PIL import Image
import render as r
out=Path('/tmp/ziv');w,h=2304,256
background=cv2.resize(r.bg[600:1040],(w,h))
g=r.glyph(r.title,225,1800)
lut=np.stack([np.interp(np.arange(256),[0,50,115,240],v) for v in ([5,33,90,242],[10,49,114,242],[18,68,136,242])],axis=1).astype('uint8')
pr=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','2304x256','-r','25','-i','-','-vf','scale=out_color_matrix=bt709,format=yuv420p,setsar=1','-an','-c:v','libx264','-threads','2','-preset','veryfast','-b:v','6M','-minrate','6M','-maxrate','6M','-bufsize','6M','-x264-params','nal-hrd=cbr','-g','50','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',str(out/'elevator-strip-2304x256.mp4')],stdin=subprocess.PIPE)
for f in range(650):
    t=f/25;z=1+.026*r.sm(t/26)
    m=np.float32([[z,0,(1-z)*w*.45],[0,z,(1-z)*h*.55]])
    b=cv2.warpAffine(background,m,(w,h),borderMode=cv2.BORDER_REPLICATE)
    a=r.sm(t/.63)
    r.paste(b,g,(w-g.shape[1])//2,(h-g.shape[0])//2+round(5*(1-a)),a)
    rgb=lut[b];fade=min(r.sm(t/.48),r.sm((25.96-t)/.96))
    if fade<1:rgb=cv2.convertScaleAbs(rgb,alpha=fade)
    pr.stdin.write(memoryview(rgb))
pr.stdin.close();assert pr.wait()==0
