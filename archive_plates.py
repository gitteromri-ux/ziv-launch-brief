"""Extract the actual Dec 9 18:30 flag reveal; restore the baked-in caption area."""
import cv2,numpy as np
from pathlib import Path
P=Path('/dev/shm/ziv-1830-refined');P.mkdir(exist_ok=True)
cap=cv2.VideoCapture('/dev/shm/ziv-v8b-reference.mp4')
def get(f):
    cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok;return im
def grade(im):
    # Lift shadowed cloud detail; preserve the cool photographic sky, with restrained warmth.
    u=im.astype(np.float32)/255; lum=u.mean(2,keepdims=True)
    return np.uint8(255*np.clip((u**.89)*.99+(lum*(1-lum))*np.array([.010,.020,.065]),0,1))
cv2.imwrite(str(P/'tank.jpg'),grade(get(170)),[1,97])
bright=get(603);x0,x1,y0,y1=290,1630,440,650
def roi(a):return a[y0:y1,x0:x1]
v=roi(bright).astype(np.float32);smooth=cv2.GaussianBlur(v,(0,0),5)
edges=(np.max(np.abs(v-smooth),2)>7).astype('uint8')*255
# Local threshold selects the photographed letter strokes rather than the whole sky.
mask=cv2.dilate(edges,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
def clean(im):
    # Reconstruct just the old caption band from unlettered sky on its two sides.
    # Sample along light rays instead of smearing the type or breaking the flagpole.
    yy,xx=np.mgrid[430:635,305:1615].astype('float32')
    z=np.clip((yy-430)/205,0,1); gx,gy=868.,334.
    def sample(y):
        rx=gx+(xx-gx)*(y-gy)/np.maximum(yy-gy,1)
        return cv2.remap(cv2.medianBlur(im,7),rx.astype('float32'),np.full_like(xx,y),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    fill=(sample(427)*(1-z[:,:,None])+sample(638)*z[:,:,None])
    a=np.minimum.reduce([np.clip((yy-430)/20,0,1),np.clip((635-yy)/23,0,1),np.clip((xx-305)/30,0,1),np.clip((1615-xx)/32,0,1)])
    # Pole coordinate is measured from intact pixels below the original text.
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('float32')
    def pole(y):
        row=gray[y,425:720];sc=cv2.GaussianBlur(row.reshape(1,-1),(31,1),0).ravel()-row
        return 425+np.argmax(sc)
    p1,p2=pole(670),pole(820);px=p1+(yy-670)*(p2-p1)/150.
    if abs(p2-p1)<32:
        ink=np.exp(-((xx-px)/1.65)**2)*.71
        fill*=1-ink[:,:,None]
    im=im.copy();src=im[430:635,305:1615];src[:]=np.uint8(np.clip(src*(1-a[:,:,None])+fill*a[:,:,None],0,255))
    return grade(im)
for f in range(558,615):
    cv2.imwrite(str(P/f'flag-{f}.jpg'),clean(get(f)),[1,96])
