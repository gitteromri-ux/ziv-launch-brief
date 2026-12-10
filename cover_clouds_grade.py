import cv2,numpy as np
from pathlib import Path
cv2.setNumThreads(2)
root=Path(__file__).parent; src=Path('/dev/shm/ziv-1830-refined');out=Path('/dev/shm/ziv-corrections')
y,x=np.mgrid[:1080,:1920].astype('float32');x/=1920;y/=1080
def g(cx,cy,sx,sy):return np.exp(-((x-cx)/sx)**2-((y-cy)/sy)**2)
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
# Use hue and cloud texture sampled from an unlettered section of the real jacket sky.
sky=cv2.imread(str(root/'materials/widescreen-v9-end.jpg'))[430:800,0:595]
sky=cv2.resize(sky,(1920,1080),interpolation=cv2.INTER_CUBIC);pal=cv2.cvtColor(sky,cv2.COLOR_BGR2LAB).astype('float32')
grain=cv2.GaussianBlur(pal[:,:,0],(0,0),6)-cv2.GaussianBlur(pal[:,:,0],(0,0),55)
field=np.clip(.92*g(.16,.46,.44,.33)+.59*g(.67,.53,.37,.27),0,.95)
for name in ['tank.jpg']+[f'flag-{n}.jpg' for n in range(558,615)]:
 im=cv2.imread(str(src/name)); lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype('float32')
 # Dark fabric and the blue ink retain their existing cast; highlights retain their white core.
 l=lab[:,:,0]/255
 keep=smooth((l-.10)/.22)*(1-.84*smooth((l-.76)/.19))
 protect=g(.255,.30,.115,.14)
 w=(.78*field*keep*(1-.82*protect)).astype('float32')
 if name=='tank.jpg':
    w=.73*field*smooth((l-.025)/.17)*(1-.85*g(.16,.28,.10,.16))*(1-smooth((y-.50)/.30))
 for j in (1,2):
    lab[:,:,j]=128+(1-w*.6)*(lab[:,:,j]-128)+w*(pal[:,:,j]-128)*1.00
 lab[:,:,0]+=w*(7+grain*.35)
 cv2.imwrite(str(out/name),cv2.cvtColor(np.uint8(np.clip(lab,0,255)),cv2.COLOR_LAB2BGR),[1,97])
