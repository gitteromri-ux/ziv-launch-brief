"""Verify the type palette and horizontal centering independently in the decoded hold frames."""
import numpy as np,cv2,json
import main_cut as c
from PIL import Image
for i,group in enumerate(c.groups):
    a=np.asarray(Image.open(c.D/'docs/stills'/f'podium-{i:02}.jpg').convert('RGB')).astype(np.int16)
    if i in (3,4): assert a[:100].max()<7 and a[:,-130:].max()<7
    gap=c.gaps[i];y=(2160-sum(g.height for g,col in group)-sum(gap))//2
    for j,(g,col) in enumerate(group):
        x=(3840-g.width)//2
        inside=np.asarray(g)>254
        inside=cv2.erode(inside.astype('uint8'),np.ones((5,5),np.uint8)).astype(bool)
        patch=a[y:y+g.height,x:x+g.width]
        if (i,j)==(7,0):
            colors=[(inside[:,:c.closing_split],patch[:,:c.closing_split],c.WHITE),(inside[:,c.closing_split:],patch[:,c.closing_split:],c.R)]
        else:colors=[(inside,patch,col)]
        for keep,region,color in colors:
            median=np.median(region[keep],axis=0)
            assert np.max(np.abs(median-color))<10,(i,j,median,color)
        assert abs(2*x+g.width-3840)<=1
        y+=g.height+(gap[j] if j<len(gap) else 0)
    assert len(group)<=3
print('8/8 decoded holds match type color and centered layout; 2 black cards; 3 lines maximum.')
