"""Verify exported frames, holds and black endpoints; extract stills from the actual masters."""
from pathlib import Path
import subprocess as sp,json
import cv2,numpy as np
from PIL import Image
import main_cut as c
from fontTools.ttLib import TTFont
cm=TTFont(c.D/'type/heebo/Heebo.ttf').getBestCmap()
assert all(ord(ch) in cm for group in c.quotes for line in group for ch in line)
assert sum('ישראל זיו' in x for group in c.quotes for x in group)==1
results={}
for nm,wh in [('podium-4k',(3840,2160)),('lobby-1080',(1920,1080))]:
    path=c.O/(nm+'.mp4')
    stream=json.loads(sp.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(path)]))['streams']
    assert len(stream)==1
    s=stream[0];assert (s['width'],s['height'])==wh and s['codec_name']=='h264' and s['r_frame_rate']=='25/1' and float(s['duration'])==26 and int(s['nb_frames'])==650
    dec=sp.Popen(['ffmpeg','-loglevel','error','-threads','2','-i',str(path),'-vf','scale=480:270:flags=area','-pix_fmt','rgb24','-f','rawvideo','-'],stdout=sp.PIPE)
    sample={round(t*25) for t in c.TIMES}|{round(t*25)+off for t in c.T[1:-1] for off in [-4,0,4,8]}|{0,649,635}
    largest=0;worst=0;prev=None;flag={}
    for f in range(650):
        a=np.frombuffer(dec.stdout.read(480*270*3),np.uint8).reshape(270,480,3)
        if f in (0,649):assert int(a.max())<=4
        if prev is not None:largest=max(largest,abs(float(a.mean())-prev))
        prev=float(a.mean())
        if f in sample:
            wanted=np.asarray(c.frame(f).resize((480,270),Image.Resampling.BOX)).astype(float)
            err=np.abs(wanted-a).mean();worst=max(worst,err)
            assert err<4.2,(nm,f,err)
        if f in (round(8.35*25),round(18.1*25)):
            flag[f]=round(float(a[92:140,52:90].mean()),2)
    assert dec.wait()==0 and len(flag)==2 and list(flag.values())[1]>list(flag.values())[0]+15
    for j,t in enumerate(c.TIMES):
        stem='podium' if wh[0]==3840 else 'lobby'
        sp.run(['ffmpeg','-loglevel','error','-y','-threads','1','-ss',str(round(25*t)/25),'-i',str(path),'-frames:v','1','-q:v','2',str(c.D/'docs/stills'/f'{stem}-{j:02}.jpg')],check=True)
    results[nm]=dict(width=wh[0],height=wh[1],duration=26,frames=650,endpoint='black',sampled_frames=len(sample),largest_mean_frame_step=round(largest,3),max_reference_difference=round(worst,3),flag_mean_rgb=flag)
    print(nm,results[nm],flush=True)
(c.O/'qa.json').write_text(json.dumps(results,indent=2))
