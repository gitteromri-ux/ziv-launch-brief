import subprocess as sp,numpy as np,cv2,sys,json
from pathlib import Path
import render as r
from fontTools.ttLib import TTFont
cm=TTFont(r.F).getBestCmap()
assert all(ord(c) in cm for a in r.cards for l in a for c in l)
for file in sys.argv[1:]:
    meta=json.loads(sp.check_output(['ffprobe','-v','error','-show_streams','-of','json',file]))['streams']
    assert len(meta)==1
    s=meta[0];assert s['codec_name']=='h264' and s['r_frame_rate']=='25/1' and float(s['duration'])==26 and int(s['nb_frames'])==650
    p=sp.Popen(['ffmpeg','-v','error','-threads','2','-i',file,'-vf','scale=960:540:flags=area,format=gray','-f','rawvideo','-'],stdout=sp.PIPE)
    stats={'frame_count':0,'min_lit_glyph_coverage':1,'unexpected_bright_pixels':0,'max_global_mean_step':0}
    prev=None
    for f in range(650):
        a=np.frombuffer(p.stdout.read(960*540),dtype='uint8').reshape(540,960)
        if f in (0,649):assert a.max()<=3
        if prev is not None:stats['max_global_mean_step']=max(stats['max_global_mean_step'],abs(float(a.mean())-prev))
        prev=float(a.mean()); t=f/25;i=min(7,np.searchsorted(r.T,t,side='right')-1);q=t-r.T[i];end=r.T[i+1]-t
        assert r.T[i]<=t<r.T[i+1]
        gs=r.glyphs[i];gap=52 if i in (0,7) else 47
        y=(2160-sum(g.shape[0] for g in gs)-gap*(len(gs)-1))//2
        expected=np.zeros((2160,3840),np.uint8)
        fade=min(r.sm(t/.52),r.sm((25.96-t)/.96))
        for j,g in enumerate(gs):
            on=r.sm((q-j*.105)/(.54 if i==0 else .44));off=1 if i==7 else r.sm((end-.017-(len(gs)-1-j)*.045)/.245)
            yy=y+round(32*(1-on)-13*(1-off));xx=(3840-g.shape[1])//2+round(10*(1-on))
            expected[yy:yy+g.shape[0],xx:xx+g.shape[1]]=(g*float(on*off*fade)).astype('uint8');y+=g.shape[0]+gap
        m=cv2.resize(expected,(960,540),interpolation=cv2.INTER_AREA)
        strong=m>239
        if np.count_nonzero(strong)>30:
            hit=float(np.mean(a[strong]>195));stats['min_lit_glyph_coverage']=min(hit,stats['min_lit_glyph_coverage'])
            assert hit>.98,(f,hit)
        stray=int(np.count_nonzero((a>176)&(cv2.dilate(m,np.ones((3,3),np.uint8))<10)))
        stats['unexpected_bright_pixels']+=stray
        assert stray<=2,(f,stray)
        stats['frame_count']+=1
    assert not p.stdout.read(1);assert p.wait()==0
    print(file,s['width'],s['height'],s.get('bit_rate'),stats,flush=True)
