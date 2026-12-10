from pathlib import Path
import cv2, numpy as np, zipfile, json
from PIL import Image,ImageDraw,ImageFont
p=Path('/dev/shm/ziv-corrections');out=p/'review';out.mkdir(exist_ok=True)
lens=[56,66,130,69,110,43,44,37,38,40,44,34,34,28,39,43,51]
names=['Opening cover','October 7 quotation','WhatsApp quotation','Israel passage','Flag and light reveal','Ehud Olmert','Gabi Ashkenazi','Reuven Rivlin','Ayala Procaccia','Itzik Ben-Israel','Karine Nahon','Bentzi Lieberman','Maya Lahat-Kerman','Rabbi Yitzhak Shapira','Yoav Limor','Israel Ziv','Closing cover']
bounds=np.cumsum([0]+lens);assert bounds[-1]==906
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
labels=[]; shots={}
def save(cap,k,name,dims):
 cap.set(cv2.CAP_PROP_POS_FRAMES,int(k));ok,f=cap.read();assert ok and f.shape[1::-1]==dims
 path=out/name;assert cv2.imwrite(str(path),f,[1,96]);return path
for kind,dims in [('lobby',(1920,1080)),('podium',(3840,2160)),('strip',(2304,256))]:
 cap=cv2.VideoCapture(str({'strip':Path('/dev/shm/ziv-1830-refined/strip-steady.mp4'),'lobby':p/'event-lobby-1080.mp4','podium':p/'event-podium-4k.mp4'}[kind]));assert cap.get(5)==25 and cap.get(7)==(650 if kind=='strip' else 906)
 if kind=='strip':
  for k in [0,325,649]:save(cap,k,'strip-%03d.jpg'%(k+1),dims)
 else:
  for i,(a,z) in enumerate(zip(bounds,bounds[1:])):
   k=int((a+z)//2);fn=f'{kind}-{i+1:02}.jpg';save(cap,k,fn,dims)
   if kind=='lobby':labels.append(f'{i+1:02}   {k/25:05.2f}s   {names[i]}');shots[i]=fn
 cap.release()
for first,last,title in [(0,5,'Opening and quotations'),(5,11,'Speakers 01–06'),(11,17,'Speakers 07–11 and closing')]:
 ims=Image.new('RGB',(1128,66+3*356+16),'#151619');d=ImageDraw.Draw(ims);d.text((18,19),title,font=font,fill='#ffffff')
 for j,i in enumerate(range(first,last)):
  x=16+(j%2)*556;y=64+(j//2)*356;im=Image.open(out/shots[i]).resize((540,304),Image.Resampling.LANCZOS);ims.paste(im,(x,y));d.text((x,y+310),labels[i],font=font,fill='#f6eee5')
 ims.save(out/f'overview-{first+1:02}.jpg',quality=92)
lines=['# Israel Ziv | Screenshots and review checklist','December 10 • 18:30 edition, refined • **36.24 seconds** • 25 fps','',
'Actual decoded video frames, not mockups. Every distinct screen is included at both main-screen sizes. Open an individual image at its native resolution using the index below. The strip has one title treatment; three captures show it across its lighting cycle.','',
'[Download all 37 native screenshots and this checklist](https://raw.githubusercontent.com/gitteromri-ux/ziv-launch-brief/main/review-dec10/dec10-screenshots-checklist.zip) · [Open the public event player](https://gitteromri-ux.github.io/ziv-launch-brief/venue.html?rev=900935cc-ready)','',
'## Review checklist','',
'- [x] **18:30 original preserved:** [30-second v8b archive](https://github.com/gitteromri-ux/ziv-launch-brief/releases/tag/preserved-1830-v8b). The revised cut uses its flag, clouds and starburst reveal.','- [x] **Opening:** the photographed cover title reads כך נפלנו כך נקום on one line; the book’s subtitle and author text appear below. No portrait book mockup.','- [x] **Quotation selection:** the first quotation, the single WhatsApp quotation, and the final Israel passage remain. The discarded cohesion quotation and the “מרוב שפחדנו” quotation do not appear.','- [x] **Lettering:** the words appear together on a fixed baseline. No letter-by-letter entrance in either main video or the strip. בוואטסאפ stays bold; only ישראל is blue in עוד ישראל אמיתית.','- [x] **Flag sequence:** the last two quote screens use the same flag shot. The light rises through the reveal, with a 4.40-second hold for עוד ישראל אמיתית; the lit flag remains behind the speakers. Sunset cloud color comes from the jacket. The speaker background is a held image, not continuous flag footage.','- [x] **Speaker program:** all 11 names appear, Olmert first and Ashkenazi second. Names are set at 116 px and role lines at 76 px on the 1080p canvas. Roles are shortened for the venue screen; Rabbi Yitzhak Shapira has no separate role line on the printed program.','- [x] **Closing and credit:** the closing cover artwork fills the landscape screen. קרדיט צילום: זיו קורן is on the opening and closing frames only.','- [x] **Files checked:** all three output streams were checked. Lobby 1920 × 1080 and podium 3840 × 2160: 906 frames each. Strip 2304 × 256: 650 frames (26 seconds).','',
'**Reading-time check:** Speaker cards run 1.12–1.76 seconds. The longest titles merit a final readability check from the actual venue viewing distance; these screenshots cannot establish that.','',
'## All 17 main-film screens','','![Opening and quotations](overview-01.jpg)','','![Speaker screens 6 through 11](overview-06.jpg)','','![Speaker screens 12 through 16 and closing](overview-12.jpg)','','## Native-resolution index','','| Screen | Content | On screen (seconds) | Capture / frame¹ | Native screenshots |','|---:|---|---:|---:|---|']
for i,(a,z) in enumerate(zip(bounds,bounds[1:])):
 k=int((a+z)//2);lines.append(f'| {i+1:02} | {names[i]} | {a/25:.2f}–{z/25:.2f} | {k/25:.2f}s / {k+1} | [Lobby](lobby-{i+1:02}.jpg) · [4K podium](podium-{i+1:02}.jpg) |')
lines+=['','¹ Frame numbers start at 1; time starts at 0. Interval end times are exclusive.','','## Elevator strip | 2304 × 256','']
for k in (0,325,649): lines+=[f'**{k/25:.2f}s · frame {k+1}**',f'![Strip frame {k+1}](strip-{k+1:03}.jpg)','']
(out/'README.md').write_text('\n'.join(lines)+'\n')
with zipfile.ZipFile(p/'dec10-screenshots-checklist.zip','w') as z:
 for f in sorted(out.iterdir()):z.write(f,f.name)
with zipfile.ZipFile(p/'corrected-frames.zip','w') as z:
 for i in range(1,18):z.write(out/f'lobby-{i:02}.jpg',f'{i:02}.jpg')
print('native',len(list(out.glob('lobby-*')))+len(list(out.glob('podium-*')))+len(list(out.glob('strip-*'))),'zip', (p/'dec10-screenshots-checklist.zip').stat().st_size)
