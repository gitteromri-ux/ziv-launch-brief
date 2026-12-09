(() => {
  'use strict';
  const config = document.querySelector('script[data-review-form]').dataset;
  const fps = 25;
  const pad = n => String(n).padStart(2,'0');
  for (const v of document.querySelectorAll('main video')) {
    const section = v.closest('section'), name = section.querySelector('h2').textContent;
    const button = document.createElement('button'), panel = document.createElement('div');
    button.type = 'button'; button.textContent = 'הערה על הפריים הנוכחי';
    panel.hidden = true;
    section.querySelector('nav').append(button); section.append(panel);
    let last = null, pinned = null;
    if (v.requestVideoFrameCallback) {
      const tick = (_, meta) => { last = meta.mediaTime; v.requestVideoFrameCallback(tick); };
      v.requestVideoFrameCallback(tick);
    }
    v.addEventListener('seeking', () => { last = null; });
    button.onclick = () => {
      if (v.seeking) return;
      v.pause();
      const mediaTime = last !== null && Math.abs(last-v.currentTime)<.081 ? last : v.currentTime;
      const max = Number.isFinite(v.duration) ? Math.round(v.duration*fps)-1 : Infinity;
      const index = Math.min(max,Math.max(0,Math.floor(mediaTime*fps+.00001)));
      if(pinned===index && !panel.hidden) {panel.scrollIntoView({block:'nearest'});return;}
      if(pinned!==null && !panel.hidden && !confirm('להחליף פריים? טיוטה שלא נשלחה לא תישמר.')) return;
      const code = [Math.floor(index/1500),Math.floor(index/25)%60,index%25].map(pad).join(':');
      const file = new URL(v.currentSrc || v.src).pathname.split('/').pop();
      const ref = name+' | '+file+' | frame '+(index+1)+' (1-based) | '+code+' @25fps';
      const url = new URL(config.reviewForm); url.searchParams.set(config.frameField, ref);
      const label = document.createElement('p'); label.textContent = name+' · פריים '+(index+1)+' · '+code;
      label.style.cssText='margin:14px 0 8px;font-weight:600';
      const form = document.createElement('iframe'); form.title='שליחת הערה: '+ref; form.src=url.href;
      form.style.cssText='width:100%;height:410px;border:0;background:white;border-radius:6px';
      panel.replaceChildren(label,form); panel.hidden=false; pinned=index;
    };
  }
})();
