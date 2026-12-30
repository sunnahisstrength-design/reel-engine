"""Cut raw takes into one 1080x1920 portrait base: speaker centred, plain wall carried up above for headroom. -> base.mp4 (video), voice.wav
segs: list of (take file, take start in raw s, a, b) in raw seconds; HOLD gaps are inserted by the plan, not here."""
import json,subprocess,sys,os
import numpy as np,cv2,wave
from multiprocessing import Pool
FPS=30;SR=48000;W,H=1080,1920
C=json.load(open('cut.json'));SC=C.get('scale',.82)          # 1920-high take -> SC*1920 high
def seg(i):
    s=C['segs'][i];n=round((s['b']-s['a'])*FPS);t=s['a']-C['takes'][s['take']]['start'];f=C['takes'][s['take']]['file']
    SC=s.get('sc',globals()['SC']);h=round(1920*SC/2)*2;w=round(C.get('cw',1440)*SC/2)*2;x0=round((w-W)/2+s.get('dx',0)*SC);x0=max(0,min(w-W,x0));top=H-h
    r=subprocess.Popen(['ffmpeg','-v','error','-ss',f'{t:.4f}','-i',f,'-an','-vf',f'scale={w}:{h}:flags=lanczos,crop={W}:{h}:{x0}:0','-frames:v',str(n),'-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE,bufsize=W*h*3)
    e=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv','-c:v','libx264','-preset','fast','-crf','12','-g','15','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',f'seg{i:02d}.mp4'],stdin=subprocess.PIPE)
    k=0;g=np.random.default_rng(i)
    for _ in range(n):
        b=r.stdout.read(W*h*3)
        if len(b)==W*h*3: k+=1;im=np.frombuffer(b,np.uint8).reshape(h,W,3)
        row=cv2.GaussianBlur(im[2:26].astype(np.float32).mean(0)[None],(0,0),60,borderType=cv2.BORDER_REPLICATE)[0]
        up=np.repeat(row[None],top+40,0)
        up+=g.normal(0,1.1,up.shape[:2])[...,None]
        o=np.empty((H,W,3),np.float32);o[top:]=im;o[:top]=up[:top]
        m=np.linspace(0,1,40)[:,None,None];o[top:top+40]=up[top:]*(1-m)+im[:40]*m
        e.stdin.write(np.clip(o,0,255).astype(np.uint8).tobytes())
    e.stdin.close();e.wait();r.wait();return n,k
def main():
    N=len(C['segs'])
    with Pool(4) as p: res=p.map(seg,range(N),chunksize=1)
    print(res)
    for x in C.get('extra',[]):                                                 # silent stretches kept for a background (reaction moments)
        C['segs'].append(x);seg(len(C['segs'])-1);os.replace(f"seg{len(C['segs'])-1:02d}.mp4",x['name']+'.mp4');C['segs'].pop()
    open('l.txt','w').write(''.join(f"file 'seg{i:02d}.mp4'\n" for i in range(N)))
    subprocess.run('ffmpeg -y -v error -f concat -safe 0 -i l.txt -c copy base.mp4',shell=True,check=True)
    voice([r[0] for r in res])
def voice(ns):
    out=[]
    for i,s in enumerate(C['segs']):
        tk=C['takes'][s['take']]
        x=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',tk['file'],'-ac','1','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout,np.float32)
        a=round((s['a']-tk['start'])*SR);n=ns[i]*SR//FPS;y=x[a:a+n].copy();y=np.pad(y,(0,n-len(y)))
        m=int(.008*SR);y[:m]*=np.linspace(0,1,m);y[-m:]*=np.linspace(1,0,m);out.append(y)
    v=np.concatenate(out);w=wave.open('voice.wav','wb');w.setnchannels(1);w.setsampwidth(2);w.setframerate(SR);w.writeframes((np.clip(v,-1,1)*32767).astype(np.int16).tobytes())
    print('seconds',len(v)/SR)
if __name__=='__main__':
    if 'voice' in sys.argv: voice([round((s['b']-s['a'])*FPS) for s in C['segs']])       # sound only: same cuts, no picture
    else: main()
