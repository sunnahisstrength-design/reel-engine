import sys,json,os,subprocess,glob
sys.path.insert(0,os.environ.get('ENG','/home/user/reel-engine'))
from multiprocessing import Pool
P=json.load(open('plan.json'));W,H=[int(v) for v in os.environ.get('SIZE','720x1280').split('x')];BR=os.environ.get('BR','/home/user/w/br3');os.makedirs('ch',exist_ok=True)
F={s['src']:('base.mp4' if s['src']=='base' else s['src']+'.mp4' if s['src'].startswith('pop') else f"{BR}/{s['src']}.mp4") for s in P['shots']}
def one(i):
    os.environ['OMP_NUM_THREADS']='1';import cv2;cv2.setNumThreads(1);import compose
    s=P['shots'][i];o=f'ch/{i:03d}.mp4'
    import hashlib;key=hashlib.md5(json.dumps([s,[b for b in P['blocks'] if b['s']<s['e'] and b['e']>s['s']],W,H,os.environ.get('CRF')],sort_keys=True).encode()).hexdigest()
    kf=o+'.key'
    if os.path.exists(o) and os.path.exists(kf) and open(kf).read()==key:return o
    compose.render(P,F,o,W,H,model='../rvm.onnx',crf=int(os.environ.get('CRF','17')),preset='fast',span=(s['s'],s['e']),msize=(540,960));open(kf,'w').write(key);return o
def hook():
    import render as R
    R.text_png('hook.png',P['hook'],'box',66,15,False,True)
if __name__=='__main__':
    only=[float(v)*30 for v in sys.argv[1:]];n=len(P['shots'])
    ids=[i for i in range(n) if not only or any(P['shots'][i]['s']<=t<P['shots'][i]['e'] for t in only)]
    ids.sort(key=lambda i:P['shots'][i]['s']-P['shots'][i]['e'])
    with Pool(4) as p:p.map(one,ids,chunksize=1)
    if not only:
        hook();open('ch/l.txt','w').write(''.join(f"file '{i:03d}.mp4'\n" for i in range(n)))
        end=P.get('hook_end',P['segs'][0]['n'])/30
        fc=f"[1:v]scale={W}:{H}[h];[0:v][h]overlay=0:0:enable='lt(t,{end-.02:.3f})'[v]";out=f"-map [v] -map 2:a -c:v libx264 -preset fast -crf {os.environ.get('OCRF','20')} -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:a aac -b:a 192k -shortest -movflags +faststart {os.environ.get('OUT','out.mp4')}"
        if not P.get('trans'): subprocess.run(f'ffmpeg -y -v error -f concat -safe 0 -i ch/l.txt -i hook.png -i mix.wav -filter_complex "{fc}" {out}',shell=True,check=True)
        else:
            import trans,numpy as np
            d=subprocess.Popen('ffmpeg -v error -f concat -safe 0 -i ch/l.txt -f rawvideo -pix_fmt bgr24 -',shell=True,stdout=subprocess.PIPE,bufsize=W*H*3)
            fc=fc.replace('[0:v]','[0:v]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[p];[p]')
            e=subprocess.Popen(f'ffmpeg -y -v error -f rawvideo -pix_fmt bgr24 -s {W}x{H} -r 30 -i - -i hook.png -i mix.wav -filter_complex "{fc}" {out}',shell=True,stdin=subprocess.PIPE)
            def fr():
                while True:
                    b=d.stdout.read(W*H*3)
                    if len(b)<W*H*3:return
                    yield np.frombuffer(b,np.uint8).reshape(H,W,3)
            k=0
            for f in trans.run(fr(),P['trans']): e.stdin.write(f.tobytes());k+=1
            e.stdin.close();assert e.wait()==0 and k==P['frames'],(k,P['frames'])
