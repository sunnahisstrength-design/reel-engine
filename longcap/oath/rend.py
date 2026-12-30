"""rend.py out.mp4 scale [from to]: the picture. Talking clip + silent reaction clip -> 1080x1920."""
import sys,json,os,subprocess,numpy as np,cv2
sys.path.insert(0,os.environ['ENG'])
from PIL import Image,ImageDraw,ImageFont
import render as R, edl, pops
out,sc=sys.argv[1],float(sys.argv[2]);span=[float(x) for x in sys.argv[3:5]] or [0,edl.DUR]
W,H=round(1080*sc/2)*2,round(1920*sc/2)*2;C=json.load(open('look.json'));TALK=os.environ['W']+'/talk.mp4';RE=os.environ['W']+'/react.mp4'
K=2 if sc>1 else 1;R.W*=K;R.H*=K;w0=R.wrap;R.wrap=(lambda d,t,f,m:w0(d,t,f,2*m-R.W)) if K==2 else w0;FL='lanczos' if K==2 else 'area'   # above 1080: text drawn at full size, same line breaks
n=edl.new;T1=edl.S[0][1];N0,N1=round(span[0]*30),round(span[1]*30)
def text(t,size,y,style='plain',**k):
    p=f'/tmp/t{os.getpid()}.png';R.text_png(p,t,style,size*K,y,**k);i=cv2.resize(np.array(Image.open(p)),(W,H),interpolation=cv2.INTER_AREA).astype(np.float32);os.remove(p)
    ys=np.where(i[...,3].max(1)>0)[0];a,b=ys[0],ys[-1]+1;return a,b,i[a:b,:,2::-1],i[a:b,:,3:]/255
def put(f,L,al=1.):
    a,b,c,m=L;f[a:b]=f[a:b]*(1-m*al)+c*m*al
# captions: three words, broken at pauses and sentence ends
G=[];
for s,e,t in edl.words():
    s,e=n(s),n(e)
    if G and len(G[-1][2])<3 and s-G[-1][1]<.45 and not G[-1][2][-1][-1] in '.?!,': G[-1][1]=e;G[-1][2].append(t)
    else: G.append([s,e,[t]])
for a,b in zip(G,G[1:]): a[1]=min([b[0],a[1]+.5]+[n(p['t'])+.04 for p in C.get('pops',[]) if p['kind']=='dog' and a[0]<n(p['t'])<b[0]])
def rd(path,t,nf,crop,w,h,fps=True):
    x,y,cw,ch=crop;return subprocess.Popen(['ffmpeg','-v','error','-ss',f'{max(0,t):.4f}','-i',path,'-an','-vf',f'fps=30,crop={cw}:{ch}:{x}:{y},scale={w}:{h}:flags={FL}','-frames:v',str(nf),'-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE)
def fr(p,w,h,last=[None]):
    b=p.stdout.read(w*h*3)
    if len(b)==w*h*3: p.last=np.frombuffer(b,np.uint8).reshape(h,w,3)
    return p.last
E=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','30','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv','-c:v','libx264','-preset','fast','-crf',str(C.get('crf',18)),'-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',out],stdin=subprocess.PIPE)
def zoom(f,z,cx=.5,cy=.42):
    if z<1.002: return f
    h,w=f.shape[:2];M=np.float32([[z,0,(1-z)*cx*w],[0,z,(1-z)*cy*h]]);return cv2.warpAffine(f,M,(w,h),flags=cv2.INTER_LINEAR)
def punch(t):                                                                   # quick push in on a joke, held, then let go
    z=1.
    for a,b,k in C['punch']:
        a,b=(n(a),n(b))
        if a<=t<b: z=max(z,1+k*min(1,(t-a)/.1))
    return z
yy,xx=np.mgrid[0:H,0:W].astype(np.float32);vig=np.clip(1.18-.75*(((xx/W-.5)/.75)**2+((yy/H-.45)/.72)**2),.18,1)[...,None]
s0,s1=n(edl.SER[0]),n(edl.SER[1]);hook=text(C['hook'],C.get('hook_size',56),C.get('hook_y',9.2),'box',italic=True)
topH=round(C['split']*H);vh=round(423/1080*W/2)*2;vy=round(C['video_y']*H)
bg=np.zeros((H,W,3),np.float32);PO=[(n(p['t'])+p.get('d0',0),p) for p in C.get('pops',[])];cut=None;MODEL=os.environ['W']+'/rvm.onnx'
pv=pr=pt=None;k=-1;cap=None;gi=-1
for i in range(N0,N1):
    t=(i+.5)/30
    if t<T1:
        if pv is None:
            pv=rd(TALK,i/30,10**6,(0,748,1080,423),W,vh);rh=H-topH;c=round(1080*(rh/W));cw=C['react_w'];pr=subprocess.Popen(['ffmpeg','-v','error','-i',RE,'-an','-vf',f"setpts='if(lt(T,22.5),PTS,(22.5+(T-22.5)*1.36)/TB)',fps=30,trim=start={i/30:.4f},crop={cw}:{round(cw*rh/W/2)*2}:{C['react_x']}:{C['react_y']},scale={W}:{rh}:flags={FL}",'-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE)
        f=bg.copy();f[:topH]=(24,20,18);v=fr(pv,W,vh);r=zoom(fr(pr,W,rh),punch(t),.5,.4)
        f[vy:vy+vh]=v;f[topH:]=r;put(f,hook)
    else:
        a=0;j=0
        for q,(x,y) in enumerate(edl.S):
            if q and t<a+y-x: j=q;break
            a+=y-x
        if j!=k:
            if pt: pt.stdout.close();pt.kill();pt.wait()
            x,y=edl.S[j];pt=rd(TALK,x+(i/30-a),round((y-x)*30)+2,(0,0,1080,1920),W,H);k=j
        f=fr(pt,W,H);z=punch(t)
        if s0<=t<s1:
            q=(t-s0)/(s1-s0);z=max(z,1.04+.20*q);cx=.5+.5*max([pops.glide(t-a0,p['len']) for a0,p in PO if p.get('shift')]+[0]);g=zoom(f,z,cx).astype(np.float32);u=min(1,(t-s0)/1.2);m=g.mean(2,keepdims=True)
            d=(m+(g-m)*.35);d=np.clip((d/255)**1.18*255*1.02,0,255)*vig;f=g*(1-u)+d*u
        else: f=zoom(f,z).astype(np.float32)
        on=[(t-a0,p) for a0,p in PO if -.5<=t-a0<p['len']]                        # half a second early, so the cut-out has settled
        if not on: cut=None
        else:
            front=all(not p.get('behind',1) for _,p in on)
            if cut is None and not front: cut=pops.Cut(MODEL)
            g=np.clip(f,0,255).astype(np.uint8);al=0 if front else cut(g)
            for u,p in on:
                if u<0: continue
                b=f.copy();getattr(pops,p['kind'])(b,u,p['len'],*p['args']);f=f*al+b*(1-al) if p.get('behind',1) else b
        while gi+1<len(G) and G[gi+1][0]<=t: gi+=1;cap=None
        if gi>=0 and G[gi][0]<=t<G[gi][1]:
            if cap is None: cap=text(' '.join(G[gi][2]),C.get('cap_size',56),72)
            put(f,cap)
    E.stdin.write(np.clip(f,0,255).astype(np.uint8).tobytes())
E.stdin.close();E.wait()
