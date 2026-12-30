"""Things that pop into the talking shot. Money: drawn £50 notes fanning out from behind the speaker (cut out with RVM), then falling away.
Dog: a cut-out clip leaning in from the side, behind the shoulder."""
import os,json,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont,ImageFilter
ENG=os.environ['ENG']
F=lambda n,s:ImageFont.truetype(f'{ENG}/fonts/{n}',s)
def note(seed=0,v='£50',c1=(205,92,84),c2=(232,150,112),ink=(120,26,34)):
    w,h=720,370;S=Image.new('RGB',(w,h),(196,72,70));d=ImageDraw.Draw(S);r=np.random.default_rng(seed)
    yy,xx=np.mgrid[0:h,0:w];a=np.zeros((h,w,3));t=xx/w
    a[:]=np.array(c1)*(1-t[...,None])+np.array(c2)*t[...,None]
    for k in range(4): a+=(7*np.sin(xx/(9+3*k)+np.sin(yy/(14+4*k))*(3+k))[...,None])                    # fine wavy security lines
    S=Image.fromarray(np.clip(a,0,255).astype(np.uint8));d=ImageDraw.Draw(S)
    d.rounded_rectangle([14,14,w-15,h-15],16,outline=(250,226,206),width=5)
    for k in range(9): d.ellipse([w/2-120+k*7,h/2-120+k*7,w/2+120-k*7,h/2+120-k*7],outline=tuple(int(q*.7) for q in c1) if k%2 else (246,214,190),width=3)
    d.text((w/2,h/2+2),'£',font=F('InterTight-900.ttf',150),fill=ink,anchor='mm')
    f=F('InterTight-900.ttf',92);d.text((38,30),v,font=f,fill=ink);d.text((w-38,h-30),v,font=f,fill=ink,anchor='rs')
    d.rectangle([w-150,16,w-118,h-16],fill=(214,190,120));d.rectangle([w-140,16,w-134,h-16],fill=(244,228,170))
    im=np.asarray(S).astype(np.float32)[...,::-1];m=Image.new('L',(w,h),0);ImageDraw.Draw(m).rounded_rectangle([2,2,w-3,h-3],20,fill=255)
    return np.dstack([im,np.asarray(m,np.float32)[...,None]/255*1])
def blit(f,s,M,sh=.45,soft=14):
    """premultiplied warp of an RGBA sprite with a soft drop shadow"""
    H,W=f.shape[:2];a=s[...,3:];c=cv2.warpAffine(s[...,:3]*a,M,(W,H),flags=cv2.INTER_AREA);m=cv2.warpAffine(a[...,0],M,(W,H),flags=cv2.INTER_AREA)
    if sh:
        k=cv2.GaussianBlur(cv2.warpAffine(m,np.float32([[1,0,soft*.4*W/1080],[0,1,soft*W/1080]]),(W,H)),(0,0),soft*W/1080)[...,None];f*=1-k*sh
    f*=1-m[...,None];f+=c
N={50:[note(i) for i in range(3)],20:[note(i,'£20',(128,96,168),(186,140,190),(58,30,96)) for i in range(3)]}
spring=lambda u:1-np.exp(-5.2*u)*np.cos(7.*u)                                   # overshoots a little, then settles
def money(f,t,d,n,cx,cy,val=50,seed=1):
    """t: seconds since it started, d: how long it stays, n: notes in the fan"""
    H,W=f.shape[:2];r=np.random.default_rng(seed);out=max(0,(t-(d-.38))/.38);o=out*out
    for i in range(n):
        side=(i-(n-1)/2)/max(1,(n-1)/2);j=abs(side);u=(t-.022*(n-1-abs(2*i-n+1)))/.30
        if u<=0: r.random(3);continue
        e=spring(u);q=r.random(3);ang=side*(80 if n>5 else 62)+q[0]*5-2.5+1.6*np.sin(t*5+i);R=(.49+.04*q[1])*W*e
        th=np.radians(ang);x=cx*W+np.sin(th)*R*.80+side*o*.35*W;y=cy*H-np.cos(th)*R*.98+o*(.9+.4*q[2])*H*.55
        k=.47*W/720*(.55+.45*min(1,max(0,e)));rot=90-ang+o*70*(1 if side>0 else -1)
        M=cv2.getRotationMatrix2D((360,185),rot,k);M[0,2]+=x-360;M[1,2]+=y-185;s=N[val][i%3].copy();s[...,:3]*=.74+.12*(i%2);s[...,3]*=1-o*.0
        blit(f,s,M,.40)
class Cut:
    """who is in front: the speaker's alpha for a frame"""
    def __init__(s,model):
        import sys;sys.path.insert(0,ENG);import compose;s.m=compose.Matte(model,432,768)
    def __call__(s,g): a=cv2.resize(s.m(g),(g.shape[1],g.shape[0]),interpolation=cv2.INTER_CUBIC);return np.clip((a-.08)/.84,0,1)[...,None]
sm=lambda x:(lambda q:q*q*(3-2*q))(min(1,max(0,x)))
def glide(t,d): return sm((t+.10)/.45)*(1-sm((t-(d-.42))/.42))                   # the camera easing across, and back
DOG=None
def dog(f,t,d,w,x,y,speed=1.5,look=.55):
    """leans in from the right, tilting, holds (the clip itself plays), then leans back out. w: sprite width, x,y: its centre (shares of the frame)"""
    global DOG
    if DOG is None: a=cv2.imread('dog_a.png',0);c=cv2.imread('dog_rgb.jpg');n=a.shape[1];DOG=dict(rgb=c.reshape(32,-1,n,3),a=a.reshape(32,-1,n))
    H,W=f.shape[:2];R,A=DOG['rgb'],DOG['a'];q=min(len(R)-1.001,max(0,t-.15)*10*speed);i=int(q);u=q-i
    s=R[i]*(1-u)+R[i+1]*u if u else R[i].astype(np.float32);a=(A[i]*(1-u)+A[i+1]*u)/255
    m=s.mean(2,keepdims=True);s=np.clip((m+(s-m)*look)*.92,0,255)                 # same muted grade as the shot, but the brown still reads
    e=spring(max(0,t)/.45)*(1-sm((t-(d-.34))/.34));h0,w0=a.shape;k=w*W/w0      # comes up over the shoulder from the lower right corner
    M=cv2.getRotationMatrix2D((w0/2,h0),14*(1-e)-4,k);M[0,2]+=(x+(1-e)*.22)*W-w0/2;M[1,2]+=(y*H+h0*k/2)-h0+(1-e)*.62*H
    blit(f,np.dstack([s,a[...,None]]).astype(np.float32),M,.55,26)
