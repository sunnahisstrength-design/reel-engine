"""Fast 3D moves between two shots, drawn over finished frames. plan['trans']: [{"f": first frame of the new shot, "k": kind, "n": frames either side, "d": 1|-1}]
The old shot keeps playing until the cut and the new one starts on the cut, so timing and sound never move."""
import cv2,math,numpy as np
def cam(W,H,pts,f=1.5):                                                       # 3D points (x right, y down, z away; unit = frame width) -> pixels
    p=np.asarray(pts,np.float64);z=p[:,2]+f;return np.float32(np.c_[p[:,0]/z*f*W+W/2,p[:,1]/z*f*W+H/2])
def quad(im,out,P,shade=1.,back=None):
    H,W=im.shape[:2]
    if (np.asarray(P)[:,2]<-1.35).any(): return
    q=cam(W,H,P);M=cv2.getPerspectiveTransform(np.float32([[0,0],[W,0],[W,H],[0,H]]),q)
    w=cv2.warpPerspective(im,M,(W,H),flags=cv2.INTER_LINEAR);m=np.zeros((H,W),np.uint8);cv2.fillConvexPoly(m,np.round(q*16).astype(np.int32),255,cv2.LINE_AA,4)
    m=cv2.merge([m]*3).astype(np.float32)/255;out[:]=out*(1-m)+w.astype(np.float32)*shade*m
def ry(p,a,c=(0,0,0)): x,y,z=p[0]-c[0],p[1],p[2]-c[2];return(x*math.cos(a)+z*math.sin(a)+c[0],y,-x*math.sin(a)+z*math.cos(a)+c[2])
def rx(p,a,c=(0,0,0)): x,y,z=p[0],p[1]-c[1],p[2]-c[2];return(x,y*math.cos(a)-z*math.sin(a)+c[1],y*math.sin(a)+z*math.cos(a)+c[2])
def bgd(A,B,u):
    s=cv2.resize(A if u<.5 else B,(68,120),interpolation=cv2.INTER_AREA);H,W=A.shape[:2];return cv2.resize(cv2.GaussianBlur(s,(0,0),7),(W,H)).astype(np.float32)*.28
def draw(k,A,B,u,d):
    """u 0..1 through the whole move"""
    H,W=A.shape[:2];h=H/W/2;R=[(-.5,-h,0),(.5,-h,0),(.5,h,0),(-.5,h,0)];o=bgd(A,B,u);back=.30*math.sin(math.pi*u)
    if k=='cube':                                                             # two faces of a turning box
        c=(0,0,.5);t=u*math.pi/2;fs=[(A,-d*t),(B,d*(math.pi/2-t))]
        fs.sort(key=lambda q:-abs(q[1]))
        for im,a in fs:
            P=[ry(p,a,c) for p in R];P=[(x,y,z+back) for x,y,z in P];quad(im,o,P,.35+.65*math.cos(a)**1.0 if abs(a)<1.57 else 0)
    elif k=='roll':                                                           # the box turns upwards
        c=(0,0,h);t=u*math.pi/2;fs=sorted([(A,d*t),(B,-d*(math.pi/2-t))],key=lambda q:-abs(q[1]))
        for im,a in fs:
            P=[rx(p,a,c) for p in R];P=[(x,y,z+back*1.4) for x,y,z in P];quad(im,o,P,.35+.65*max(0,math.cos(a)))
    elif k=='flip':                                                           # a card spins round, new shot on its back
        a=u*math.pi;im,a=(A,a) if u<.5 else (B,a-math.pi);P=[ry(p,d*a) for p in R];P=[(x,y,z+1.3*back) for x,y,z in P];quad(im,o,P,.45+.55*abs(math.cos(a)))
    elif k=='door':                                                           # old shot swings open towards the wall
        P=[(x,y,z+.55*(1-u)) for x,y,z in R];quad(B,o,P,.45+.55*u);a=u*1.65;c=(-.5*d,0,0);quad(A,o,[ry(p,-d*a,c) for p in R],1-.55*u)
    elif k=='through':                                                        # camera flies through the old shot into the new one
        P=[(x,y,z+1.1*(1-u)**1.5) for x,y,z in R];quad(B,o,P,.4+.6*u);z=-1.3*u;s=cam(W,H,[(x,y,z) for x,y,_ in R]);M=cv2.getPerspectiveTransform(np.float32([[0,0],[W,0],[W,H],[0,H]]),s)
        w=cv2.warpPerspective(A,M,(W,H)).astype(np.float32);a=np.clip(1-(u-.25)/.45,0,1);o[:]=o*(1-a)+w*a
    elif k=='stack':                                                          # new shot drops in as a tilted sheet on top
        P=[(x,y,z+.5*u) for x,y,z in R];quad(A,o,P,1-.6*u);t=-d*(1-u)*.9;y0=(1-u)**1.0*2.2*h;P=[(x*math.cos(t*.3)-y*math.sin(t*.3)*.5,y+y0,z+.25*math.sin(math.pi*u)) for x,y,z in R];quad(B,o,[rx(p,t,(0,h+y0,0)) for p in P],.7+.3*u)
    return o
ez=lambda u:u*u*u*(u*(6*u-15)+10)
def frame(t,f,A,B):
    """A: old shot's frame, B: new shot's frame at time f; three moments averaged = motion blur"""
    n=t['n'];o=0;us=[]
    for q in(-.36,-.18,0,.18,.36):
        u=ez(min(1,max(0,(f-t['f']+n+.5+q)/(2*n))));us.append(u);o=o+draw(t['k'],A,B,u,t.get('d',1))
    return np.clip(o/5,0,255).astype(np.uint8)
def run(frames,trans):
    """frames: iterator of pictures; yields the same number back"""
    from collections import deque
    T={t['f']:t for t in trans};ahead=max([t['n'] for t in trans] or [0]);buf=deque();it=iter(frames);i=0;last=None;cur=None;end=False
    while True:
        while not end and len(buf)<=ahead:
            try: buf.append(next(it))
            except StopIteration: end=True
        if not buf:return
        x=buf.popleft()
        if i in T: cur=T[i];keep=last
        nx=next((T[i+j] for j in range(1,ahead+1) if i+j in T and j<=T[i+j]['n']),None);y=x
        if cur and i<cur['f']+cur['n']: y=frame(cur,i,keep,x)
        elif nx: y=frame(nx,i,x,buf[nx['f']-i-1])
        last=x;i+=1;yield y
