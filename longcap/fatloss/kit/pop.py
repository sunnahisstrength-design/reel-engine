"""Reaction pop: the speaker keeps going behind, blurred, while a paper cut-out of the reaction clip slams in with a glitch. -> pop.mp4
usage: pop.py background.mp4 clip.mp4 frames lead model [out [skip frames of the clip [spring frames]]]"""
import os,sys,subprocess,cv2,numpy as np
sys.path.insert(0,os.environ.get('ENG','/home/user/reel-engine'));import compose
bg,cl,N,LEAD,model=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5];W,H=1080,1920;rng=np.random.default_rng(4)
def rd(f,w,h,vf):
    b=subprocess.run(['ffmpeg','-v','error','-i',f,'-an','-vf',vf,'-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True).stdout;return np.frombuffer(b,np.uint8).reshape(-1,h,w,3)
B=rd(bg,W,H,f'fps=30,scale={W}:{H}');cw,ch=1010,1136;SK=int(sys.argv[7]) if len(sys.argv)>7 else 0;SP=float(sys.argv[8]) if len(sys.argv)>8 else 7;C=rd(cl,cw,ch,f'fps=30,scale={cw}:{ch}:flags=lanczos')[SK:];PD=60
M=compose.Matte(model,480,540);[M(C[0]) for _ in range(6)]
def rough(a,k,seed):                                                            # paper edge: grown outline with small torn wobble
    g=np.random.default_rng(seed).normal(0,1,(a.shape[0]//14+2,a.shape[1]//14+2)).astype(np.float32);g=cv2.resize(g,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_CUBIC)
    d=cv2.distanceTransform((a<.5).astype(np.uint8),cv2.DIST_L2,5);return np.clip((k+g*5-d)/1.6+.5,0,1)
S=[]
for i,f in enumerate(C):
    a=cv2.resize(M(f),(cw,ch));a=cv2.GaussianBlur(a,(0,0),1.2);a=np.clip((a-.35)/.4,0,1)
    n,l,s,_=cv2.connectedComponentsWithStats((a>.5).astype(np.uint8));a*=cv2.dilate((l==1+s[1:,4].argmax()).astype(np.float32),np.ones((5,5)))
    f=cv2.copyMakeBorder(f,PD,0,PD,PD,cv2.BORDER_REPLICATE);a=cv2.copyMakeBorder(a,PD,0,PD,PD,cv2.BORDER_CONSTANT,value=0)
    p=rough(a,26,i//4);tex=248+cv2.GaussianBlur(rng.normal(0,14,a.shape).astype(np.float32),(0,0),1.3)[...,None]
    im=f*a[...,None]+tex*np.array([.965,.985,1.],np.float32)*(1-a[...,None]);S.append((im,p))
cw+=2*PD;ch+=PD
def shift(im,dx): return np.roll(im,int(dx),1)
def glitch(im,s,seed):
    if s<=0:return im
    r=np.random.default_rng(seed);o=im.copy();d=int(38*s);o[...,2]=shift(im[...,2],d);o[...,0]=shift(im[...,0],-d)
    for _ in range(int(14*s)+2):
        y=r.integers(0,H-60);h=r.integers(14,120);o[y:y+h]=shift(o[y:y+h],r.integers(-170,170)*s)
    o[::4]*=1-.22*s;return o
out=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','30','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv','-c:v','libx264','-crf','12','-preset','fast','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',sys.argv[6] if len(sys.argv)>6 else 'pop.mp4'],stdin=subprocess.PIPE)
for n in range(N):
    q=min(1,(n+1)/(5 if SP>5 else 3));k=1.04+.05*n/N;b=B[min(n,len(B)-1)];sm=cv2.resize(b,(270,480),interpolation=cv2.INTER_AREA);sm=cv2.GaussianBlur(sm,(0,0),.1+4.2*q)
    A=cv2.getRotationMatrix2D((W/2,H/2),0,k+.12*q);A[1,2]-=290*q;b=cv2.warpAffine(cv2.resize(sm,(W,H),interpolation=cv2.INTER_CUBIC),A,(W,H),borderMode=cv2.BORDER_REFLECT).astype(np.float32)*(1-.38*q)
    f=b;t=n-LEAD
    if t>=0:
        im,p=S[min(max(0,t),len(S)-1)];u=(t+(SP<5))/SP                                    # springs up from below, overshoots, settles
        e=1-np.exp(-4.2*u)*np.cos(4.6*u) if t<16 else 1;ex=max(0,(n-(N-5))/5)
        sc=(.55+.45*e)*(1+.05*t/N)*(1+.35*ex);rot=-13*(1-e)+(1.6 if (n//4)%2 else -1.1);cy=H-ch*.5+70+ (1-e)*1100
        A=cv2.getRotationMatrix2D((cw/2,ch/2),rot,sc);A[0,2]+=W/2-cw/2+30;A[1,2]+=cy-ch/2
        I=cv2.warpAffine(im.astype(np.float32),A,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);Q=cv2.warpAffine(p.astype(np.float32),A,(W,H))
        # the clip's own bottom edge must never show: carry it down
        sh=cv2.GaussianBlur(cv2.warpAffine(Q,np.float32([[1,0,18],[0,1,26]]),(W,H)),(0,0),22)[...,None];f=f*(1-.55*sh);f=f*(1-Q[...,None])+I*Q[...,None]
    g={LEAD:1,LEAD+1:.8,LEAD+2:.55,LEAD+3:.25,N-4:.4,N-3:.7,N-2:1,N-1:1}.get(n,0)
    out.stdin.write(np.clip(glitch(f,g,n),0,255).astype(np.uint8).tobytes())
out.stdin.close();out.wait()
