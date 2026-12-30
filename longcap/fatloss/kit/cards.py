"""Picture and text cards as short 1080x1920 clips: chat bubbles, before / after, studies, lists. cards.json -> clips/<id>.mp4
card: {"dur", "items": [...]}; item: {"img", "crop":[x,y,w,h]} | {"list":[...], "title"} | {"bar": lit} | {"quote":[[font,px,colour,text],...]}  + "w","x","y","rot","at" (frame it lands),"tag" (label under it)
usage: cards.py <pictures folder> <out folder> [ids]"""
import json,os,subprocess,sys,math
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFilter
sys.path.insert(0,os.environ.get('ENG','/home/user/reel-engine'));import compose as C
W,H=1080,1920;INK='#15161a';GOLD='#f6c453'
def text(d,x,y,t,f,z,col,anchor='ls'): d.text((x,y),t,font=C.font(f,z),fill=col,anchor=anchor)
def paper(w,h,col='#fbfaf6',r=34):
    im=Image.new('RGBA',(w,h),(0,0,0,0));ImageDraw.Draw(im).rounded_rectangle((0,0,w-1,h-1),r,fill=col);return im
def item(it,pics):
    w=it['w']
    if 'img' in it:
        g=Image.open(next(os.path.join(pics,f) for f in sorted(os.listdir(pics)) if f.startswith(it['img']+'.'))).convert('RGB')
        if 'crop' in it: x,y,a,b=it['crop'];g=g.crop((x,y,x+a,y+b))
        for x,y,a,b in it.get('mask',[]): g.paste(it.get('col','#ffffff'),(x,y,x+a,y+b))
        if it.get('key'): a=np.asarray(g).copy();a[(a[...,1]>a[...,0]*1.15)&(a[...,1]>90)]=255;g=Image.fromarray(a)
        p=it.get('pad',0);h=round(g.height*(w-2*p)/g.width);g=g.resize((w-2*p,h),Image.LANCZOS)
        im=paper(w,h+2*p,it.get('col','#ffffff'),it.get('r',34))
        m=Image.new('L',(w-2*p,h),0);ImageDraw.Draw(m).rounded_rectangle((0,0,w-2*p-1,h-1),max(2,it.get('r',34)-p),fill=255);im.paste(g,(p,p),m);return im
    if 'list' in it:
        z=it.get('z',50);L=it['list'];gap=round(z*1.72);t=it.get('title');h0=150 if t else 50;ft=it.get('foot');im=paper(w,h0+gap*len(L)+(100 if ft else 30),'#17181cf2');d=ImageDraw.Draw(im);d.rounded_rectangle((2,2,w-3,im.height-3),34,outline=GOLD,width=4)
        if t: text(d,w/2,98,t.upper(),'H',it.get('tz',70),GOLD,'ms');d.line((60,128,w-60,128),fill='#5b4d28',width=3)
        for i,s in enumerate(L):
            y=h0+gap*i+round(z*1.1);a,_,b=s.partition('|')
            d.ellipse((52,y-z*.62,52+z*.52,y-z*.1),fill=GOLD);text(d,52+z*.95,y,a,'M',z,'#ffffff')
            if b: text(d,w-52,y,b,'H',z*1.08,GOLD,'rs')
        if ft: text(d,w/2,im.height-42,ft,'M',30,'#b9bbc4','ms')
        return im
    if 'bar' in it:
        S=[('Exercise',5,'#ff4a3d'),('Digesting food',10,'#8f93a0'),('NEAT',15,'#a9e58a'),('At rest',70,'#f6c453')];im=paper(w,1000,'#17181cf2');d=ImageDraw.Draw(im);text(d,w/2,84,'CALORIES YOU BURN IN A DAY','H',50,'#ffffff','ms');y=130;lit=it['bar']
        for n,p,c in S:
            h=p*7.9;on=n[:4] in lit or n[:7] in lit;q=c if on else '#4a4c55';d.rounded_rectangle((60,y,350,y+h-6),10,fill=q)
            text(d,385,y+h/2+(16 if p<70 else 0),n,'M',46 if on else 38,'#ffffff' if on else '#9a9ca6');text(d,w-50,y+h/2+(16 if p<70 else 0),f'~{p}%','H',58 if on else 44,c if on else '#9a9ca6','rs');y+=h
        text(d,60,966,'Adapted from Maclean et al., 2011','M',24,'#9a9ca6');return im
    if 'quote' in it:
        L=it['quote'];im=paper(w,sum(round(z*1.32) for _,z,_,_ in L)+90);d=ImageDraw.Draw(im);y=36
        for f,z,c,t in L: y+=round(z*1.32);text(d,54,y-round(z*.28),t,f,z,c)
        return im
def back():
    y,x=np.mgrid[0:H,0:W].astype(np.float32);r=np.hypot((x-540)/900,(y-800)/1300);g=np.clip(1-r,0,1)[...,None]
    b=np.array([22,18,17],np.float32)+g*np.array([44,38,36],np.float32);b+=np.random.default_rng(1).normal(0,1.2,(H,W,1));return b
def main(pics,out,only=()):
    J=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'cards.json')));B=back()
    for k,c in J.items():
        if only and k not in only:continue
        N=round(c.get('dur',5)*30);L=[]
        for it in c['items']:
            im=item(it,pics)
            if it.get('tag'):
                t=it['tag'];z=it.get('tagz',84);h=im.height;q=Image.new('RGBA',(im.width,h+z+50),(0,0,0,0));q.paste(im,(0,0));text(ImageDraw.Draw(q),im.width/2,h+z+16,t,'H',z,it.get('tagc',GOLD),'ms');im=q
            p=70;q=Image.new('RGBA',(im.width+2*p,im.height+2*p),(0,0,0,0));s=Image.new('L',q.size,0);s.paste(im.split()[3],(p,p+22));s=s.filter(ImageFilter.GaussianBlur(26));q.putalpha(s.point(lambda v:v*.6));q.alpha_composite(im,(p,p))
            a=np.asarray(q,np.float32);al=a[...,3:]/255;L.append((np.dstack([a[...,2::-1]*al,al]),it))
        e=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','30','-i','-','-c:v','libx264','-preset','fast','-crf','12','-pix_fmt','yuv420p',os.path.join(out,k+'.mp4')],stdin=subprocess.PIPE)
        for n in range(N):
            f=B.copy()
            for a,it in L:
                t=n-it.get('at',0)
                if t<0:continue
                u=1-math.exp(-t/2.6)*math.cos(t*.42);ry=math.radians((1-u)*it.get('from',60)+it.get('yaw',7)*math.cos(t/38+it.get('ph',0)));rx=math.radians(4*math.sin(t/45+it.get('ph',0)));rz=math.radians(it.get('rot',0));s=.86+.14*min(1.05,u)+t*.0002
                h,w=a.shape[:2];K=np.array([[-w/2,-h/2],[w/2,-h/2],[w/2,h/2],[-w/2,h/2]],np.float32)*s;P=[]
                for x,y in K:
                    x,y=x*math.cos(rz)-y*math.sin(rz),x*math.sin(rz)+y*math.cos(rz);z=-x*math.sin(ry);x=x*math.cos(ry);y,z=y*math.cos(rx)-z*math.sin(rx),y*math.sin(rx)+z*math.cos(rx);m=2200/(2200+z);P.append([it.get('x',540)+x*m,it['y']+y*m])
                M=cv2.getPerspectiveTransform(np.float32([[0,0],[w,0],[w,h],[0,h]]),np.float32(P));g=cv2.warpPerspective(a,M,(W,H),flags=cv2.INTER_AREA)*min(1,(t+1)/3);f=f*(1-g[...,3:])+g[...,:3]
            e.stdin.write(np.clip(f,0,255).astype(np.uint8).tobytes())
        e.stdin.close();assert e.wait()==0;print('card',k)
if __name__=='__main__': main(sys.argv[1],sys.argv[2],sys.argv[3:])
