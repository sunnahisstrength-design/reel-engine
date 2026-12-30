"""chin line (haar box bottom) and head top in base.mp4, every 3rd frame, on a 1080x1920 scale -> faces.json"""
import cv2,json,subprocess,numpy as np
from multiprocessing import Pool
def go(a):
    fc=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
    r=fc.detectMultiScale(a[1],1.05,4,minSize=(90,90));
    if not len(r): return None
    x,y,w,h=max(r,key=lambda q:q[2]*q[3]);return [a[0]*3,int(y*4),int((y+h)*4)]
if __name__=='__main__':
    b=subprocess.run("ffmpeg -v error -i base.mp4 -vf \"select='not(mod(n,3))',scale=270:480,format=gray\" -fps_mode passthrough -f rawvideo -",shell=True,capture_output=True).stdout
    A=np.frombuffer(b,np.uint8).reshape(-1,480,270)
    with Pool(4) as p:R=[r for r in p.map(go,list(enumerate(A))) if r]
    print(len(A),len(R),'chin',np.percentile([r[2] for r in R],[0,10,50,90,100]));json.dump(R,open('faces.json','w'))
