import subprocess,edl,sys
sc=sys.argv[1];D=edl.DUR;k=4;c=[round(round(D*i/k*30)/30,4) for i in range(k+1)]
print([q.wait() for q in [subprocess.Popen(['python3','rend.py',f'p{i}.mp4',sc,str(c[i]),str(c[i+1])]) for i in range(k)]])
open('l.txt','w').write(''.join(f"file 'p{i}.mp4'\n" for i in range(k)))
subprocess.run(f'ffmpeg -y -v error -f concat -safe 0 -i l.txt -i mix.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k -movflags +faststart {sys.argv[2]}',shell=True,check=True)
