from pathlib import Path
for folder in ('Figures','Supplementary'):
    Path(folder).mkdir(exist_ok=True)
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor as col
def solve(b,s,n):
 x=np.linspace(-1.3,1.3,n)
 lo=x*0-2;hi=x*0+2
 for i in range(55):
  y=(lo+hi)/2
  z=y+s*.25*np.maximum(1-x*x-y*y,0)**4-b
  lo=np.where(z<0,y,lo);hi=np.where(z>=0,y,hi)
 u=1-2*s*y*np.maximum(1-x*x-y*y,0)**3
 assert min(u)>0 and max(abs(z))<1e-12
 t=np.cumsum((1/u[1:]+1/u[:-1])*1.3/(n-1))
 return x,y,t[-1]-2*(1.3-np.sqrt(1-b*b))
c=Canvas('Figures/Transit.pdf',pagesize=(520,237))
c.setTitle('Analytical streamline and transit time comparison')
def label(x,y,t,z=10,f='Helvetica',k='#193348'):
 c.setFillColor(col(k));c.setFont(f,z);c.drawString(x,y,t)
for j,b in enumerate([0,.4]):
 cx=126+263*j;cy=119
 label(cx-111,220,('A    Central release, b = 0','B    Off-axis release, b = 0.4')[j],12,'Helvetica-Bold')
 c.setFillColor(col('#EDF3F6'));c.setStrokeColor(col('#879EAD'));c.circle(cx,cy,76,stroke=1,fill=1)
 times=[]
 for s,color in [(1,'#006E71'),(-1,'#AC421D')]:
  x,y,t=solve(b,s,26001);times.append(t)
  print(b,s,t,solve(b,s,52001)[2])
  c.setStrokeColor(col(color));c.setLineWidth(1.9);c.setDash([] if s==1 else [5,3])
  p=c.beginPath();p.moveTo(cx+76*x[0],cy+76*y[0])
  for xx,yy in zip(x[::50],y[::50]):p.lineTo(cx+76*xx,cy+76*yy)
  c.drawPath(p);c.setDash([])
  label(cx-98 if s==1 else cx+3,24,('CCW   %.3f' if s==1 else 'CW   %.3f')%t,11,'Helvetica-Bold',color)
 for sign in [-1,1]:
  c.setFillColor(col('#193348'));c.circle(cx+sign*76*np.sqrt(1-b*b),cy+76*b,2.6,fill=1,stroke=0)
 label(cx-98,7,'Absolute transit-time difference     %.3f'%abs(times[0]-times[1]))
c.save()
