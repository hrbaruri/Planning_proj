"""Reconstruct the paired example in the talk. FFmpeg is optional for MP4 export."""
from pathlib import Path
import argparse, gzip, json, shutil, subprocess
import numpy as np
from model import episode, GRID, VMAX, RADIUS, PED_RADIUS, BAND, HOLD_X, LAYOUTS, GOAL, gap_to_actor
from analyze import decode
from planner import trajectory
from study import HERE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

PAPER, INK, ALERT, GREEN, GOLD = '#FAF9F4', '#16392F', '#A63D25', '#007564', '#F3DFB1'
plt.rcParams.update({'font.family':['Times New Roman','DejaVu Serif'],'text.color':INK,
                     'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK})

def load_example():
    with gzip.open(HERE/'Data/Raw.json.gz','rt') as f:
        data=json.load(f)
    keys=('layout','kind','level','seed','motion')
    spec=('open_center','pedestrian','stress',49308,'stops')
    c,rows=next((c,r) for c,r in data['cases'] if tuple(c[k] for k in keys)==spec)
    ep=episode(*spec)
    return ep,rows

def interpolate(row, t):
    states=[decode(i) for i in row['states']]
    points=np.array([s[0] for s in states])*GRID
    speeds=np.array([s[2] for s in states])*VMAX
    out=np.zeros((len(t),2))
    t=np.minimum(t,row['time_s'])
    for k in range(len(points)-1):
        sel=(k<=t)&(t<=k+1)
        out[sel]=trajectory(points[k],points[k+1],speeds[k],speeds[k+1],t[sel]-k)
    return out

def data_for(ep,rows,key):
    row=rows[key]
    t=np.arange(int(row['time_s']*1000)+1)/1000.
    robot=interpolate(row,t)
    actors,ang=ep.trace_clock(t)
    gap=np.minimum(*[gap_to_actor(robot,actors[:,i],ang[:,i],'pedestrian') for i in range(2)])
    hit=np.flatnonzero(gap<=0)
    end=int(hit[0]) if len(hit) else len(t)-1
    assert (len(hit)>0)==(row['status']=='contact')
    return t,robot,actors,gap,end

def plot_case(ep,rows,folder):
    fig,ax=plt.subplots(1,2,figsize=(7.1,2.38),layout='constrained')
    for axis in ax:
        axis.spines[['top','right']].set_visible(False)
        axis.grid(axis='y',color='#dee6e1',linewidth=.65)
        axis.tick_params(labelsize=8)
        axis.set_xlabel('Time (s)',size=9)
    ax[0].set(xlim=(4,9),ylim=(3.9,7.45),xticks=range(4,10))
    ax[0].axhline(HOLD_X,color='#85632A',linestyle='--',linewidth=1)
    ax[0].axvline(ep.first_hidden,color='#555555',linestyle=':',lw=1)
    ax[0].text(4.1,6.49,'Hold line at 6.30 m',size=8,color='#755324')
    ax[0].text(6.10,4.84,'Track lost',size=8)
    ax[0].set_ylabel('Robot x (m)',size=9)
    ax[0].set_title('Approach to the crossing',loc='left',size=11,fontweight='bold')
    ax[1].set(xlim=(10,14),ylim=(-.31,1.52),xticks=range(10,15))
    ax[1].set_title('Clearance after the outage',loc='left',size=11,fontweight='bold')
    ax[1].axhline(0,color='#9F4631',linewidth=1.1)
    ax[1].axvline(ep.first_visible,color='#555555',linestyle=':',lw=1)
    ax[1].set_ylabel('Gap to nearest walker (m)',size=9)
    ax[1].text(11.12,.78,'Readings return',size=8)
    for k,label,color in [('wait_2d','Confirmation',ALERT),('envelope_2d','Enclosure','#36599A'),('approach_2d','Early stop',GREEN)]:
        t,robot,actors,gap,end=data_for(ep,rows,k)
        if k!='envelope_2d':
            ax[0].plot(t[:end+1],robot[:end+1,0],lw=1.9,c=color,label=label)
        if k!='wait_2d':
            ax[1].plot(t,gap,lw=1.9,c=color,label=label)
        if k=='envelope_2d':
            ax[1].scatter(t[end],0,c=ALERT,marker='x',s=30,zorder=6)
            ax[1].text(11.57,-.19,f'Contact at {t[end]:.2f} s',color=ALERT,size=8)
    for axis in ax:
        axis.legend(loc='lower right' if axis==ax[0] else 'upper left',ncol=2,frameon=False,fontsize=8,
                    bbox_to_anchor=(0,1.015) if axis==ax[1] else (1,0))
    fig.savefig(folder/'Braking.png',dpi=300)
    plt.close(fig)

def movie(ep,rows,path):
    if not shutil.which("ffmpeg"):
        raise SystemExit("Install FFmpeg for the optional video, or omit --movie.")
    fps=24
    fig=plt.figure(figsize=(14.4,8.1),dpi=100,facecolor=PAPER)
    fig.text(.045,.911,'What if the robot brakes one second earlier?',size=34,fontweight='bold')
    fig.text(.047,.853,'Same pedestrian and sensor outage in both runs. The orange disc shows the true position.',size=19)
    clock=fig.text(.951,.909,'',size=28,ha='right',fontweight='bold',color=GREEN)
    panes=[]
    for j,(k,title,col) in enumerate([('wait_2d','Wait for confirmation',ALERT),('approach_2d','Reserve braking distance',GREEN)]):
        x=.045+j*.47
        fig.text(x,.756,title,fontsize=25,fontweight='bold',color=col)
        a=fig.add_axes((x,.249,.436,.462),facecolor='white')
        a.set(xlim=(.5,14.95),ylim=(.7,9.3),aspect='equal',xticks=[],yticks=[])
        for sp in a.spines.values():sp.set_color('#CAD3C9')
        for x0,x1,y0,y1 in LAYOUTS[ep.layout]:
            a.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fc='#ADBCB3',ec='#83968D'))
        a.add_patch(Rectangle(BAND[0],*(BAND[1]-BAND[0]),fc=GOLD))
        a.axvline(HOLD_X,ls='--',lw=1.6,c='#89633A')
        a.text(HOLD_X-.15,8.67,'Hold line',ha='right',size=14,color='#765332')
        a.scatter(*(np.array(GOAL)*GRID),marker='*',s=245,color=INK,zorder=4)
        a.text(GOAL[0]*GRID,4.13,'Goal',size=14,ha='center')
        route,=a.plot([],[],color=col,lw=3.0,alpha=.8)
        bot=Circle((0,0),RADIUS,fc=col,ec=INK,lw=1.2,zorder=6)
        primary=Circle((0,0),PED_RADIUS,fc='#EA8E26',ec='#9D591A',lw=1.7,zorder=7)
        other=Circle((0,0),PED_RADIUS,fc='#7087AE',ec='#385670',zorder=4)
        for obj in [bot,primary,other]:a.add_patch(obj)
        status=fig.text(x,.183,'',fontsize=20,color=col,fontweight='bold')
        panes.append((k,data_for(ep,rows,k),bot,primary,other,route,status))
    msg=fig.text(.045,.079,'',fontsize=22,fontweight='bold',color=INK)
    fig.text(.954,.027,'Simulation, case 49308, 2× speed',fontsize=13,color='#51645E',ha='right')
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgba','-s','1440x810',
         '-r',str(fps),'-i','-','-an','-vcodec','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i in range(fps*16):
            now=min(i*2/fps,28.)
            clock.set_text(f'{now:04.1f} s')
            msg.set_text('The robot needs 0.45 m to brake at its top speed.' if now<6 else
                         'At 6 s, the sensor loses the pedestrian. The robot on the left is already at the line.' if now<11 else
                         'The first reading returns at 11 s. A second reading confirms the track at 12 s.' if now<16 else
                         'The early stop leaves space for the pedestrian to pass.' if now<27 else
                         'The second robot reaches the goal with a minimum gap of 0.66 m.')
            for k,(t,xy,actors,gap,end),bot,primary,other,route,status in panes:
                idx=min(end,round(now*1000))
                bot.center=xy[idx];primary.center=actors[idx,0];other.center=actors[idx,1]
                route.set_data(*xy[:idx+1:10].T)
                hidden=ep.first_hidden<=t[idx]<ep.first_visible
                primary.set_linestyle('--' if hidden else '-')
                primary.set_facecolor('#FFEBCA' if hidden else '#EA8E26')
                if idx==end:
                    status.set_text(f'Contact at {t[end]:.2f} s. Replay paused.' if k=='wait_2d' else 'Arrival at 28 s')
                else:
                    status.set_text(('No reading' if hidden else 'Tracking')+f'     x = {xy[idx,0]:.2f} m')
            fig.canvas.draw()
            proc.stdin.write(fig.canvas.buffer_rgba())
        proc.stdin.close()
        if proc.wait():raise RuntimeError('FFmpeg failed')
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--movie',action='store_true')
    args=parser.parse_args()
    ep,rows=load_example()
    (HERE/'Figures').mkdir(parents=True, exist_ok=True)
    plot_case(ep,rows,HERE/'Figures')
    if args.movie:movie(ep,rows,HERE/'Figures'/'Crossing_Replay.mp4')
