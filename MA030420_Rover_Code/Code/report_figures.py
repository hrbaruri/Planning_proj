"""Rebuild the scatter plot and the controlled outage plots used in the report."""
import csv

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D

from outage_study import DURATIONS, METHODS
from study import HERE

FONT = 'Times New Roman'
if not any(f.name == FONT for f in font_manager.fontManager.ttflist):
    FONT = 'DejaVu Serif'
mpl.rcParams.update({
    'font.family': FONT, 'font.size': 8.6, 'text.color': '#17292A',
    'axes.edgecolor': '#96A19D', 'axes.labelcolor': '#162D2C',
    'axes.spines.right': False, 'axes.spines.top': False,
    'axes.linewidth': 0.6, 'axes.axisbelow': True,
    'xtick.color': '#333F40', 'ytick.color': '#333F40',
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'xtick.major.size': 2.2, 'ytick.major.size': 0, 'xtick.major.width': .6,
    'xtick.major.pad': 2.5, 'ytick.major.pad': 3,
    'grid.color': '#D6DEDC','grid.linewidth': .5,
    'axes.titleweight': 'bold', 'axes.titlesize': 9.5,
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'mathtext.fontset': 'stix',
})
OUT = HERE / 'Figures'
STYLE = {
    'forecast_2d': ('One forecast', '#B3432C', 'o', '-'),
    'wait_2d': ('Confirmation', '#205BA0', 'o', '-'),
    'both_2d': ('Separate forecasts', '#B0720A', '^', (0, (3, 1.8))),
    'envelope_2d': ('Full enclosure', '#007562', 'D', '-'),
    'approach_2d': ('Early stop', '#773B88', 'x', (0, (4, 2))),
}


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for fmt in ('png', 'pdf'):
        fig.savefig(OUT / (name + '.' + fmt), dpi=500, facecolor='white')
    plt.close(fig)


def tradeoff():
    rows = read(HERE / 'Data' / 'Controller_Summary.csv')
    data = {r['method']: (float(r['mean_capped_s']), 100*int(r['contacts'])/int(r['trials']))
            for r in rows if r['set']=='C' and r['method'] in METHODS}
    fig = plt.figure(figsize=(7, 2.00))
    a = fig.add_axes([.070, .245, .392, .62])
    b = fig.add_axes([.557, .245, .408, .62])
    for ax, title in ((a, '(a)  All five planners'), (b, '(b)  Detail below 2%')):
        ax.set_title(title, loc='left', pad=6)
        ax.set_xlim(27.1, 28.0)
        ax.set_xticks([27.2,27.4,27.6,27.8,28.0])
        ax.grid(axis='y')
        ax.set_xlabel('Mean capped traversal time (s)', labelpad=3)
    a.set_ylabel('Collision rate (%)', labelpad=3)
    a.set_ylim(-1.35,25.4)
    a.set_yticks([0,5,10,15,20,25])
    a.axhspan(0,2,facecolor='#E0EDE7',zorder=-1)
    b.set_ylim(-.19,2.1)
    b.set_yticks([0,.5,1,1.5,2])
    b.set_ylabel('Collision rate (%)', labelpad=3)
    b.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
    for m in METHODS:
        label, color, marker, _ = STYLE[m]
        x, y = data[m]
        for ax in (a, b):
            if ax is b and y>2:
                continue
            ax.plot(x,y,marker=marker,ms=5 if marker!='x' else 6,
                    mec=color,mew=1.2 if marker=='x' else .7,
                    mfc='white' if m=='wait_2d' else color,ls='none',zorder=4)
        if m=='forecast_2d':
            a.annotate(f'{label}\n{y:.2f}% at {x:.2f} s', (x,y),
                       xytext=(7,-1), textcoords='offset points', ha='left', va='top',
                       color=color, fontsize=8.5, fontweight='bold', linespacing=1.05)
        else:
            dx,dy,ha={'wait_2d':(-7,6,'center'), 'both_2d':(7,-1,'left'),
                      'envelope_2d':(8,5,'center'),'approach_2d':(-3,5,'center')}[m]
            va='center' if m=='both_2d' else 'bottom'
            b.annotate(f'{label}\n{y:.2f}% at {x:.2f} s',(x,y),xytext=(dx,dy),
                       textcoords='offset points',ha=ha, va=va, color=color,
                       linespacing=1.0, fontsize=8.25, fontweight='bold')
    save(fig,'Safety_Efficiency')


def draw_series(ax, rows, measure, order):
    for m in order:
        y=[float(rows[(d,m)][measure]) for d in DURATIONS]
        ax.plot(DURATIONS, y, **style_options(m))


def style_options(m):
    label, color, marker, pattern = STYLE[m]
    hollow = m in ('wait_2d','envelope_2d')
    return dict(label=label,color=color,marker=marker,ls=pattern,lw=1.25,
                ms=5 if hollow else 4.2,mfc='white' if hollow else color,
                mew=1.20 if marker=='x' else .9, mec=color)


def sweep():
    data=read(HERE/'Data'/'Outage'/'Summary.csv')
    rows={(int(r['outage_s']),r['method']):r for r in data}
    assert len(rows)==len(DURATIONS)*len(METHODS)
    fig=plt.figure(figsize=(7,3.55))
    plots=[(.063,.58,'(a)  Collision rate (%)','contact_pct',(-1.5,30.5),[0,10,20,30]),
           (.555,.58,'(b)  Collision rate, four planners (%)','contact_pct',(-.17,3.1),[0,1,2,3]),
           (.063,.14,'(c)  Mean wait on successful runs (s)','mean_wait_s_arrived',(-.2,10.6),[0,2,4,6,8,10]),
           (.555,.14,'(d)  Mean capped traversal time (s)','mean_capped_s',(24,32.45),[24,26,28,30,32])]
    for i,(left,bottom,title,measure,limits,ticks) in enumerate(plots):
        ax=fig.add_axes([left,bottom,.407,.295])
        ax.set_xlim(.72,11.28)
        ax.set_xticks(DURATIONS)
        ax.set_ylim(*limits)
        ax.set_yticks(ticks)
        ax.grid(axis='y')
        ax.set_title(title,loc='left',pad=5)
        if i>=2:
            ax.set_xlabel('Detection outage (s)',labelpad=3)
        draw_series(ax, rows, measure, METHODS[1:] if i==1 else METHODS)
    legend=[Line2D([], [], **style_options(m)) for m in METHODS]
    fig.legend(handles=legend,loc='upper center',ncol=5,frameon=False,bbox_to_anchor=(.5,1.004),
               handlelength=2.1,handletextpad=.45,columnspacing=1.5,fontsize=8.6,borderaxespad=.12)
    save(fig,'Outage_Duration')


if __name__=='__main__':
    tradeoff()
    sweep()
