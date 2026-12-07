"""Update affected figures, keeping existing colors, fonts and panel widths."""
from study import *
from final_validation import FINAL,selected
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import importlib.util
spec=importlib.util.spec_from_file_location('retained_publication_figures',ROOT/'revision3/further/figures.py')
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
from framework_diagram import draw_framework

FIG=FINAL/'figures';FIG.mkdir(exist_ok=True)
previous.RESULTS=FINAL;previous.OUT=FIG;previous.selected=selected
finish=previous.finish

def fitting():
    fig,ax=plt.subplots(2,1,figsize=(3.7,4.9));report=json.loads((OUT/'nominal1_report.json').read_text())
    history=report['history'];baseline=json.loads((OUT/'learning_baseline.json').read_text())
    x=[0]+[v['epoch'] for v in history];y=[baseline['high']['action_rmse_N']]+[v['validation']['high']['action_rmse_N'] for v in history]
    ax[0].plot(x,y,'b-o',ms=3,lw=1.05);ax[0].set(xlabel='Refinement epoch',ylabel='Validation action RMSE [N]',xlim=(0,300));ax[0].set_title('(a) Extended-band validation',loc='left')
    z=np.load(ROOT/'results/dataset.npz');p=EquilibriumPolicy(selected());target=500*z['test_y'];pred=np.clip(p.predict(z['test_x']),-500,500)
    ax[1].plot([-500,500],[-500,500],'k--',lw=.7,label='Exact agreement');ax[1].scatter(target[::8],pred[::8],s=3,c='#0000ff',alpha=.35,edgecolors='none',label='NN test actions')
    ax[1].set(xlabel='MPC force [N]',ylabel='NN force [N]',xlim=(-550,550),ylim=(-550,550));ax[1].set_title('(b) Projected test actions',loc='left');ax[1].legend(loc='upper left');finish(fig,'figure3')

def measured():
    z=np.load(FINAL/'measured_matched.npz');fig,ax=plt.subplots(2,1,figsize=(3.7,4.9));t=np.arange(800)*.01-2;sl=slice(200,800)
    ax[0].plot(t[sl],1000*z['road'][1,sl],'k-',lw=1.05)
    for mode,col,ls,label in [('FFPD','#228833',':','FFPD'),('MPC_no_preview','#8d4caa','--','MPC without preview'),('MPC','#0000ff','-','MPC')]:
        h=np.load(ROOT/f'results/road_coverage/traces/existing__1__{mode}.npz');ax[1].plot(t[sl],h['y'][sl,0],color=col,ls=ls,lw=1.,label=label)
    ax[1].plot(t[sl],z['acc'][1,sl],color='#ff0000',ls='-.',lw=1.,label='NN')
    for a in ax:a.set(xlabel='Time [s]',xlim=(0,6))
    ax[0].set(ylabel='Road elevation [mm]');ax[1].set(ylabel='Body acceleration [m/s²]');ax[1].legend(loc='upper left',fontsize=5.8)
    ax[0].set_title('(a) Measured road input',loc='left');ax[1].set_title('(b) Body acceleration',loc='left');finish(fig,'figure6')

def load():
    f=json.loads((FINAL/'findings.json').read_text());fig,ax=plt.subplots(2,1,figsize=(3.7,4.9))
    for family,color,ls,marker,label in [('sine','#0000ff','-','o','Sinusoid'),('multisine','#ff0000','--','s','Multisine'),('bump','#228833',':','^','Bump'),('measured','#8d4caa','-.','D','Measured')]:
        rows=[r for r in f['by_mass'] if r['family']==family and 240<=r['mass']<=360]
        ax[0].plot([r['mass'] for r in rows],[r['cost_ratio'] for r in rows],color=color,ls=ls,marker=marker,ms=3,lw=1,label=label,markerfacecolor='white')
    ax[0].axhline(1,color='gray',ls=':',lw=.6);ax[0].set(xlim=(235,365),xticks=[240,270,300,330,360],xlabel='Sprung mass [kg]',ylabel='Mean cost ratio, NN / MPC',ylim=(.985,1.145));ax[0].legend(loc='upper right',ncol=2,fontsize=5.8)
    cases=['reference_minus','reference_small_minus','noise_only','reference_small_plus','reference_plus'];x=[-.2,-.05,0,.05,.2]
    for method,color,ls,marker,label in [('new_direct','#ff0000','--','o','NN, direct state'),('new_observer','#ff0000','-','s','NN, prediction'),('mpc_direct','#0000ff','--','^','MPC, direct state'),('mpc_observer','#0000ff','-','D','MPC, prediction')]:
        y=[next(r['acc_rms'] for r in f['reference'] if r['family']=='measured' and r['condition']==c and r['method']==method) for c in cases]
        ax[1].plot(x,y,color=color,ls=ls,marker=marker,ms=3,lw=1,label=label,markerfacecolor='white')
    ax[1].set(xlim=(-.22,.22),xticks=[-.2,-.1,0,.1,.2],xlabel='Body reference error [mm]',ylabel='Acceleration RMS [m/s²]');ax[1].legend(loc='upper center',ncol=2,fontsize=5.2)
    ax[0].set_title('(a) Control cost across loads',loc='left');ax[1].set_title('(b) Measured roads with reference error',loc='left');finish(fig,'figure7')

def dynamic():
    fig,ax=plt.subplots(2,1,figsize=(3.7,4.9))
    for j,m in enumerate([200,420]):
        z=np.load(FINAL/f'dynamic/traces/selected_payload_sine_switch_{m}.npz')
        for mode,col,ls,label in [('fixed','#0000ff','-','Fixed mass'),('adaptive','#ff0000','--','RLS mass'),('oracle','#009fa8','-.','True mass')]:
            a=z['acc'][z['mode']==mode,400:2000];curve=np.sqrt(np.cumsum(a*a,axis=1)/np.arange(1,1601)).mean(0)
            ax[j].plot(np.arange(1600)*.1,curve,color=col,ls=ls,lw=1.1,label=label)
        ax[j].set(xlim=(0,160),xlabel='Distance after load change [m]',ylabel='Cumulative acceleration\nRMS [m/s²]');ax[j].legend(loc='upper right');ax[j].set_title(f'({"ab"[j]}) Payload change: 300 → {m} kg',loc='left')
    finish(fig,'figure8')

def interpolation():
    f=json.loads((OUT/'final_round/learning/offline.json').read_text());fig,ax=plt.subplots(2,1,figsize=(3.7,4.9))
    styles=[('raw0','#0000ff',':','o','Raw loss, 0'),('raw1','#228833','--','^','Raw loss, 1'),('raw25','#009fa8','-.','s','Raw loss, 25'),('deployed0','#8d4caa',':','D','Deployed loss, 0'),('deployed1','#ff0000','-','+','Deployed loss, 1'),('deployed25','#222222','--','x','Deployed loss, 25')]
    for name,c,ls,mark,label in styles:
        row=next(r for r in f if r['model']==name)['offgrid'];x=[r['mass'] for r in row]
        for j,k in [(0,'action_rmse_N'),(1,'difference_rmse_N')]:ax[j].plot(x,[r[k] for r in row],color=c,ls=ls,marker=mark,ms=3,lw=1.,label=label)
    for a in ax:a.set(xlim=(250,350),xticks=[255,285,315,345],xlabel='Untrained sprung mass [kg]')
    ax[0].set(ylabel='Action RMSE [N]',ylim=(2.2,3.05));ax[1].set(ylabel='Action-difference RMSE [N]',ylim=(0,1.0));ax[0].legend(ncol=2,loc='upper center',fontsize=5.3,columnspacing=.7)
    ax[0].set_title('(a) Absolute force prediction',loc='left');ax[1].set_title('(b) Cross-mass action differences',loc='left');finish(fig,'figure11')

def main():
    draw_framework(FIG)
    fitting();previous.timing(preprocess_label='Preview and estimation');previous.bump();measured();load();dynamic();interpolation()

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
