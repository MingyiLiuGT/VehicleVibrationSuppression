"""Publication figures from frozen final experiments; preserve two-panel widths."""
from environment import *
from final_suite import selected
from controlled_tests import policy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=RESULTS/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'legend.fontsize':6,'axes.grid':True,'grid.alpha':.25,'axes.spines.top':True,'axes.spines.right':True,'pdf.fonttype':42,'svg.fonttype':'none'})
def finish(fig,name):
    fig.subplots_adjust(left=.20,right=.95,top=.94,bottom=.12,hspace=.62)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{ext}',dpi=600)
    plt.close(fig)
def fitting():
    fig,ax=plt.subplots(2,1,figsize=(3.7,4.9));rows=list(csv.DictReader((BASE/'results/wheelhop/history_final.csv').open()))
    ep=[0]+[int(r['epoch']) for r in rows];err=[.772]+[float(r['action_rmse_N']) for r in rows]
    ax[0].plot(ep,err,'b-o',markersize=3,lw=1.05);ax[0].set(xlabel='Coverage training epoch',ylabel='Validation action RMSE [N]',xlim=(0,300));ax[0].set_title('(a) Extended-band validation',loc='left')
    z=np.load(ROOT/'results/dataset.npz');p=policy(selected());target=500*z['test_y'];pred=np.clip(p.predict(z['test_x']),-500,500)
    ax[1].plot([-500,500],[-500,500],'k--',lw=.7,label='Exact agreement');ax[1].scatter(target[::8],pred[::8],s=3,c='#0000ff',alpha=.35,edgecolors='none',label='NN test actions')
    ax[1].set(xlabel='MPC force [N]',ylabel='NN force [N]',xlim=(-550,550),ylim=(-550,550));ax[1].set_title('(b) Projected test actions',loc='left');ax[1].legend(loc='upper left');finish(fig,'figure3')
def timing(preprocess_label='Preview, RLS and reference'):
    s=json.loads((RESULTS/'timing/summary.json').read_text())['methods'];methods=['NN_held','MPC_held','NN_adaptive','MPC_rebuild','MPC_reuse'];labels=['Held\nNN','Held\nMPC','Adaptive\nNN','MPC\nrebuild','MPC\nreuse'];x=np.arange(5);fig,ax=plt.subplots(2,1,figsize=(3.7,4.9));bottom=np.zeros(5)
    for key,c,label in [('preprocess_ms','#009fa8',preprocess_label),('model_update_ms','#8d4caa','Model and solver update'),('solve_ms','#0000ff','Inference / QP solve')]:
        y=np.array([s[m][key]['mean'] for m in methods]);ax[0].bar(x,y,bottom=bottom,color=c,width=.58,label=label);bottom+=y
    ax[0].legend(loc='upper left',fontsize=5.7);ax[0].set_ylim(0,bottom.max()*1.40)
    mu=np.array([s[m]['total_ms']['mean'] for m in methods]);sd=np.array([s[m]['total_ms']['sd'] for m in methods]);ax[1].bar(x,mu,yerr=sd,capsize=2,width=.58,color=['#0000ff','#009fa8','#ff0000','#8d4caa','#228833'],error_kw={'linewidth':.8});ax[1].set_ylim(0,max(mu+sd)*1.12)
    for i in range(2):ax[i].set(xticks=x,xticklabels=labels,ylabel='Software latency [ms]');ax[i].tick_params(axis='x',labelsize=6);ax[i].grid(axis='x',visible=False)
    ax[0].set_title('(a) Mean latency components',loc='left');ax[1].set_title('(b) Complete path, mean ± SD',loc='left');finish(fig,'figure4')
def bump():
    fig,ax=plt.subplots(2,1,figsize=(3.7,4.9));t=np.arange(600)*.01;z=np.load(RESULTS/'uniform_traces/bump_4300_NN.npz');ix=t<=3
    ax[0].plot(t[ix],1000*z['road'][:600][ix],'k-',lw=1.05)
    for method,c,ls in [('FFPD','#228833',':'),('MPC','#0000ff','-'),('NN','#ff0000','--')]:
        h=z if method=='NN' else np.load(ROOT/f'results/traces/bump_4300_{method}.npz');ax[1].plot(t[ix],h['y'][ix,0],color=c,ls=ls,lw=1.1,label=method)
    for a in ax:a.set(xlim=(0,3),xlabel='Time [s]')
    ax[0].set(ylabel='Road elevation [mm]');ax[1].set(ylabel='Body acceleration [m/s²]');ax[1].legend(loc='upper right');ax[0].set_title('(a) Speed bump input',loc='left');ax[1].set_title('(b) Body acceleration',loc='left');finish(fig,'figure5')
def load():
    f=json.loads((RESULTS/'findings.json').read_text());fig,ax=plt.subplots(2,1,figsize=(3.7,4.9))
    for fam,c,ls,marker,label in [('sine','#0000ff','-','o','Sinusoid'),('multisine','#ff0000','--','s','Multisine'),('bump','#228833',':','^','Bump'),('measured','#8d4caa','-.','D','Measured')]:
        rows=[r for r in f['by_mass'] if r['family']==fam];x=[r['mass'] for r in rows]
        for j,k in [(0,'cost_ratio'),(1,'rms_gain_pct')]:ax[j].plot(x,[r[k] for r in rows],color=c,ls=ls,marker=marker,ms=3,lw=1.,label=label,markerfacecolor='white')
    ax[0].axhline(1,color='gray',ls=':',lw=.6);ax[1].axhline(0,color='gray',ls=':',lw=.6)
    for a in ax:a.set(xlim=(235,365),xticks=[240,270,300,330,360],xlabel='Sprung mass [kg]')
    ax[0].set(ylabel='Mean cost ratio, NN / MPC',ylim=(.985,1.175));ax[1].set(ylabel='Acceleration RMS reduction [%]',ylim=(-6,6));ax[0].legend(loc='upper right',ncol=2,fontsize=5.8);ax[1].legend(loc='upper right',ncol=2,fontsize=5.8)
    ax[0].set_title('(a) Control cost across loads',loc='left');ax[1].set_title('(b) Effect of mass calibration',loc='left');finish(fig,'figure7')
def interpolation():
    f=json.loads((RESULTS/'offline_scores.json').read_text());fig,ax=plt.subplots(2,1,figsize=(3.7,4.9))
    styles=[('input0','#0000ff',':','o','Mass input, 0'),('input25','#009fa8','--','s','Mass input, 25'),('heads0','#228833',':','^','Eight outputs, 0'),('heads25','#ff0000','-','D','Eight outputs, 25'),('final','#444444','-.','x','Deployed NN')]
    for name,c,ls,mark,label in styles:
        row=next(r for r in f['models'] if r['model']==name)['offgrid'];x=[r['mass'] for r in row]
        for j,k in [(0,'action_rmse_N'),(1,'difference_rmse_N')]:ax[j].plot(x,[r[k] for r in row],color=c,ls=ls,marker=mark,ms=3,lw=1.,label=label)
    for a in ax:a.set(xlim=(250,350),xticks=[255,285,315,345],xlabel='Untrained sprung mass [kg]')
    ax[0].set(ylabel='Action RMSE [N]',ylim=(2.5,3.45));ax[1].set(ylabel='Action-difference RMSE [N]',ylim=(0,1.12));ax[0].legend(ncol=2,loc='upper center',fontsize=5.3,columnspacing=.7)
    ax[0].set_title('(a) Absolute force prediction',loc='left');ax[1].set_title('(b) Cross-mass action differences',loc='left');finish(fig,'figure11')
if __name__=='__main__':
    with threadpool_limits(limits=1):fitting();timing();bump();load();interpolation()
