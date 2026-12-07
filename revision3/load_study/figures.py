from study_env import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=RESULTS/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'legend.fontsize':6,'axes.grid':True,'grid.alpha':.25,'axes.spines.top':True,'axes.spines.right':True,'pdf.fonttype':42,'svg.fonttype':'none'})
def finish(fig,name):
 fig.subplots_adjust(left=.20,right=.95,top=.95,bottom=.12,hspace=.55)
 fig.canvas.draw()
 renderer=fig.canvas.get_renderer();bounds=fig.bbox
 for ax in fig.axes:
  ticks=[label for loc,label in zip(ax.get_xticks(),ax.get_xticklabels()) if ax.get_xlim()[0]<=loc<=ax.get_xlim()[1]]
  ticks += [label for loc,label in zip(ax.get_yticks(),ax.get_yticklabels()) if ax.get_ylim()[0]<=loc<=ax.get_ylim()[1]]
  for text in [ax.xaxis.label,ax.yaxis.label,*ticks]:
   if text.get_visible() and text.get_text():
    box=text.get_window_extent(renderer)
    assert box.x0>=bounds.x0 and box.x1<=bounds.x1 and box.y0>=bounds.y0 and box.y1<=bounds.y1,(name,text.get_text(),box)
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{ext}',dpi=600)
 plt.close(fig)
def mass():
 f,ax=plt.subplots(2,1,figsize=(3.7,4.9));g,bx=plt.subplots(2,1,figsize=(3.7,4.9))
 for j,m in enumerate([200,420]):
  z=np.load(RESULTS/'dynamic/traces'/f'centered_payload_sine_switch_{m}.npz');t=np.arange(2400)*.01;ix=z['mode']=='adaptive';est=z['estimate'][ix];mu=est.mean(0);sd=est.std(0,ddof=1)
  ax[j].fill_between(t,mu-sd,mu+sd,color='#ff0000',alpha=.12,lw=0,label='±1 SD');ax[j].plot(t,z['true_mass'][0],'k--',lw=1.05,label='True mass');ax[j].plot(t,mu,'r-',lw=1.1,label='RLS estimate');ax[j].set(xlim=(0,24),xticks=np.arange(0,25,4),xlabel='Time [s]',ylabel='Sprung mass [kg]');ax[j].legend(loc='upper right');ax[j].set_ylim((180,340) if m==200 else (280,460));ax[j].set_title(f'({"ab"[j]}) Payload change: 300 → {m} kg',loc='left')
  for k in [4,20]:ax[j].axvline(k,color='gray',ls=':',lw=.7)
  for mode,col,ls,label in [('fixed','#0000ff','-','Fixed mass'),('adaptive','#ff0000','--','RLS mass'),('oracle','#009fa8','-.','True mass')]:
   a=z['acc'][z['mode']==mode,400:2000];curve=np.sqrt(np.cumsum(a*a,axis=1)/np.arange(1,1601)).mean(0);bx[j].plot(np.arange(1600)*.1,curve,color=col,ls=ls,lw=1.1,label=label)
  bx[j].set(xlim=(0,160),xlabel='Distance after load change [m]',ylabel='Cumulative acceleration\nRMS [m/s²]');bx[j].legend(loc='upper right');bx[j].set_title(f'({"ab"[j]}) Payload change: 300 → {m} kg',loc='left')
 finish(f,'figure7');finish(g,'figure8')
def timing():
 s=json.loads((RESULTS/'timing/summary.json').read_text())['methods'];methods=['NN_held','MPC_held','NN_adaptive','MPC_rebuild','MPC_reuse'];labels=['Held\nNN','Held\nMPC','Adaptive\nNN','MPC\nrebuild','MPC\nreuse'];x=np.arange(5);fig,ax=plt.subplots(2,1,figsize=(3.7,4.9));bottom=np.zeros(5)
 for key,c,label in [('preprocess_ms','#009fa8','Preview, RLS and reference'),('model_update_ms','#8d4caa','Model and solver update'),('solve_ms','#0000ff','Inference / QP solve')]:
  y=np.array([s[m][key]['mean'] for m in methods]);ax[0].bar(x,y,bottom=bottom,color=c,width=.58,label=label);bottom+=y
 ax[0].legend(loc='upper left',fontsize=5.7);ax[0].set_ylim(0,bottom.max()*1.40)
 mu=np.array([s[m]['total_ms']['mean'] for m in methods]);sd=np.array([s[m]['total_ms']['sd'] for m in methods]);ax[1].bar(x,mu,yerr=sd,capsize=2,width=.58,color=['#0000ff','#009fa8','#ff0000','#8d4caa','#228833'],error_kw={'linewidth':.8});ax[1].set_ylim(0,max(mu+sd)*1.12)
 for i in range(2):ax[i].set(xticks=x,xticklabels=labels,ylabel='Software latency [ms]');ax[i].tick_params(axis='x',labelsize=6);ax[i].grid(axis='x',visible=False)
 ax[0].set_title('(a) Mean latency components',loc='left');ax[1].set_title('(b) Complete path, mean ± SD',loc='left');finish(fig,'figure4')

def measured():
 f,ax=plt.subplots(2,1,figsize=(3.7,4.9))
 z=np.load(RESULTS/'parked_traces/measured_300.npz');j=int(np.flatnonzero(z['method']=='oracle')[0]);t=np.arange(800)*.01-2;sl=slice(200,800)
 ax[0].plot(t[sl],1000*z['road'][1,j,sl],color='black',lw=1.05)
 for mode,col,ls,label in [('FFPD','#228833',':','FFPD'),('MPC_no_preview','#8d4caa','--','MPC without preview'),('MPC','#0000ff','-','MPC')]:
  h=np.load(ROOT/f'results/road_coverage/traces/existing__1__{mode}.npz')
  ax[1].plot(t[sl],h['y'][sl,0],color=col,ls=ls,lw=1.,label=label)
 ax[1].plot(t[sl],z['acc'][1,j,sl],color='#ff0000',ls='-.',lw=1.,label='NN')
 ax[0].set(ylabel='Road elevation [mm]',xlabel='Time [s]',xlim=(0,6));ax[1].set(ylabel='Body acceleration [m/s²]',xlabel='Time [s]',xlim=(0,6))
 ax[0].set_title('(a) Measured road input',loc='left');ax[1].set_title('(b) Body acceleration',loc='left');ax[1].legend(fontsize=5.8,loc='upper left')
 finish(f,'figure6')

if __name__=='__main__':mass();timing();measured()

