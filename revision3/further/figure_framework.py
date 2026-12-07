"""Vector Figure 1, retaining the manuscript's pastel two-panel visual style."""
from environment import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
OUT=RESULTS/'figures';OUT.mkdir(exist_ok=True)

def main(labels=None,out=None):
    labels=labels or {};destination=OUT if out is None else Path(out)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(7.1,4.7));fig.subplots_adjust(0,0,1,1);ax.set(xlim=(0,10),ylim=(0,6.6));ax.axis('off')
    def box(x,y,w,h,text,color='white',fs=8,edge='#a6a6a6',rounding=.07):
        text=labels.get(text,text)
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0.03,rounding_size={rounding}',facecolor=color,edgecolor=edge,lw=1.1))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,linespacing=1.3)
    def arrow(points,label=None,pos=None,dashed=False):
        xs,ys=zip(*points)
        if len(points)>2:ax.plot(xs[:-1],ys[:-1],color='#082f3c',lw=1,ls='--' if dashed else '-')
        ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=9,lw=1,color='#082f3c',linestyle='--' if dashed else '-'))
        if label:ax.text(*pos,label,ha='center',va='center',fontsize=6.9)
    for x,y,w,h,c in [(.08,4.68,9.84,1.82,'#d2ecf6'),(.08,.08,9.84,4.34,'#fbe5d9')]:
        patch=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.01,rounding_size=.13',facecolor=c,edgecolor='#082f3c',lw=1.2,linestyle=(0,(7,4)));ax.add_patch(patch)
    ax.text(.25,6.22,'(a) Offline: constrained preview MPC and mass-dependent policy learning',fontsize=9)
    box(.35,5.05,2.25,.80,'Roads, states and\ntraining mass nodes','#f1f0dc')
    box(3.1,5.05,2.65,.80,'Constrained preview MPC\npaired actions across masses','#b5e3a0')
    box(6.40,5.05,3.05,.80,'One mass-conditioned NN\ncommon action + mass correction','#a7caea')
    arrow([(2.63,5.45),(3.06,5.45)]);arrow([(5.78,5.45),(6.36,5.45)])
    ax.text(.25,4.14,'(b) Load preparation and online control using the same learned policy',fontsize=9)
    box(.35,3.04,2.25,.68,'Parked after loading\nstatic deflection and force','#f1f0dc')
    box(3.02,3.04,2.82,.68,'Calibrated mass and\nobserved equilibrium origin','#efd0ed')
    box(6.40,3.04,3.05,.68,'Hold mass and reference\nprepare single-output NN','#a7caea')
    arrow([(2.64,3.38),(2.98,3.38)]);arrow([(5.88,3.38),(6.36,3.38)])
    box(.35,1.65,1.62,.72,'State and\nroad preview')
    box(2.42,1.65,2.02,.72,'Equilibrium\ntransformation')
    box(4.92,1.65,2.08,.72,'Mass-conditioned NN\nheld / updated mass','#a7caea',fs=7.4)
    box(7.42,1.65,.95,.72,'Force\nprojection','#f2ac85',fs=7.3)
    box(8.83,1.65,.69,.72,'Vehicle','#b5e3a0',fs=7.0)
    for a,b in [((2.0,2.01),(2.38,2.01)),((4.48,2.01),(4.88,2.01)),((7.04,2.01),(7.38,2.01)),((8.41,2.01),(8.79,2.01))]:arrow([a,b])
    arrow([(4.15,3.0),(4.15,2.78),(3.43,2.78),(3.43,2.41)],'reference',(4.12,2.57))
    arrow([(7.93,3.0),(7.93,2.87),(5.96,2.87),(5.96,2.41)])
    box(2.42,.35,3.08,.70,'Dynamic RLS when enabled\nstate, applied force, acceleration','#efd0ed',fs=7.5)
    arrow([(9.18,1.61),(9.18,.18),(.18,.18),(.18,2.01),(.31,2.01)])
    arrow([(9.18,.70),(5.54,.70)],'feedback',(7.60,.87))
    arrow([(3.43,1.09),(3.43,1.61)],'estimated reference',(4.25,1.33),dashed=True)
    arrow([(5.54,.54),(6.25,.54),(6.25,1.61)],'estimated mass',(6.96,1.28),dashed=True)
    arrow([(9.48,5.45),(9.80,5.45),(9.80,2.55),(6.78,2.55),(6.78,2.41)],dashed=True)
    ax.text(5.18,4.75,'Frozen weights; zero-equilibrium output correction',fontsize=7.0,ha='center')
    for ext in ['png','pdf','svg']:fig.savefig(destination/f'figure1.{ext}',dpi=600)
    plt.close(fig)

if __name__=='__main__':main()
