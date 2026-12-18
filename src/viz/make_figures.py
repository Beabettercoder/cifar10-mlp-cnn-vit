"""Report graphics, reconstructed solely from logs, paired statistics and archived arrays."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

F=['mlp','cnn','vit']
N=['MLP','CNN','ViT']
K=['#315A91','#B35220','#00776F']
D=['#415B78','#B35220']
GRAY='#000000'
CNS='飞机 汽车 鸟 猫 鹿 狗 蛙 马 船 卡车'.split()
EN='airplane automobile bird cat deer dog frog horse ship truck'.split()
A='exp1_cifar10_anchor'
def style():
    # Use installed typefaces, or locally supplied licensed TTF/TTC files.
    for font in Path('fonts').glob('*'):
        if font.suffix.lower() in ('.ttf','.ttc','.otf'):fontManager.addfont(str(font))
    needed=['Times New Roman','SimSun']
    missing=set(needed)-{f.name for f in fontManager.ttflist}
    if missing:raise RuntimeError('Missing fonts: '+str(missing)+'. Install them or place in fonts/.')
    mpl.rcParams.update({'svg.fonttype':'path','svg.hashsalt':'m08g11002','font.family':needed,'font.size':11.5,'figure.dpi':110,
      'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#A4B3BD','axes.linewidth':.7,
      'axes.labelcolor':'#000000','text.color':'#000000','xtick.color':'#000000','ytick.color':'#000000',
      'axes.titlesize':12.5,'axes.titleweight':'normal','axes.titlepad':7,'axes.unicode_minus':False,
      'grid.color':'#DCE3EB','grid.linewidth':.65,'legend.frameon':False,'legend.fontsize':9.6,
      'xtick.major.size':2.5,'ytick.major.size':2.5,'pdf.fonttype':42,'pdf.compression':8})
def save(fig,name):
    for fmt in ['png','pdf','svg']:
        fig.savefig(O/(name+'.'+fmt),bbox_inches='tight',pad_inches=.04,dpi=450,facecolor='white')
    plt.close(fig)
def axes(a,t,yl=None):
    a.grid(axis='y');a.set_axisbelow(True)
    a.set_title(t,loc='left')
    if yl:a.set_ylabel(yl)
def raw(row):
    return json.loads((L/row/'summary.json').read_text('utf8'))
def curves(g,f,k):
    return np.array([[json.loads(t)[k] for t in (L/r/'train_log.jsonl').read_text().splitlines()]
                     for r in ids(g,f)])
def ids(g,f):
    return runs.loc[(runs.group==g)&(runs.model_family==f)].sort_values('seed').run_id
def get(g,f,n=5):
    return runs.loc[(runs.group==g)&(runs.model_family==f)].sort_values('seed').test_acc.values[:n]*100
def lines(a,values,label,c,m='o',x=None):
    mu=np.array([np.mean(xi) for xi in values])
    sd=np.array([np.std(xi,ddof=1) for xi in values])
    a.errorbar(np.arange(len(mu)) if x is None else x,mu,yerr=sd,color=c,fmt=m+'-',ms=5,
               mec='white',mew=.55,lw=1.8,elinewidth=1,capsize=3,label=label)
def key(fig,ax,cols=3):
    h,l=ax.get_legend_handles_labels()
    fig.legend(h,l,ncol=cols,loc='lower center',bbox_to_anchor=(.5,-.025),columnspacing=2)
def maincurves():
    fig,aa=plt.subplots(1,2,figsize=(7,3.13));fig.subplots_adjust(wspace=.31,bottom=.32)
    for a,k,t in zip(aa,['train_acc','val_acc'],['(a)  训练准确率','(b)  验证准确率']):
        axes(a,t,'准确率 / %' if a is aa[0] else None)
        for f,c,n in zip(F,K,N):
            y=curves(A,f,k)*100;x=np.arange(1,y.shape[1]+1);mu=y.mean(0);sd=y.std(0,ddof=1)
            a.fill_between(x,mu-sd,mu+sd,color=c,alpha=.19,lw=0)
            a.plot(x,mu,color=c,label=n,lw=1.65)
        a.set(ylim=(20,101),xlim=(0,100),xlabel='训练轮次')
    key(fig,aa[0]);save(fig,'01_learning')
def scale():
    fig,aa=plt.subplots(1,2,figsize=(7,3.17));fig.subplots_adjust(wspace=.27,bottom=.32)
    axes(aa[0],'(a)  不同参数量','测试准确率 / %');axes(aa[1],'(b)  固定 35 100 步')
    for f,c,n,m in zip(F,K,N,'os^'):
        lines(aa[0],[get(A if t=='1.0' else 'exp2_scale_'+t+'M',f) for t in ['0.1','0.3','1.0','3.0','10.0']],n,c,m)
        lines(aa[1],[get('exp3_data_'+str(t)+'pct',f) for t in [1,5,10,25]],n,c,m,x=[1,5,10,25])
    aa[0].set(xticks=range(5),xticklabels=['0.1','0.3','1','3','10'],xlabel='容量档位 / 百万参数',ylim=(48,98))
    aa[1].set(xticks=[1,5,10,25],xlabel='训练集占比 / %',ylim=(25,94))
    key(fig,aa[0]);save(fig,'02_scale')
def spatial():
    fig,aa=plt.subplots(1,2,figsize=(7.1,2.85),gridspec_kw={'width_ratios':[1.22,1]})
    fig.subplots_adjust(wspace=.40,bottom=.23)
    axes(aa[0],'(a)  重新训练后的配对差值','变化 / 百分点')
    aa[0].axhline(0,color='#5D758B',lw=.8)
    for j,(k,n) in enumerate(zip(['pixel','patch4','patch8'],['像素','4×4 块','8×8 块'])):
        for i,(f,c,m) in enumerate(zip(F,K,'os^')):
            y=get('exp3_perm_'+k,f)
            dif=y-get(A,f,len(y))
            aa[0].errorbar(j+.155*(i-1),dif.mean(),yerr=dif.std(ddof=1),color=c,
                           marker=m,ms=6,lw=1,capsize=3,label=N[i] if j==0 else None)
    aa[0].set(xticks=range(3),xticklabels=['像素','4×4 块','8×8 块'],xlim=(-.52,2.5),ylim=(-30,5))
    aa[0].legend(loc='lower right',ncol=1,handletextpad=.3)
    axes(aa[1],'(b)  ViT 切块边长','测试准确率 / %')
    lines(aa[1],[get(A if i==4 else 'exp3_vit_patch'+str(i),'vit') for i in [2,4,8,16]],'ViT',K[2],'^')
    aa[1].set(xticks=range(4),xticklabels=[2,4,8,16],xlabel='边长 / 像素',ylim=(60,83))
    save(fig,'03_spatial')
def mesh(a,rgb):
    # One filled quadrilateral per original sample pixel; no embedded bitmap.
    n,m=rgb.shape[:2]
    a.pcolormesh(np.arange(m+1)-.5,np.arange(n+1)-.5,rgb,shading="flat",
                 edgecolors="face",linewidth=.075,antialiased=False)
    a.set(aspect="equal",xlim=(-.5,m-.5),ylim=(n-.5,-.5))

def shifts():
    fig,aa=plt.subplots(2,3,figsize=(7,4.1))
    fig.subplots_adjust(hspace=.16,wspace=.14)
    cm=LinearSegmentedColormap.from_list('navy',['#FFFFFF','#DFECF2','#B0D4E0','#77B3C7'])
    for j,(f,n) in enumerate(zip(F,N)):
        for i,g in enumerate(['exp3_noaug',A]):
            a=aa[i,j]; grid=[-8,-4,0,4,8]
            vals=np.array([[[100*raw_grid[f'{x},{y}'] for x in grid] for y in grid] for raw_grid in
                          [raw(r)['shift_grid_acc'] for r in ids(g,f)]]).mean(0)
            mesh(a,cm(vals/100))
            for yy,xx in np.ndindex(5,5):
                val=vals[yy,xx]
                a.text(xx,yy,f'{val:.0f}',fontsize=10.5,color='black',
                       ha='center',va='center')
            a.set(xticks=range(5),yticks=range(5),xticklabels=grid if i else [],yticklabels=grid if not j else [])
            if i==0:a.set_title(n)
            if j==0:a.set_ylabel(['无增强   Δy','有增强   Δy'][i])
            if i:a.set_xlabel('Δx / 像素',labelpad=2)
            a.tick_params(length=0,labelsize=9)
            for s in a.spines.values(): s.set_visible(False)
    save(fig,'04_shift')
def depth():
    fig,aa=plt.subplots(1,3,figsize=(7.35,2.93));fig.subplots_adjust(wspace=.31,bottom=.32)
    for j,(f,n,depths) in enumerate(zip(F,N,[[1,2,4,8,16,32],[8,14,20,32,44,56],[1,2,4,6,8,12]])):
        a=aa[j];axes(a,n,'测试准确率 / %' if j==0 else None)
        for y,c,m,label in zip([0,1],D,'os',['无残差','有残差']):
            tag=(['nores','fullres'] if f=='vit' else ['plain_bn','res_bn'])[y]
            values=[]
            for d in depths:
                if f=='mlp' and d==1 and y: continue
                g=A if d==4 and ((f=='mlp' and not y) or (f=='vit' and y)) else f'exp4_{f}_d{d}_{tag}'
                values.append(get(g,f,3))
            lines(a,values,label,c,m,x=np.arange(6-len(values),6))
        a.set(xticks=range(6),xticklabels=depths,xlabel=['隐藏层数','网络深度','编码块数'][j])
        a.tick_params(labelsize=9)
    key(fig,aa[0],2);save(fig,'05_depth')
def gradient():
    fig,aa=plt.subplots(1,2,figsize=(7.05,3.52));fig.subplots_adjust(wspace=.4,bottom=.365)
    axes(aa[0],'(a)  CNN-56 训练误差','错误率 / %')
    axes(aa[1],'(b)  第 5 轮参数梯度','梯度二范数')
    df=pd.read_csv(R/'grad_norms.csv')
    for tag,c,l in zip(['plain_bn','res_bn','plain_nonorm','res_nonorm'],D+['#418A89','#85659B'],
                       ['无残差 + BN','残差 + BN','无残差、无 BN','缩放残差、无 BN']):
        g='exp4_cnn_d56_'+tag
        y=(1-curves(g,'cnn','train_acc'))*100
        aa[0].plot(np.arange(1,101),y.mean(0),c=c,label=l,lw=1.55)
        b=df[(df.group==g)&(df.epoch==5)].groupby('layer').grad_norm.mean()
        vals=b[['stem']+sorted(t for t in b.index if t.startswith('block'))+['head']].values
        aa[1].plot(vals,color=c,lw=1.35)
    aa[0].set(xlabel='训练轮次',xlim=(0,100));aa[1].set(yscale='log',xticks=[0,9,18,28],xticklabels=['输入','9','18','输出'],xlabel='按前向顺序排列的层组')
    key(fig,aa[0],2);save(fig,'06_gradient')
def cases(z):
    data=pd.read_csv(R/'high_conf_errors.csv')
    aa=pd.read_csv(R/'cases_by_seed.csv')
    fig,axes_=plt.subplots(2,4,figsize=(7.4,5.06))
    fig.subplots_adjust(left=.01,right=.99,top=.92,bottom=.21,hspace=1.32,wspace=.18)
    for i,a in enumerate(axes_.ravel()):
        row=data.iloc[i]
        mesh(a,z['gallery_imgs'][i].transpose(1,2,0))
        a.axis('off');a.set_title('#%s   %s'%(row.test_idx,CNS[EN.index(row.true_label)]),fontsize=11,pad=4)
        for j,(f,n) in enumerate(zip(F,N)):
            label=row[f+'_pred'];prob=row[f+'_conf']*100
            nt=aa[(aa.test_idx==row.test_idx)&(aa.family==f)]
            cnt=(nt.predicted==nt.truth).sum()
            s=f"{n}  {'正' if label==row.true_label else '误'} {CNS[EN.index(label)]} {prob:.0f}%  {cnt}/5"
            a.text(.5,-.09-j*.245,s,ha='center',va='top',transform=a.transAxes,fontsize=10.5,
                   color='black')
    save(fig,'07_errors')
def explain(z):
    fig,aa=plt.subplots(3,6,figsize=(7.1,3.3))
    fig.subplots_adjust(wspace=.055,hspace=.055,left=.145,right=.998,bottom=.015,top=.89)
    for i in range(3):
        for j in range(6):
            a=aa[i,j];a.set(xticks=[],yticks=[])
            for sp in a.spines.values():sp.set_visible(False)
            rgb=z['sample_imgs'][j].transpose(1,2,0)
            if i:
                # Interpolate the measured 8 x 8 response at the 32 x 32 pixel centres.
                response=z[['gradcams','rollouts'][i-1]][j]
                nodes=np.arange(8)*4+1.5
                interp=lambda v: np.interp(np.arange(32),nodes,v)
                heat=np.apply_along_axis(interp,0,np.apply_along_axis(interp,1,response))
                rgb=.43*rgb+.57*plt.get_cmap('inferno')(heat)[:,:,:3]
            mesh(a,rgb)
            if not i:a.set_title(CNS[z['sample_labels'][j]],fontsize=10.5,pad=4)
            if not j:a.text(-.09,.5,['原图','Grad-CAM','Rollout'][i],ha='right',va='center',transform=a.transAxes,fontsize=10)
    save(fig,'08_maps')
    fig,aa=plt.subplots(1,3,figsize=(7.2,2.86));fig.subplots_adjust(wspace=.08,bottom=.255,top=.85)
    for a,f,n in zip(aa,F,N):
        a.set_title(n,pad=1);a.axis('off')
        a.scatter(*z['tsne_'+f].T,c=z['tsne_y'],s=4,alpha=.79,cmap='tab10',edgecolors='none',rasterized=False)
    fig.legend(handles=[Line2D([],[],color=plt.cm.tab10(i),marker='o',lw=0,label=s) for i,s in enumerate(CNS)],
               loc='lower center',ncol=5,columnspacing=1.25,handletextpad=.05)
    save(fig,'09_tsne')
def early():
    fig,aa=plt.subplots(1,2,figsize=(7.05,3.15));fig.subplots_adjust(wspace=.4,bottom=.32)
    axes(aa[0],'(a)  验证准确率','准确率 / %');axes(aa[1],'(b)  输入卷积梯度','梯度二范数')
    for lr,c,m in zip(['0.01','0.001'],D,'os'):
        folders=[R/'early'/f'd20_{lr}_s{s}' for s in (17,37,73)]
        curves_=[[json.loads(t)['val_acc']*100 for t in (p/'train_log.jsonl').read_text().splitlines()] for p in folders]
        lines(aa[0],np.array(curves_).T,'峰值学习率 '+lr,c,m,x=range(1,11))
        for p in folders:
            g=json.loads((p/'grad_norms.json').read_text())
            aa[1].plot([v['epoch'] for v in g],[v['grad_norms']['stem'] for v in g],color=c,alpha=.75,marker=m,ms=4,lw=1)
    aa[0].set(xticks=[1,3,5,7,10],xlabel='训练轮次')
    aa[1].set_yscale('symlog',linthresh=1e-9);aa[1].set(xticks=[1,5,10],xlabel='梯度采样轮次')
    aa[1].set_yticks([0,1e-8,1e-5,1e-2,1e1],['0','1e-8','1e-5','1e-2','10'])
    key(fig,aa[0],2);save(fig,'10_early')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for arg in ('logs','results','out'):
        ap.add_argument('--'+arg,type=Path,default=Path('figures' if arg=='out' else arg))
    args=ap.parse_args()
    L,R,O=args.logs,args.results,args.out
    O.mkdir(parents=True,exist_ok=True)
    runs=pd.read_csv(R/'runs.csv')
    style()
    maincurves();scale();spatial();shifts();depth();gradient()
    if (R/'posthoc_artifacts.npz').is_file():
        z=np.load(R/'posthoc_artifacts.npz',allow_pickle=False)
        cases(z);explain(z)
    if (R/'early').is_dir():early()
    print('Saved report graphics to',O)

