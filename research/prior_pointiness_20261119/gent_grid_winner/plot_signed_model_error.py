import importlib.util, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE='/home/coder/project/lid-repo/paper/notes/prior_pointiness_20261119/gent_grid_winner/'
def mod(name):
    sys.argv=['x']; spec=importlib.util.spec_from_file_location(name, HERE+name+'.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
NUS=['2.5','3','5','10','30','inf']; cols=plt.cm.viridis(np.linspace(0.9,0.0,6))
tasks=['spiral','uniform','exp','crescent','gaussian4','spaghetti','sphere4']
fig,ax=plt.subplots(2,7,figsize=(28,8.5),sharex=True)
for row,(b,mn) in enumerate([('2','plot_curves_beta2'),('8','plot_curves_beta8')]):
    m=mod(mn); data=m.load()
    for j,t in enumerate(tasks):
        g=data[t]; lam=g['lam']; a=ax[row,j]
        for c,nu in zip(cols,NUS):
            e=g['nu'][nu]; T,R=e['T'],e['R']
            sd=np.nanmean(R.mean(0)-T,0)            # mean over seeds, then points: signed model - exact
            a.plot(lam,sd,color=c,lw=2,label=f'ν={nu}')
            k=int(np.round(np.median(e['kstar']))); a.plot(lam[k],sd[k],'o',color=c,mec='w',ms=8)
            if t in ('exp','crescent','gaussian4','sphere4') and b=='8':
                print(b,t,nu,' '.join('%+.2f'%sd[i] for i in [0,2,4,6,8,10,12]))
        a.axhline(0,color='k',lw=1); a.set_xscale('log'); a.set_xlim(3e-3,30)
        lo,hi=np.nanpercentile([np.nanmean(g['nu'][n]['R'].mean(0)-g['nu'][n]['T'],0)[:20] for n in NUS],[1,99])
        a.set_ylim(min(lo,-0.1)*1.15,max(hi,0.1)*1.15)
        a.set_title(f'β={b}, {t} (d={g["d"]})',fontsize=13); a.grid(alpha=.3)
        if row==1: a.set_xlabel('λ')
    ax[row,0].set_ylabel('mean (T_model − T_exact)\n>0: model overestimates',fontsize=12)
ax[0,0].legend(fontsize=10)
fig.suptitle('Signed model error of the Response: mean over 256 test points and 3 seeds of T_model(x,λ) − T_exact(x,λ). Dots: median selected λ*. λ ≤ 30 shown.',fontsize=14)
fig.tight_layout(); fig.savefig(HERE+'signed_model_error_beta2_beta8.png',dpi=100); print('saved')
