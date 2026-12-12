"""Sector 19 guided recovery and restricted trajectory search."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, shift
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from astropy.coordinates import get_body_barycentric
from astropy import units as u

# Vector marker centers in Figure 1 of arXiv:2611.18452v1 (published heliocentric positions).
POINTS = np.array([[246.61569,34.89960,415.41968],[240.73721,36.65498,416.68921],[238.71010,37.31289,417.13995]])
EPOCHS = ['2019-12-10','2022-12-10','2023-12-21']
def model(t,wcs,observer_positions=None):
    xyz=(POINTS-[225.80003,167.89438,452.91815])*[1,-1,-1]/(60.43224/25)
    # Secant over the first two survey epochs approximates local physical velocity.
    td=Time(EPOCHS,scale='utc').tdb.jd
    e=0.409092804
    rot=np.array([[1,0,0],[0,np.cos(e),-np.sin(e)],[0,np.sin(e),np.cos(e)]])
    d=(xyz[0]+(t.jd-td[0])[:,None]*((xyz[1]-xyz[0])/(td[1]-td[0])))@rot.T
    if observer_positions is None:
        observer_positions=(get_body_barycentric('earth',t)-get_body_barycentric('sun',t)).xyz.to_value(u.au).T
    d-=np.asarray(observer_positions,dtype=float)
    ra=(np.degrees(np.arctan2(d[:,1],d[:,0]))+360)%360
    dec=np.degrees(np.arctan2(d[:,2],np.hypot(d[:,0],d[:,1])))
    return np.array(wcs.world_to_pixel_values(ra,dec))
def mad(x,axis=None):
    return 1.4826*np.nanmedian(np.abs(x-np.nanmedian(x,axis=axis,keepdims=True)),axis=axis)
def clean(f,tm):
    # Temporal subtraction excludes frames within 1.5 days to limit self-subtraction.
    # TESScut footprints can extend outside a camera edge, leaving a static
    # partial-coverage mask. Ignore those pixels in medians and normalized
    # smoothing instead of letting NaNs consume the entire frame.
    f=f-np.nanmedian(f,axis=(1,2))[:,None,None]
    out=np.array([p-np.nanmedian(f[(abs(tm-t)>=1.5)&(abs(tm-t)<=3.3)],axis=0)
                  if np.count_nonzero((abs(tm-t)>=1.5)&(abs(tm-t)<=3.3))>4 else p-np.nanmedian(f,axis=0)
                  for t,p in zip(tm,f)])
    out-=np.nanmedian(out,axis=1)[:,None,:]
    valid=np.isfinite(out)
    if valid.all():
        out-=gaussian_filter(out,(0,3,3))
    else:
        filled=np.where(valid,out,0.0)
        weight=valid.astype(float)
        smooth_weight=gaussian_filter(weight,(0,3,3))
        smooth=np.divide(gaussian_filter(filled,(0,3,3)),smooth_weight,
                         out=np.zeros_like(filled),where=smooth_weight>0)
        out=np.where(valid,out-smooth,np.nan)
    # Downweight pixels with unstable residuals and time bins with scattered light.
    temporal=mad(out,axis=0)
    noise=mad(out,axis=(1,2))
    scale=np.maximum(temporal,np.nanmedian(temporal)*.7)
    den=np.clip(noise/np.nanmedian(noise),.8,8)
    return out,scale,1/den**2
def stack(data,weight,dxdy,interp=1):
    sy,sx=data.shape[1:]
    z=np.zeros((sy,sx)); w=np.zeros_like(z)
    for i,((dx,dy),v) in enumerate(zip(dxdy.T,weight)):
        z+=v*shift(data[i],(-dy,-dx),order=interp,mode='constant',cval=0,prefilter=False)
        w+=v*shift(np.ones((sy,sx)),(-dy,-dx),order=0,mode='constant',cval=0,prefilter=False)
    return np.divide(z,w,out=np.full_like(z,np.nan),where=w>weight.sum()*.9)
def test():
    d=np.zeros((9,25,25)); x=np.arange(9)-4
    d[np.arange(9),12,12+x]=1
    a=stack(d,np.ones(9),np.array([x,x*0]))
    b=stack(d,np.ones(9),np.zeros((2,9)))
    assert a[12,12]==1 and b[12,12]<.15
    print('shift/sign test passed')
def run(path, out):
    with fits.open(path) as h:
        d=h[1].data; w=WCS(h[2].header).celestial
        use=(d['QUALITY']==0)&np.isfinite(d['TIME'])
        f=d['FLUX'][use].astype('f4'); tt=np.asarray(d['TIME'][use]-d['TIMECORR'][use],float)
        idx=np.floor((tt-tt.min())*8).astype(int)
    ng=np.unique(idx); tm=np.array([tt[idx==i].mean() for i in ng if (idx==i).sum()>=3])
    frames=np.array([f[idx==i].mean(axis=0) for i in ng if (idx==i).sum()>=3])
    track=model(Time(tm+2457000,format='jd',scale='tdb'),w)
    mid=len(tm)//2; xy=track[:,mid]; norm=track-xy[:,None]
    print('frame count',len(f),len(frames),'xy span',track.min(1),track.max(1),'mid',xy,flush=True)
    sub,scale,wt=clean(frames,tm)
    good=np.abs(sub)<20*scale
    # Local matched filter; stabilize influence of bright, variable star residuals.
    data=gaussian_filter(np.clip(sub,-8*scale,8*scale)/scale**1.25*good,(0,.8,.8))
    yy,xx=np.indices(scale.shape)
    near=(xx-xy[0])**2+(yy-xy[1])**2<=8**2
    ann=((xx-xy[0])**2+(yy-xy[1])**2>=9**2)&((xx-xy[0])**2+(yy-xy[1])**2<=20**2)
    def summary(a):
        base=np.nanmedian(a[ann]); sigma=mad(a[ann]); z=(a-base)/sigma
        if not np.isfinite(z[near]).any(): return None
        peak=np.unravel_index(np.nanargmax(np.where(near,z,np.nan)),z.shape)
        return {'z':float(z[peak]),'x':int(peak[1]),'y':int(peak[0]),'ra_dec':list(map(float,w.pixel_to_world_values(peak[1],peak[0])))}
    panels={}
    for key,df in [('Stationary',norm*0),('Forward',norm),('Reversed',-norm)]:
        panels[key]=stack(data,wt,df)
    metrics={k:summary(v) for k,v in panels.items()}
    print('guided',metrics,flush=True)
    # Inject a unit-integral Gaussian into real binned pixels, before subtraction.
    # Several reference positions sample differing levels of crowding.
    injection=[]
    for x,y in [(35,23),(42,27),(48,38),(44,52),(41,64)]:
        it=np.array([float(x),float(y)])[:,None]+norm
        psf=np.exp(-((xx[None]-it[0,:,None,None])**2+(yy[None]-it[1,:,None,None])**2)/(2*.8**2))
        psf/=psf.sum(axis=(1,2),keepdims=True)
        for total in (.8, 2., 4.8):
            synth=frames+total*psf.astype('f4')
            res,iscale,iwt=clean(synth,tm)
            inj=gaussian_filter(np.clip(res,-8*iscale,8*iscale)/iscale**1.25*(np.abs(res)<20*iscale),(0,.8,.8))
            aa=stack(inj,iwt,norm)
            ring=((xx-x)**2+(yy-y)**2>=5**2)&((xx-x)**2+(yy-y)**2<=14**2)
            delta=(aa[y,x]-panels['Forward'][y,x])/mad(panels['Forward'][ring])
            injection.append(dict(x=x,y=y,input_total_e_per_s=total,paired_local_mad_gain=float(delta)))
    print('injection gains', {f:[round(k['paired_local_mad_gain'],2) for k in injection if k['input_total_e_per_s']==f] for f in [.8,2.,4.8]},flush=True)
    # No catalog orbit optimization: test a limited family around the published-track reconstruction.
    # The resulting maximum is exploratory and is not a false-alarm probability.
    search=[]
    tau=tm-tm[mid]
    for vx in np.arange(-.20,.201,.05):
        for vy in np.arange(-.20,.201,.05):
            delta=norm+np.array([vx,vy])[:,None]*tau
            result=summary(stack(data,wt,delta))
            if result: search.append(dict(vx=float(vx),vy=float(vy),**result))
    search.sort(key=lambda x:x['z'],reverse=True)
    top=search[0]
    dv=norm+np.array([top['vx'],top['vy']])[:,None]*tau
    splits=[]
    for label,ix in [('first',np.arange(len(tm))<mid),('second',np.arange(len(tm))>=mid)]:
        a=stack(data[ix],wt[ix],dv[:,ix]); s=mad(a[ann])
        splits.append({'split':label,'fixed_pixel_score':float((a[top['y'],top['x']]-np.nanmedian(a[ann]))/s)})
    print('grid',top,'splits',splits,flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    for ax,(key,a) in zip(axs,panels.items()):
        s=mad(a[ann]); v=(a-np.nanmedian(a[ann]))/s
        ax.imshow(v,origin='lower',cmap='gray',vmin=-2,vmax=5)
        ax.add_patch(plt.Circle(xy,8,fill=False,color='tab:orange',lw=1))
        if metrics[key]: ax.plot(metrics[key]['x'],metrics[key]['y'],'+',color='deepskyblue')
        ax.set(xlim=(xy[0]-17,xy[0]+17),ylim=(xy[1]-17,xy[1]+17),title=key,xlabel='x (pixel)')
    axs[0].set_ylabel('y (pixel)')
    fig.suptitle('TESS Sector 19 | guided search in real archival data')
    fig.savefig(out/'sector19-controls.png',dpi=160)
    (out/'metrics.json').write_text(json.dumps(dict(mode='guided; not blind',frames_read=int(use.size),frames_quality=int(use.sum()),bins=len(tm),reference_xy=xy.tolist(),controls=metrics,trial_count=len(search),grid_best=top,splits=splits,injection=injection,fits_sha256=hashlib.file_digest(open(path,'rb'),'sha256').hexdigest()),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fits',nargs='?');p.add_argument('--out',type=Path,default=Path('results'));p.add_argument('--test',action='store_true');args=p.parse_args()
    if args.test: test()
    if args.fits: args.out.mkdir(exist_ok=True,parents=True);run(args.fits,args.out)
