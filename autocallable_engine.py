import numpy as np

C = np.uint32(0x6D2B79F5)

def _imul(x, y):
    return ((x.astype(np.uint64) * y.astype(np.uint64)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)

def mulberry32_stream(seed, n):
    if n <= 0: return np.zeros(0)
    k = np.arange(1, n + 1, dtype=np.uint64)
    a = ((np.uint64(np.uint32(seed)) + k * np.uint64(int(C))) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    t = _imul(a ^ (a >> np.uint32(15)), np.uint32(1) | a)
    t = (t + _imul(t ^ (t >> np.uint32(7)), np.uint32(61) | t)) ^ t
    out = (t ^ (t >> np.uint32(14)))
    return out.astype(np.float64) / 4294967296.0

def normals(seed, n):
    npair = (n + 1) // 2
    U = mulberry32_stream(seed, 2 * npair)
    u = U[0::2]; v = U[1::2]
    u = np.where(u == 0, 1e-12, u)
    m = np.sqrt(-2.0 * np.log(u))
    z = np.empty(2 * npair)
    z[0::2] = m * np.cos(2 * np.pi * v)
    z[1::2] = m * np.sin(2 * np.pi * v)
    return z[:n]

# ---- SVI jump-wings -> raw SVI -> Dupire local vol ----
def jw_to_raw(atmVol, psi, p, c, curv, Tref):
    v = atmVol*atmVol; wt = v*Tref; sqw = np.sqrt(wt)
    b = (sqw/2)*(c+p)
    if b <= 1e-9 or sqw <= 0: return dict(a=wt,b=0.0,rho=0.0,m=0.0,sig=0.1,Tref=Tref)
    rho = (c-p)/(c+p)
    beta = np.clip(rho - (2*psi*sqw)/b, -0.9999, 0.9999)
    alpha = np.sign(beta if beta!=0 else 1)*np.sqrt(1/(beta*beta)-1)
    vmin = v*(1-min(0.95,max(0,curv)))
    denom = b*(-rho + np.sign(alpha if alpha!=0 else 1)*np.sqrt(1+alpha*alpha) - alpha*np.sqrt(1-rho*rho))
    m = ((v-vmin)*Tref)/denom if denom!=0 else 0.0
    sig = alpha*m
    if sig < 0: sig=-sig; m=-m
    if sig < 1e-4: sig=1e-4
    a = vmin*Tref - b*sig*np.sqrt(1-rho*rho)
    return dict(a=a,b=b,rho=rho,m=m,sig=sig,Tref=Tref)

def w_at(s, k, t):
    t = np.maximum(t,1e-6)
    core = s['a'] + s['b']*(s['rho']*(k-s['m']) + np.sqrt((k-s['m'])**2 + s['sig']**2))
    return np.maximum(1e-10,(t/s['Tref'])*core)

def local_var_slice(s, k, t):
    t = max(t,1e-6); ht=max(2e-4,0.02*t); hk=0.005
    w = w_at(s,k,t)
    tl=max(1e-6,t-ht)
    wt=(w_at(s,k,t+ht)-w_at(s,k,tl))/(t+ht-tl)
    wk=(w_at(s,k+hk,t)-w_at(s,k-hk,t))/(2*hk)
    wkk=(w_at(s,k+hk,t)-2*w+w_at(s,k-hk,t))/(hk*hk)
    denom=1-(k/w)*wk+0.25*(-0.25-1/w+(k*k)/(w*w))*wk*wk+0.5*wkk
    vv=np.where(denom!=0, wt/denom, 1e-4)
    vv=np.where(np.isfinite(vv)&(vv>0), vv, 1e-4)
    return np.minimum(vv,4.0)

def build_lv_grid(s, steps, dt, kMin=-1.8, kMax=1.2, nk=81):
    dk=(kMax-kMin)/(nk-1); ks=kMin+dk*np.arange(nk)
    grid=np.zeros((steps+1,nk))
    for st in range(1,steps+1):
        ts=(st-0.5)*dt
        grid[st]=np.sqrt(local_var_slice(s,ks,ts))
    return ks,grid

def simulate(P, keep_paths=120, keep_points=160):
    S0=P['S0']; sigma=P['sigma']; mu=P['mu']; q=P['q']; r=P['r']
    years=P['years']; freq=P['freq']; nObs=P['nObs']
    couponPA=P['couponPA']; ac=P['ac']; step=P['step']; cbStep=P.get('cbStep',0.0)
    cb=P['cb']; pb=P['pb']; btype=P['btype']; putType=P['putType']
    firstCall=P['firstCall']; nPaths=P['nPaths']; spy=P['spy']; seed=P['seed']
    notional=100.0; memoryOn=P['memoryOn']; volModel=P['volModel']
    qadj = P['qcorr']*P['fxvol'] if P['quanto'] else 0.0
    steps=years*spy; dt=years/steps; sqdt=np.sqrt(dt); rmq=r-q

    Z = normals(seed, nPaths*steps).reshape(nPaths, steps)  # path-major, matches JS draw order
    NA=min(keep_paths,nPaths)
    kp=min(keep_points,steps)
    keepSteps=np.unique(np.round(np.linspace(0,steps,kp+1)).astype(int))
    trajT=keepSteps*dt
    traj=np.empty((NA,len(keepSteps))); traj[:,0]=S0
    kept_exit=np.full(NA,len(keepSteps)-1,int); _kp_ptr=1

    localvol = (volModel=='localvol')
    if localvol:
        s_raw=jw_to_raw(sigma,P['psi'],P['pslope'],P['cslope'],P['curv'],years)
        kMin=-1.8; kMax=1.2; nk=81; dk=(kMax-kMin)/(nk-1)
        _,lvgrid=build_lv_grid(s_raw,steps,dt,kMin,kMax,nk)
        kgrid=kMin+dk*np.arange(nk)
    drift0=(mu-q-qadj*sigma-0.5*sigma*sigma)*dt; volStep0=sigma*sqdt

    obsStep=np.array([round((i*steps)/nObs) for i in range(1,nObs+1)])
    acLevel=np.array([max(0,ac-step*(i))* S0 for i in range(nObs)])
    cbLevel=np.array([max(0,cb-cbStep*(i))*S0 for i in range(nObs)])
    couponPer=(couponPA/freq)*notional; strike=S0

    S=np.full(nPaths,S0); pathMin=np.full(nPaths,S0)
    active=np.ones(nPaths,bool)         # still in product (not yet exited)
    memory=np.zeros(nPaths,int)
    coupons=np.zeros(nPaths); redemption=np.full(nPaths,notional)
    exitPeriod=np.full(nPaths,nObs,int); outcome=np.full(nPaths,1,int) # 0 auto,1 par,2 loss
    terminal=np.full(nPaths,S0); breached=np.zeros(nPaths,bool); matured=np.zeros(nPaths,bool)
    exitYear=np.full(nPaths,float(years)); pv=np.zeros(nPaths)
    obs_ptr=0
    for st in range(1,steps+1):
        z=Z[:,st-1]
        if localvol:
            ts=st*dt; k=np.log(S/S0)-rmq*ts
            sg=np.interp(k,kgrid,lvgrid[st])
            S=S*np.exp((mu-q-qadj*sg-0.5*sg*sg)*dt+sg*sqdt*z)
        else:
            S=S*np.exp(drift0+volStep0*z)
        if _kp_ptr<len(keepSteps) and st==keepSteps[_kp_ptr]:
            traj[:,_kp_ptr]=S[:NA]; _kp_ptr+=1
        pathMin=np.where(active & (S<pathMin),S,pathMin)
        if obs_ptr<nObs and st==obsStep[obs_ptr]:
            i=obs_ptr+1; isMat=(i==nObs); tYr=i/freq; lvl=S
            if not isMat:
                callCond = active & (i>=firstCall) & (lvl>=acLevel[obs_ptr])
                c=couponPer*(memory+1)
                coupons=np.where(callCond,coupons+c,coupons)
                pv=np.where(callCond,pv+(c+notional)*np.exp(-r*tYr),pv)
                memory=np.where(callCond,0,memory)
                exitPeriod=np.where(callCond,i,exitPeriod); outcome=np.where(callCond,0,outcome)
                exitYear=np.where(callCond,tYr,exitYear)
                cpnCond = active & ~callCond & (lvl>=cbLevel[obs_ptr])
                c2=couponPer*(memory+1)
                coupons=np.where(cpnCond,coupons+c2,coupons)
                pv=np.where(cpnCond,pv+c2*np.exp(-r*tYr),pv)
                memory=np.where(cpnCond,0,memory)
                missCond = active & ~callCond & ~cpnCond
                if memoryOn: memory=np.where(missCond,memory+1,memory)
                active=np.where(callCond,False,active)
            else:
                finalC=np.where(active & (lvl>=cbLevel[obs_ptr]), couponPer*(memory+1), 0.0)
                coupons=np.where(active,coupons+finalC,coupons)
                if putType=='geared':
                    m=S/S0; lossF=np.maximum(0,pb-m)/pb
                    red=notional*np.maximum(0,1-lossF); br=m<pb
                    out=np.where(lossF>0,2,1)
                else:
                    br = (S<pb*S0) if btype=='maturity' else (pathMin<pb*S0)
                    lossM=br & (S<strike)
                    red=np.where(lossM,notional*(S/S0),notional)
                    out=np.where(lossM,2,1)
                redemption=np.where(active,red,redemption)
                outcome=np.where(active,out,outcome)
                breached=np.where(active,br,breached); matured=np.where(active,True,matured)
                pv=np.where(active,pv+(finalC+red)*np.exp(-r*tYr),pv)
                exitYear=np.where(active,tYr,exitYear)
                active=np.where(active,False,active)
            obs_ptr+=1
    terminal=S
    total=coupons+redemption
    # exit index on the kept-time grid (for truncating drawn paths at exit)
    exit_idx=np.searchsorted(trajT, exitYear[:NA], side='right')-1
    exit_idx=np.clip(exit_idx,0,len(keepSteps)-1)
    obsT=np.array([(i+1)/freq for i in range(nObs)])
    return dict(pv=pv,coupons=coupons,redemption=redemption,total=total,
                outcome=outcome,exitYear=exitYear,terminal=terminal,
                breached=breached,matured=matured,pathMin=pathMin,
                traj=traj, trajT=trajT, exit_idx=exit_idx,
                acLevel=acLevel, cbLevel=cbLevel, pbLevel=pb*S0, obsT=obsT, S0=S0, steps=steps)

if __name__=='__main__':
    P=dict(S0=5250,sigma=0.22,mu=0.025,r=0.025,q=0.018,years=5,freq=4,nObs=20,
           couponPA=0.08,ac=1.00,step=0.05/(4)/1,cb=0.80,cbStep=0.05/4/1,pb=0.60,
           btype='maturity',putType='downin',firstCall=1,nPaths=5000,spy=252,seed=42,
           memoryOn=True,volModel='localvol',psi=-0.15,curv=0.30,pslope=0.55,cslope=0.45,
           quanto=False,qcorr=0,fxvol=0)
    import time; t0=time.time()
    R=simulate(P); el=time.time()-t0
    o=R['outcome']; N=len(o)
    print(f"ran {N} paths x {P['years']*P['spy']} steps in {el:.2f}s")
    print(f"autocall {100*np.mean(o==0):.1f}%  par {100*np.mean(o==1):.1f}%  loss {100*np.mean(o==2):.1f}%")
    print(f"mean PV {np.mean(R['pv']):.3f}  (par=100)  SE {np.std(R['pv'])/np.sqrt(N):.3f}")
    print(f"avg life {np.mean(R['exitYear']):.2f}y  avg coupons {np.mean(R['coupons']):.3f}  breach {100*np.mean(R['breached']):.1f}%")

def compute_greeks(P, nG_cap=4000, Ngrid=21):
    S0=P['S0']; sigma=P['sigma']; mu=P['mu']; q=P['q']; r=P['r']
    years=P['years']; freq=P['freq']; nObs=P['nObs']
    couponPA=P['couponPA']; ac=P['ac']; step=P['step']; cbStep=P.get('cbStep',0.0)
    cb=P['cb']; pb=P['pb']; btype=P['btype']; putType=P['putType']
    firstCall=P['firstCall']; memoryOn=P['memoryOn']; volModel=P['volModel']
    qadj=P['qcorr']*P['fxvol'] if P['quanto'] else 0.0
    nG=min(P['nPaths'],nG_cap); spyG=min(P['spy'],52)
    steps=years*spyG; dt=years/steps; sqdt=np.sqrt(dt); rmq=r-q
    localvol=(volModel=='localvol')
    obsStep=np.array([round((i*steps)/nObs) for i in range(1,nObs+1)])
    acLevel=np.array([max(0,ac-step*i)*S0 for i in range(nObs)])
    cbLevel=np.array([max(0,cb-cbStep*i)*S0 for i in range(nObs)])
    couponPer=(couponPA/freq)*100.0; notional=100.0; strike=S0
    kMin=-1.8;kMax=1.2;nk=81;dk=(kMax-kMin)/(nk-1);kgrid=kMin+dk*np.arange(nk)
    Z=normals(P['seed'] or 1, nG*steps).reshape(nG,steps)  # CRN reused at every grid node

    def build_ctx(sg_atm):
        if localvol:
            s_raw=jw_to_raw(sg_atm,P['psi'],P['pslope'],P['cslope'],P['curv'],years)
            _,grid=build_lv_grid(s_raw,steps,dt,kMin,kMax,nk)
            return grid
        return None
    def price(S, sg_atm, lvgrid):
        drift0=(mu-q-qadj*sg_atm-0.5*sg_atm*sg_atm)*dt; vol0=sg_atm*sqdt
        s_=np.full(nG,S); pmin=np.full(nG,S); active=np.ones(nG,bool)
        mem=np.zeros(nG,int); pv=np.zeros(nG); cpv=np.zeros(nG); optr=0
        for st in range(1,steps+1):
            z=Z[:,st-1]
            if localvol:
                ts=st*dt; k=np.log(s_/S)-rmq*ts; sg=np.interp(k,kgrid,lvgrid[st])
                s_=s_*np.exp((mu-q-qadj*sg-0.5*sg*sg)*dt+sg*sqdt*z)
            else:
                s_=s_*np.exp(drift0+vol0*z)
            pmin=np.where(active&(s_<pmin),s_,pmin)
            if optr<nObs and st==obsStep[optr]:
                i=optr+1; isMat=(i==nObs); tY=i/freq
                if not isMat:
                    call=active&(i>=firstCall)&(s_>=acLevel[optr]); c=couponPer*(mem+1)
                    df=np.exp(-r*tY)
                    pv=np.where(call,pv+(c+notional)*df,pv); cpv=np.where(call,cpv+c*df,cpv)
                    mem=np.where(call,0,mem)
                    cpn=active&~call&(s_>=cbLevel[optr]); c2=couponPer*(mem+1)
                    pv=np.where(cpn,pv+c2*df,pv); cpv=np.where(cpn,cpv+c2*df,cpv); mem=np.where(cpn,0,mem)
                    miss=active&~call&~cpn
                    if memoryOn: mem=np.where(miss,mem+1,mem)
                    active=np.where(call,False,active)
                else:
                    fc=np.where(active&(s_>=cbLevel[optr]),couponPer*(mem+1),0.0)
                    if putType=='geared':
                        m=s_/S0; red=notional*np.maximum(0,1-np.maximum(0,pb-m)/pb)
                    else:
                        br=(s_<pb*S0) if btype=='maturity' else (pmin<pb*S0)
                        red=np.where(br&(s_<strike),notional*(s_/S0),notional)
                    df=np.exp(-r*tY)
                    pv=np.where(active,pv+(fc+red)*df,pv); cpv=np.where(active,cpv+fc*df,cpv)
                    active=np.where(active,False,active)
                optr+=1
        return pv.mean(), cpv.mean()

    dv=0.005
    ctx0=build_ctx(sigma); ctxU=build_ctx(sigma+dv); ctxD=build_ctx(sigma-dv)
    lo,hi=0.5,1.5
    spots=S0*(lo+(hi-lo)*np.arange(Ngrid)/(Ngrid-1))
    PV=[];DE=[];GA=[];VE=[];DC=[]
    for S in spots:
        a_pv,_=price(S,sigma,ctx0); u_pv,u_c=price(S,sigma+dv,ctxU); d_pv,d_c=price(S,sigma-dv,ctxD)
        PV.append(a_pv); VE.append((u_pv-d_pv)/(2*dv)*0.01); DC.append((u_c-d_c)/(2*dv)*0.01)
        hb=0.005*S; su,_=price(S+hb,sigma,ctx0); sd,_=price(S-hb,sigma,ctx0)
        DE.append((su-sd)/(2*hb)); GA.append((su-2*a_pv+sd)/(hb*hb))
    idx=round(((1-lo)/(hi-lo))*(Ngrid-1))
    return dict(spots=(spots/S0*100).tolist(),pv=PV,delta=DE,gamma=GA,vega=VE,dcpn=DC,idx=idx,nG=nG)

def _greeks_smoke():
    P=dict(S0=5250,sigma=0.22,mu=0.025,r=0.025,q=0.018,years=5,freq=4,nObs=20,
           couponPA=0.08,ac=1.00,step=0.05/4,cb=0.80,cbStep=0.05/4,pb=0.60,
           btype='maturity',putType='downin',firstCall=1,nPaths=3000,spy=252,seed=42,
           memoryOn=True,volModel='localvol',psi=-0.15,curv=0.30,pslope=0.55,cslope=0.45,
           quanto=False,qcorr=0,fxvol=0)
    import time;t0=time.time();G=compute_greeks(P);el=time.time()-t0
    i=G['idx']
    print(f"greeks in {el:.2f}s  ATM(spot=100%): PV {G['pv'][i]:.2f}  delta {G['delta'][i]:.3f}  gamma {G['gamma'][i]:.4f}  vega {G['vega'][i]:.3f}")
