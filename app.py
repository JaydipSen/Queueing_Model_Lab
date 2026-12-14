import heapq, math
from collections import deque
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title='Queueing Model Lab', page_icon='⏳', layout='wide')
st.title('⏳ Queueing Model Lab')
st.caption('Analytical queueing models and discrete-event simulation for service-system design and performance evaluation.')

with st.sidebar:
    st.header('Queue configuration')
    model = st.selectbox('Queueing system', ['M/M/1','M/M/c','M/M/∞','M/M/1/K','M/M/c/K','General simulation'])
    mode = st.radio('Evaluation mode',['Analytical + simulation','Simulation only'])
    st.subheader('Arrival process')
    arrival = st.selectbox('Interarrival-time model',['Exponential (Poisson)','Deterministic','Erlang','Uniform','Truncated normal','Two-phase Poisson'])
    lam = st.number_input('Mean arrival rate λ', min_value=.0001, value=4.0, step=.25)
    ak = st.number_input('Arrival Erlang shape k',1,20,2)
    acv = st.number_input('Arrival coefficient of variation',.01,3.0,.5,.05)
    batch = st.number_input('Customers per arrival batch',1,20,1)
    if arrival == 'Two-phase Poisson':
        split = st.slider('Phase 1 duration (% horizon)',5,95,50)
        factor = st.number_input('Phase 2 rate multiplier',.05,10.0,1.5,.1)
    else: split, factor = 50, 1.5
    st.subheader('Service process')
    service = st.selectbox('Service-time model',['Exponential','Deterministic','Erlang','Uniform','Lognormal'])
    mu = st.number_input('Service rate μ per server',min_value=.0001,value=5.0,step=.25)
    sk = st.number_input('Service Erlang shape k',1,20,2)
    scv = st.number_input('Service coefficient of variation',.01,3.0,.7,.05)
    st.subheader('Servers and capacity')
    if model == 'M/M/∞':
        c=0; st.info('Infinite servers: every arrival starts service immediately; a waiting-room limit is not applicable.')
    else:
        c0 = 1 if model in ['M/M/1','M/M/1/K'] else 3
        c = st.number_input('Number of servers c',1,100,c0)
    if model == 'M/M/∞':
        K=None; qcap=None
    elif model in ['M/M/1/K','M/M/c/K']:
        K=st.number_input('Total system capacity K (in service + queue)',min_value=max(1,int(c)),max_value=10000,value=max(10,int(c)+5))
        qcap=int(K)-int(c)
    else:
        capmode=st.selectbox('Waiting-room capacity',['Unlimited','Finite waiting room'])
        if capmode=='Finite waiting room':
            qcap=st.number_input('Maximum waiting customers',0,10000,10); K=int(c)+int(qcap) if c else None
        else: qcap=None; K=None
    st.subheader('Simulation controls')
    horizon=st.number_input('Simulation horizon',10.0,1000000.0,5000.0,100.0)
    warm=st.number_input('Warm-up period',0.0,float(horizon)*.9,min(500.0,float(horizon)*.1),50.0)
    seed=st.number_input('Random seed',0,2147483647,42)
    patience_on=st.checkbox('Enable customer abandonment / reneging')
    patience_mean=st.number_input('Mean patience',.001,100000.0,3.0,.5,disabled=not patience_on)
    patience_kind=st.selectbox('Patience distribution',['Exponential','Deterministic','Uniform'],disabled=not patience_on)
    run=st.button('Run queueing experiment',type='primary',use_container_width=True)


def interarrival(rng, kind, rate, shape, cv, t, horizon, split, factor):
    mean=1/rate
    if kind=='Exponential (Poisson)': return rng.exponential(mean)
    if kind=='Deterministic': return mean
    if kind=='Erlang': return rng.gamma(shape,mean/shape)
    if kind=='Uniform':
        half=math.sqrt(3)*mean*min(cv,.99); return max(1e-8,rng.uniform(max(1e-8,mean-half),mean+half))
    if kind=='Truncated normal': return max(1e-7,rng.normal(mean,cv*mean))
    rate2=rate if t < horizon*split/100 else rate*factor
    return rng.exponential(1/rate2)

def service_time(rng,kind,rate,shape,cv):
    mean=1/rate
    if kind=='Exponential': return rng.exponential(mean)
    if kind=='Deterministic': return mean
    if kind=='Erlang': return rng.gamma(shape,mean/shape)
    if kind=='Uniform':
        half=math.sqrt(3)*mean*min(cv,.99); return max(1e-8,rng.uniform(max(1e-8,mean-half),mean+half))
    sig2=math.log(1+cv*cv); return rng.lognormal(math.log(mean)-sig2/2,math.sqrt(sig2))

def patience_time(rng,kind,mean):
    return rng.exponential(mean) if kind=='Exponential' else (mean if kind=='Deterministic' else rng.uniform(0,2*mean))

def simulate(cfg):
    rng=np.random.default_rng(cfg['seed']); events=[]; seq=0; q=deque(); records={}; busy=0; cid=0
    arrivals=[]; completed=[]; blocked=[]; abandoned=[]; last=0.; aq=an=ab=0.; qnon=fulltime=0.; maxq=maxn=0
    servers=10**9 if cfg['infinite'] else cfg['c']; cap=cfg['K']; T=cfg['horizon']; warm=cfg['warm']
    def push(t,priority,typ,ident):
        nonlocal seq
        seq+=1; heapq.heappush(events,(t,priority,seq,typ,ident))
    def update(t):
        nonlocal last,aq,an,ab,qnon,fulltime
        dt=max(0,t-max(last,warm)); nq=len(q); nn=nq+busy
        aq+=nq*dt; an+=nn*dt; ab+=busy*dt
        if nq: qnon+=dt
        if cap is not None and nn>=cap: fulltime+=dt
        last=t
    first=interarrival(rng,cfg['arrival'],cfg['lam'],cfg['ak'],cfg['acv'],0,T,cfg['split'],cfg['factor'])
    if first<=T: push(first,1,'arrival',0)
    while events:
        t,_,_,typ,ident=heapq.heappop(events)
        if t>T: break
        update(t)
        if typ=='arrival':
            gap=interarrival(rng,cfg['arrival'],cfg['lam'],cfg['ak'],cfg['acv'],t,T,cfg['split'],cfg['factor'])
            if t+max(gap,1e-8)<=T: push(t+max(gap,1e-8),1,'arrival',0)
            for _ in range(cfg['batch']):
                cid+=1; r={'id':cid,'arrival':t,'start':None,'departure':None,'status':'arrived'}; records[cid]=r; arrivals.append(r)
                if cap is not None and busy+len(q)>=cap:
                    r['status']='blocked'; blocked.append(r); continue
                if busy<servers:
                    busy+=1; r['start']=t; r['status']='service'; push(t+service_time(rng,cfg['service'],cfg['mu'],cfg['sk'],cfg['scv']),0,'departure',cid)
                else:
                    q.append(cid); r['status']='waiting'
                    if cfg['patience_on']: push(t+patience_time(rng,cfg['patience_kind'],cfg['patience_mean']),0,'abandon',cid)
                maxq=max(maxq,len(q)); maxn=max(maxn,busy+len(q))
        elif typ=='departure':
            r=records[ident]
            if r['status']!='service': continue
            r['departure']=t; r['status']='completed'; completed.append(r); busy-=1
            while q:
                nxt=q.popleft(); nr=records[nxt]
                if nr['status']!='waiting': continue
                nr['start']=t; nr['status']='service'; busy+=1
                push(t+service_time(rng,cfg['service'],cfg['mu'],cfg['sk'],cfg['scv']),0,'departure',nxt); break
        elif typ=='abandon':
            r=records[ident]
            if r['status']=='waiting': r['status']='abandoned'; r['abandon_time']=t; abandoned.append(r)
    update(T); obs=max(1e-9,T-warm)
    oa=[r for r in arrivals if r['arrival']>=warm]; oc=[r for r in completed if r['arrival']>=warm and r['departure']<=T]
    ob=[r for r in blocked if r['arrival']>=warm]; od=[r for r in abandoned if r['arrival']>=warm]
    waits=[r['start']-r['arrival'] for r in oc]; soj=[r['departure']-r['arrival'] for r in oc]; serv=[r['departure']-r['start'] for r in oc]
    avg=lambda x: float(np.mean(x)) if x else float('nan')
    pct=lambda x,p: float(np.percentile(x,p)) if x else float('nan')
    return {'arrivals':len(oa),'admitted':len(oa)-len(ob),'completed':len(oc),'blocked':len(ob),'abandoned':len(od),
      'blocking':len(ob)/len(oa) if oa else float('nan'),'abandon_prob':len(od)/max(1,len(oa)-len(ob)),
      'throughput':len(oc)/obs,'effective_rate':(len(oa)-len(ob))/obs,'Lq':aq/obs,'L':an/obs,'Wq':avg(waits),'W':avg(soj),'service':avg(serv),
      'wait_p50':pct(waits,50),'wait_p90':pct(waits,90),'wait_p95':pct(waits,95),'wait_p99':pct(waits,99),
      'soj_p50':pct(soj,50),'soj_p90':pct(soj,90),'soj_p95':pct(soj,95),'soj_p99':pct(soj,99),
      'util':(ab/obs/cfg['c']) if cfg['c'] else float('nan'),'busy':ab/obs,'maxq':maxq,'maxn':maxn,
      'qnon':qnon/obs,'fulltime':fulltime/obs if cap is not None else float('nan'),'waits':waits,'sojourns':soj}

def analytic_mm(lam,mu,c,K=None,infinite=False):
    if infinite:
        a=lam/mu
        return {'P0':math.exp(-a),'L':a,'Lq':0.,'W':1/mu,'Wq':0.,'util':float('nan'),'block':0.,'throughput':lam,'probs':None}
    maxn=int(K) if K is not None else max(1000,int(c+30*lam/mu+100))
    logs=[0.]
    for n in range(1,maxn+1): logs.append(logs[-1]+math.log(lam)-math.log(min(n,c)*mu))
    w=np.exp(np.array(logs)-max(logs)); p=w/w.sum(); states=np.arange(len(p)); L=float(states@p); Lq=float(np.maximum(states-c,0)@p)
    block=float(p[-1]) if K is not None else 0.; le=lam*(1-block)
    return {'P0':float(p[0]),'L':L,'Lq':Lq,'W':L/le if le else float('nan'),'Wq':Lq/le if le else float('nan'),
      'util':(L-Lq)/c,'block':block,'throughput':le,'probs':p,'states':states}

if run:
    if warm>=horizon: st.error('Warm-up must be shorter than the horizon.'); st.stop()
    if model in ['M/M/1','M/M/1/K']: c=1
    inf=(model=='M/M/∞')
    if model in ['M/M/1','M/M/c','M/M/∞','M/M/1/K','M/M/c/K'] and model!='M/M/∞' and model.endswith('/K'):
        cap=int(K)
    elif model in ['M/M/1/K','M/M/c/K']: cap=int(K)
    else: cap=int(c)+int(qcap) if qcap is not None and not inf else None
    cfg={'seed':int(seed),'arrival':arrival,'lam':float(lam),'ak':int(ak),'acv':float(acv),'batch':int(batch),'split':split,'factor':float(factor),
         'service':service,'mu':float(mu),'sk':int(sk),'scv':float(scv),'c':int(c),'infinite':inf,'K':cap,'horizon':float(horizon),'warm':float(warm),
         'patience_on':patience_on,'patience_mean':float(patience_mean),'patience_kind':patience_kind}
    with st.spinner('Simulating events...'): sim=simulate(cfg)
    is_classical=(arrival=='Exponential (Poisson)' and service=='Exponential' and batch==1 and not patience_on)
    ana=None
    if mode=='Analytical + simulation' and is_classical and model in ['M/M/1','M/M/c','M/M/∞','M/M/1/K','M/M/c/K']:
        ana=analytic_mm(float(lam),float(mu),int(c),cap if model.endswith('/K') else None,inf)
    st.session_state['result']={'sim':sim,'ana':ana,'cfg':cfg,'model':model}

if 'result' not in st.session_state:
    st.info('Choose a queue structure and input assumptions in the sidebar, then run an experiment.'); st.stop()
r=st.session_state['result']; s=r['sim']; a=r['ana']; cfg=r['cfg']
st.subheader('Experiment results — '+r['model'])
if a is not None: st.success('Classical M/M assumptions detected; analytical steady-state estimates are included.')
else: st.info('Analytical results are shown only for Poisson arrivals, exponential service, one-at-a-time arrivals, and supported classical queue structures.')
kpis=[('Throughput',f"{s['throughput']:.3f}"),('Average queue Lq',f"{s['Lq']:.3f}"),('Average wait Wq',f"{s['Wq']:.3f}" if math.isfinite(s['Wq']) else 'n/a'),('Utilization',f"{s['util']:.1%}" if math.isfinite(s['util']) else 'n/a'),('Blocking',f"{s['blocking']:.2%}" if math.isfinite(s['blocking']) else 'n/a'),('System size L',f"{s['L']:.3f}")]
cols=st.columns(6)
for col,(label,value) in zip(cols,kpis): col.metric(label,value)
rows=[('Offered arrivals',s['arrivals'],'customers'),('Admitted arrivals',s['admitted'],'customers'),('Completed',s['completed'],'customers'),('Blocked',s['blocked'],'customers'),('Abandoned',s['abandoned'],'customers'),('Blocking probability',s['blocking'],'proportion'),('Abandonment probability',s['abandon_prob'],'proportion'),('Throughput',s['throughput'],'customers/time'),('Effective arrival rate',s['effective_rate'],'customers/time'),('Average queue length Lq',s['Lq'],'customers'),('Average system size L',s['L'],'customers'),('Average waiting time Wq',s['Wq'],'time'),('Average service time',s['service'],'time'),('Average time in system W',s['W'],'time'),('Waiting time P50/P90/P95/P99',f"{s['wait_p50']:.3g} / {s['wait_p90']:.3g} / {s['wait_p95']:.3g} / {s['wait_p99']:.3g}",'time'),('Sojourn time P50/P90/P95/P99',f"{s['soj_p50']:.3g} / {s['soj_p90']:.3g} / {s['soj_p95']:.3g} / {s['soj_p99']:.3g}",'time'),('Server utilization',s['util'],'proportion'),('Average busy servers',s['busy'],'servers'),('Maximum queue length',s['maxq'],'customers'),('Maximum system size',s['maxn'],'customers'),('Fraction of time queue nonempty',s['qnon'],'proportion'),('Fraction of time at capacity',s['fulltime'],'proportion')]
if a is not None:
    rows += [('Analytical P0',a['P0'],'probability'),('Analytical Lq',a['Lq'],'customers'),('Analytical L',a['L'],'customers'),('Analytical Wq',a['Wq'],'time'),('Analytical W',a['W'],'time'),('Analytical utilization',a['util'],'proportion'),('Analytical blocking probability',a['block'],'proportion'),('Analytical throughput',a['throughput'],'customers/time')]
metrics=pd.DataFrame(rows,columns=['Metric','Value','Unit'])
left,right=st.columns([1.2,1])
with left:
    st.markdown('#### Detailed performance metrics'); st.dataframe(metrics,use_container_width=True,hide_index=True)
    st.download_button('Download metrics CSV',metrics.to_csv(index=False).encode(), 'queueing_metrics.csv','text/csv')
with right:
    st.markdown('#### Customer-flow outcomes')
    flow=pd.DataFrame({'Outcome':['Completed','Blocked','Abandoned','Admitted, unfinished at horizon'],'Customers':[s['completed'],s['blocked'],s['abandoned'],max(0,s['admitted']-s['completed']-s['abandoned'])]})
    fig,ax=plt.subplots(); ax.bar(flow.Outcome,flow.Customers); ax.tick_params(axis='x',rotation=25); ax.set_ylabel('Customers'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.dataframe(flow,use_container_width=True,hide_index=True)
st.markdown('#### Customer experience distributions')
x,y=st.columns(2)
with x:
    fig,ax=plt.subplots(); ax.hist(s['waits'],bins=30); ax.set_title('Waiting-time distribution'); ax.set_xlabel('Time'); st.pyplot(fig); plt.close(fig)
with y:
    fig,ax=plt.subplots(); ax.hist(s['sojourns'],bins=30); ax.set_title('Time-in-system distribution'); ax.set_xlabel('Time'); st.pyplot(fig); plt.close(fig)
if a is not None and a['probs'] is not None:
    st.markdown('#### Analytical steady-state probabilities')
    states=pd.DataFrame({'Customers in system':a['states'],'Steady-state probability':a['probs']})
    st.line_chart(states.set_index('Customers in system'))
    st.download_button('Download state probabilities CSV',states.to_csv(index=False).encode(),'state_probabilities.csv','text/csv')
with st.expander('Model assumptions and interpretation'):
    st.markdown('''**Notation:** λ is the arrival rate, μ is the service rate per server, c is the number of servers, and K is total system capacity (waiting + in service).

- **M/M/1:** one server; stable unlimited-queue operation requires λ < μ.
- **M/M/c:** c parallel servers; stable unlimited-queue operation requires λ < cμ.
- **M/M/∞:** every arrival starts service immediately; expected occupancy is λ/μ.
- **M/M/1/K and M/M/c/K:** an arrival finding K customers in the system is blocked; the waiting-room capacity is K − c.
- **General simulation:** supports non-exponential arrivals and services, batch arrivals, finite capacity, and optional reneging.

Birth-death probabilities use state-dependent departure rates min(n,c)μ. Little's Law is L = λ_eff W and Lq = λ_eff Wq under steady-state conditions. Simulation estimates vary with run length, warm-up, and random seed. Use replications and sensitivity analysis for robust conclusions.''')
    st.warning('Educational and exploratory tool; validate assumptions and calibrate against operational data before using results for real staffing or capacity decisions.')
st.markdown('#### Experiment configuration'); st.dataframe(pd.DataFrame([{'Parameter':k,'Value':str(v)} for k,v in cfg.items()]),use_container_width=True,hide_index=True)
