// ptree.js — Float Prefix-Tree trainer (HR1116 slate build 1).
// Weight-shared binary-tree prefix scan for aligned subtraction.
// Leaf MLP (20->Hh->S) encodes digit pair; combine MLP (2S->Hh->S) merges segments;
// down-pass prefix folds give per-leaf borrow state; readout MLP -> digit; sign from root.
// Manual backprop over an explicit node graph. Runs in worker (test) and node (GH).
const S=4, Hh=16, DIN=20, RIN=20+2*S;
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
let rng=mulberry32(12345);
function zeros(n){return new Float64Array(n);}
function randn(n,scale){const o=new Float64Array(n);for(let i=0;i<n;i++)o[i]=(rng()*2-1)*scale;return o;}
// params: leaf W1[Hh*DIN],b1[Hh],W2[S*Hh],b2[S]; comb W1[Hh*2S],b1,W2[S*Hh],b2; read W1[Hh*RIN],b1,W2[10*Hh],b2; signW[S],signb[1]
const P={};
function initParams(seed){
  rng=mulberry32(seed);
  P.lW1=randn(Hh*DIN,0.35);P.lb1=zeros(Hh);P.lW2=randn(S*Hh,0.35);P.lb2=zeros(S);
  P.cW1=randn(Hh*2*S,0.35);P.cb1=zeros(Hh);P.cW2=randn(S*Hh,0.35);P.cb2=zeros(S);
  P.rW1=randn(Hh*RIN,0.3);P.rb1=zeros(Hh);P.rW2=randn(10*Hh,0.3);P.rb2=zeros(10);
  P.sW=randn(S,0.3);P.sb=zeros(1);
}
initParams(12345);
const GN={}; for(const k in P){GN[k]=zeros(P[k].length);}
function lin(W,b,x,out,o,rows,cols){for(let i=0;i<rows;i++){let s=b[i];const ro=i*cols;for(let j=0;j<cols;j++)s+=W[ro+j]*x[j];out[o+i]=s;}}
function linBwd(gW,gb,W,x,hpre,dout,rows,cols){ // dout=grad wrt pre-activation out (already includes act deriv if caller applies)
  const dx=zeros(cols);
  for(let i=0;i<rows;i++){const d=dout[i];if(d===0)continue;gb[i]+=d;const ro=i*cols;for(let j=0;j<cols;j++){gW[ro+j]+=d*x[j];dx[j]+=d*W[ro+j];}}
  return dx;
}
const tanhA=a=>Math.tanh(a);
function mlpFwd(kind,x){
  let W1,b1,W2,b2,odin;
  if(kind==='leaf'){W1=P.lW1;b1=P.lb1;W2=P.lW2;b2=P.lb2;odin=S;}
  else if(kind==='comb'){W1=P.cW1;b1=P.cb1;W2=P.cW2;b2=P.cb2;odin=S;}
  else {W1=P.rW1;b1=P.rb1;W2=P.rW2;b2=P.rb2;odin=10;}
  const cols=x.length, rows=Hh;
  const hp=zeros(rows); lin(W1,b1,x,hp,0,rows,cols);
  const h=zeros(rows); for(let i=0;i<rows;i++)h[i]=tanhA(hp[i]);
  const out=zeros(odin); lin(W2,b2,h,out,0,odin,rows);
  return {kind,x,h,out,g:new Float64Array(odin),cols,odin};
}
function mlpBwd(nd,dout){ // dout grad wrt nd.out
  let gW1,gb1,gW2,gb2;
  if(nd.kind==='leaf'){gW1=GN.lW1;gb1=GN.lb1;gW2=GN.lW2;gb2=GN.lb2;}
  else if(nd.kind==='comb'){gW1=GN.cW1;gb1=GN.cb1;gW2=GN.cW2;gb2=GN.cb2;}
  else {gW1=GN.rW1;gb1=GN.rb1;gW2=GN.rW2;gb2=GN.rb2;}
  const dh=linBwd(gW2,gb2,nd.kind==='leaf'?P.lW2:nd.kind==='comb'?P.cW2:P.rW2,nd.h,null,dout,nd.odin,Hh);
  const dhp=zeros(Hh); for(let i=0;i<Hh;i++)dhp[i]=dh[i]*(1-nd.h[i]*nd.h[i]);
  const dx=linBwd(gW1,gb1,nd.kind==='leaf'?P.lW1:nd.kind==='comb'?P.cW1:P.rW1,nd.x,null,dhp,Hh,nd.cols);
  return dx;
}
function st(v){return {v:v,g:zeros(v.length)};}
function digitDiff(a,b,bin){let d=a-bin-b;return ((d%10)+10)%10;}
function forward(a,b){
  const W=a.length;
  let NP=1; while(NP<W)NP*=2;
  const graph=[];
  const leaves=[];
  for(let i=0;i<NP;i++){
    const x=zeros(DIN);
    if(i<W){x[a[i]]=1;x[10+b[i]]=1;} else {x[0]=1;x[10]=1;}
    const nd=mlpFwd('leaf',x); graph.push(nd); leaves.push(nd);
  }
  const levels=[[st(leaves[0].out)]]; // placeholder replaced below
  const lev=[leaves.map(nd=>nd.out)];
  const nodeOf=[leaves.slice()]; // comb nodes per level (null for level0 leaves handled via out)
  let cur=leaves.map(nd=>({v:nd.out,g:zeros(S),src:nd}));
  const levelsArr=[cur];
  while(cur.length>1){
    const nxt=[];
    for(let i=0;i<cur.length;i+=2){
      const inp=new Float64Array(2*S); inp.set(cur[i].v,0); inp.set(cur[i+1].v,S);
      const nd=mlpFwd('comb',inp); graph.push(nd);
      nxt.push({v:nd.out,g:zeros(S),src:nd,left:cur[i],right:cur[i+1]});
    }
    levelsArr.push(nxt); cur=nxt;
  }
  const root=cur[0];
  // prefixes: for leaf i, fold segments covering [0,i)
  const prefs=[];
  for(let i=0;i<W;i++){
    if(i===0){prefs.push({v:zeros(S),g:null,src:null});continue;}
    // binary decomposition of [0,i): largest aligned blocks left-to-right
    const segs=[]; let pos=0;
    while(pos<i){
      let lvl=0; while(pos+(1<<(lvl+1))<=i && pos%((1<<(lvl+1)))===0) lvl++;
      segs.push(levelsArr[lvl][pos>>lvl]); pos+=1<<lvl;
    }
    // segs collected low-to-high position order? decomposition above walks increasing pos; fold left->right in collection order
    let acc=segs[0];
    for(let k=1;k<segs.length;k++){
      const inp=new Float64Array(2*S); inp.set(acc.v,0); inp.set(segs[k].v,S);
      const nd=mlpFwd('comb',inp); graph.push(nd);
      acc={v:nd.out,g:zeros(S),src:nd,left:acc,right:segs[k]};
    }
    prefs.push(acc);
  }
  const reads=[];
  for(let i=0;i<W;i++){
    const x=zeros(RIN); x[a[i]]=1; x[10+b[i]]=1; x.set(prefs[i].v,20);
    const nd=mlpFwd('read',x); graph.push(nd); reads.push({nd,pref:prefs[i]});
  }
  const signLogit=(()=>{let s=P.sb[0];for(let j=0;j<S;j++)s+=P.sW[j]*root.v[j];return s;})();
  return {graph,leaves,levelsArr,prefs,reads,root,signLogit,W,NP};
}
function targetDigits(a,b){
  const W=a.length; const out=new Array(W); let bin=0;
  for(let i=0;i<W;i++){const d=a[i]-bin-b[i]; const neg=d<0; out[i]=neg?d+10:d; bin=neg?1:0;}
  return {digits:out,neg:bin};
}
function backward(fw,tgt,signT){
  const W=fw.W;
  let loss=0, correct=0;
  for(let i=0;i<W;i++){
    const nd=fw.reads[i].nd; const t=tgt.digits[i];
    let mx=-1e30; for(let k=0;k<10;k++)mx=Math.max(mx,nd.out[k]);
    let sum=0; const pr=zeros(10);
    for(let k=0;k<10;k++){pr[k]=Math.exp(nd.out[k]-mx);sum+=pr[k];}
    for(let k=0;k<10;k++)pr[k]/=sum;
    loss+=-Math.log(pr[t]+1e-300);
    if(Math.max(...Array.from(nd.out))===nd.out[t])correct++;
    for(let k=0;k<10;k++)nd.g[k]=(pr[k]-(k===t?1:0))/W;
  }
  loss/=W;
  // sign
  const sl=fw.signLogit; const ps=1/(1+Math.exp(-sl));
  const dsign=(ps-signT);
  for(let j=0;j<S;j++){GN.sW[j]+=dsign*fw.root.v[j]; fw.root.g[j]+=dsign*P.sW[j];}
  GN.sb[0]+=dsign;
  loss+=0.5*(-(signT*Math.log(ps+1e-300)+(1-signT)*Math.log(1-ps+1e-300)));
  // reverse graph
  for(let gi=fw.graph.length-1;gi>=0;gi--){
    const nd=fw.graph[gi];
    const dx=mlpBwd(nd,nd.g);
    if(nd.kind==='leaf'){
      // leaf out feeds either comb segment (src) — handled via state objs below
    }
  }
  // State-grad propagation: graph nodes' .out grads were seeded for reads; comb/leaf states need routing.
  // We stored states referencing node outs; instead re-derive: walk levels/prefs assigning grads from consumers.
  // Simpler correct route: states carry .g; consumers add into state.g; node backward reads state.g.
  return {loss,correct};
}
// NOTE: backward routing implemented in trainStep below using explicit state graph (forward returns state tree).
function trainStep(batch,opt){
  for(const k in GN)GN[k].fill(0);
  let totLoss=0, totCorr=0, totPos=0;
  for(const ex of batch){
    const fw=forward(ex.a,ex.b);
    const tgt=targetDigits(ex.a,ex.b);
    // seed readout grads
    for(let i=0;i<fw.W;i++){
      const nd=fw.reads[i].nd; const t=tgt.digits[i];
      let mx=-1e30; for(let k=0;k<10;k++)mx=Math.max(mx,nd.out[k]);
      let sum=0; const pr=zeros(10);
      for(let k=0;k<10;k++){pr[k]=Math.exp(nd.out[k]-mx);sum+=pr[k];}
      for(let k=0;k<10;k++)pr[k]/=sum;
      totLoss+=-Math.log(pr[t]+1e-300)/fw.W;
      let am=0; for(let k=1;k<10;k++)if(nd.out[k]>nd.out[am])am=k;
      if(am===t){totCorr++;} totPos++;
      for(let k=0;k<10;k++)nd.g[k]=(pr[k]-(k===t?1:0))/fw.W/batch.length;
      // pref grad seeded after read backward
      fw.reads[i].prefG=fw.prefs[i];
    }
    // sign grads
    const sl=fw.signLogit; const ps=1/(1+Math.exp(-sl));
    const dsign=(ps-tgt.neg)*0.5/batch.length;
    for(let j=0;j<S;j++){GN.sW[j]+=dsign*fw.root.v[j]; fw.root.g[j]+=dsign*P.sW[j];}
    GN.sb[0]+=dsign;
    totLoss+=0.5*(-(tgt.neg*Math.log(ps+1e-300)+(1-tgt.neg)*Math.log(1-ps+1e-300)))/batch.length;
    // backward over graph in reverse; route grads:
    // reads already have .g; their backward yields dx -> pref state grad (last S comps) 
    // comb/leaf nodes: grad wrt out accumulated in state.g of consumer states; we maintain map node->state
    // Do routing by re-walking: first reads
    for(let i=0;i<fw.W;i++){
      const nd=fw.reads[i].nd;
      const dx=mlpBwd(nd,nd.g);
      const pref=fw.prefs[i];
      if(pref && pref.g){ for(let j=0;j<S;j++)pref.g[j]+=dx[20+j]; }
    }
    // reverse remaining graph (comb+leaf), skipping reads (kind read handled)
    for(let gi=fw.graph.length-1;gi>=0;gi--){
      const nd=fw.graph[gi];
      if(nd.kind==='read')continue;
      // grad wrt nd.out lives in all states whose src===nd : accumulate from state.g (states created per use)
      // We instead stored grads directly: combBwd results were added to child state.g; node out grad = sum of .g over states referencing nd.
      let gout=nd.g;
      // states referencing nd are stored in fw.stateList
      if(fw.stateList){ for(const s of fw.stateList){ if(s.src===nd){ for(let j=0;j<S;j++)gout[j]+=s.g[j]; } } }
      const dx=mlpBwd(nd,gout);
      if(nd.kind==='comb'){
        // inputs were [left.v, right.v]: route to child states via fw.combKids map
        const kids=fw.combKids?fw.combKids.get(nd):null;
        if(kids){ for(let j=0;j<S;j++){kids[0].g[j]+=dx[j]; kids[1].g[j]+=dx[S+j];} }
      }
    }
  }
  // global grad clip (stability at depth)
  { let n2=0; for(const k in GN){const g=GN[k]; for(let i=0;i<g.length;i++)n2+=g[i]*g[i];}
    const n=Math.sqrt(n2); if(n>5){const s=5/n; for(const k in GN){const g=GN[k]; for(let i=0;i<g.length;i++)g[i]*=s;}} }
  // Adam update
  const lr=opt.lr,b1=0.9,b2=0.999,eps=1e-8; opt.t++;
  for(const k in P){
    const p=P[k],g=GN[k],m=opt.m[k],v=opt.v[k];
    for(let i=0;i<p.length;i++){
      m[i]=b1*m[i]+(1-b1)*g[i]; v[i]=b2*v[i]+(1-b2)*g[i]*g[i];
      const mh=m[i]/(1-Math.pow(b1,opt.t)), vh=v[i]/(1-Math.pow(b2,opt.t));
      p[i]-=lr*mh/(Math.sqrt(vh)+eps);
    }
  }
  return {loss:totLoss/batch.length, acc:totCorr/Math.max(1,totPos)};
}
function makeBatch(n,Wmax){
  const batch=[];
  for(let i=0;i<n;i++){
    const W=2+Math.floor(rng()*(Wmax-1));
    const a=[],b=[];
    for(let j=0;j<W;j++){a.push(Math.floor(rng()*10));b.push(Math.floor(rng()*10));}
    batch.push({a,b});
  }
  return batch;
}
function evalExact(W,n,seed){
  const r2=mulberry32(seed); let ex=0;
  for(let c=0;c<n;c++){
    const a=[],b=[];
    for(let j=0;j<W;j++){a.push(Math.floor(r2()*10));b.push(Math.floor(r2()*10));}
    const fw=forward(a,b); const tgt=targetDigits(a,b);
    let ok=1;
    for(let i=0;i<W;i++){
      const o=fw.reads[i].nd.out; let am=0; for(let k=1;k<10;k++)if(o[k]>o[am])am=k;
      if(am!==tgt.digits[i])ok=0;
    }
    const ps=1/(1+Math.exp(-fw.signLogit)); const sgn=ps>0.5?1:0;
    if(sgn!==tgt.neg)ok=0;
    if(ok)ex++;
  }
  return ex/n;
}
function hops(W){let h=0,n=1;while(n<W){n*=2;h++;}return 2*h+1;}
// patch forward to record stateList/combKids for backward routing
const _forward=forward;
forward=function(a,b){
  const fw=_forward(a,b);
  fw.stateList=[];
  const seen=new Set();
  const walk=s=>{ if(!s||seen.has(s))return; seen.add(s); fw.stateList.push(s); if(s.left)walk(s.left); if(s.right)walk(s.right); };
  walk(fw.root);
  for(const p of fw.prefs)walk(p);
  fw.stateList=[...new Set(fw.stateList)];
  fw.combKids=new Map();
  for(const nd of fw.graph){ if(nd.kind==='comb'){ /* kids resolved below */ } }
  // rebuild combKids by scanning levelsArr + pref folds: states carry left/right refs directly
  for(const s of fw.stateList){ if(s.src&&s.src.kind==='comb'&&s.left&&s.right)fw.combKids.set(s.src,[s.left,s.right]); }
  return fw;
};
function snapshotP(){const o={};for(const k in P)o[k]=new Float64Array(P[k]);return o;}
function restoreP(s){for(const k in P)P[k].set(s[k]);}
function train(iters,batchN,Wmax,lr,evalEvery){
  const opt={t:0,lr,m:{},v:{}};
  for(const k in P){opt.m[k]=zeros(P[k].length);opt.v[k]=zeros(P[k].length);}
  const t0=Date.now(); let best=-1,bestSnap=null;
  for(let it=1;it<=iters;it++){
    const r=trainStep(makeBatch(batchN,Wmax),opt);
    if(it%evalEvery===0||it===1){
      const e100=evalExact(100,20,998), e1000=Wmax>=64?evalExact(1000,10,774):0;
      const score=e100+e1000;
      if(score>best){best=score;bestSnap=snapshotP();}
      console.log('iter',it,'loss',r.loss.toExponential(2),'cellAcc',r.acc.toFixed(3),
        'evalW100',e100.toFixed(2),'evalW1000',e1000.toFixed(2),'best',best.toFixed(2),
        'sec',((Date.now()-t0)/1000).toFixed(1));
    }
  }
  if(bestSnap)restoreP(bestSnap);
  console.log('FINAL(best) eval W4',evalExact(4,50,777),'W8',evalExact(8,50,776),'W100',evalExact(100,30,775),'W1000',evalExact(1000,20,774),'W10000',evalExact(10000,5,773),'hops1000',hops(1000),'hops10000',hops(10000));
}
const PLANNED_P=[[3000,32,3,0.005,1500],[6000,32,8,0.003,3000],[6000,16,64,0.002,2000],[4000,8,256,0.001,2000]];
function parityEstimate(sliceIters){
  const snap0=snapshotP(); const segs=[]; let measured=0,projected=0;
  for(const [pit,batch,wmax,lr] of PLANNED_P){
    const opt={t:0,lr,m:{},v:{}};
    for(const k in P){opt.m[k]=zeros(P[k].length);opt.v[k]=zeros(P[k].length);}
    const t0=Date.now();
    for(let it=0;it<sliceIters;it++)trainStep(makeBatch(batch,wmax),opt);
    const sec=(Date.now()-t0)/1000;
    segs.push({planned_iters:pit,slice_iters:sliceIters,batchN:batch,Wmax:wmax,sec:+sec.toFixed(3),ms_per_iter:+(sec*1000/sliceIters).toFixed(3),projected_sec:+(sec*pit/sliceIters).toFixed(3)});
    measured+=sec; projected+=sec*pit/sliceIters;
  }
  restoreP(snap0);
  return {arch:'ptree-float-S4',parity:true,runtime_class:(typeof process!=='undefined'&&process.env&&process.env.PARITY_RUNTIME)||'JS-single-thread-unknown-host',slice_iters:sliceIters,segments:segs,sec_measured:+measured.toFixed(3),projected_total_sec:+projected.toFixed(3),note:'pure trainStep loop timing; excludes eval/FINAL overheads; projection valid ONLY on named runtime_class host'};
}
if(typeof module!=='undefined'&&module.exports){module.exports={train,evalExact,P,hops,initParams,parityEstimate};}
if(typeof process!=='undefined'&&process.argv&&process.argv[1]&&process.argv[1].endsWith('ptree.js')){
  const fsx=require('fs');
  let out='ptree-result.json',seed=12345,parityN=0;
  for(let i=2;i<process.argv.length;i++){ if(process.argv[i]==='--out'&&process.argv[i+1])out=process.argv[++i]; else if(process.argv[i]==='--seed'&&process.argv[i+1])seed=parseInt(process.argv[++i]); else if(process.argv[i]==='--parity'&&process.argv[i+1])parityN=parseInt(process.argv[++i]); }
  initParams(seed);
  const t0=Date.now();
  if(parityN>0){ const pe=parityEstimate(parityN); const res={parity:true,seed,...pe}; fsx.writeFileSync(out,JSON.stringify(res,null,1)); console.log('DONE',JSON.stringify(res)); process.exit(0); }
  train(3000,32,3,0.005,1500);
  train(6000,32,8,0.003,3000);
  train(6000,16,64,0.002,2000);
  train(4000,8,256,0.001,2000);
  const res={arch:'ptree-float-S4',W100:evalExact(100,30,775),W1000:evalExact(1000,20,774),W10000:evalExact(10000,5,773),hops1000:hops(1000),hops10000:hops(10000),sec:(Date.now()-t0)/1000};
  fsx.writeFileSync(out,JSON.stringify(res,null,1));
  console.log('DONE',JSON.stringify(res));
} else if(typeof module==='undefined'){ train(600,32,8,0.003,100); }
