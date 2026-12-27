// ptree-dl2.js — DiffLogic Prefix-Tree twin v2 (HR1117).
// Node = 2-layer fuzzy gate circuit. Layer1: 8 hidden bits, each a softmax mixture
// over 16 fuzzy Boolean functions of a FIXED input pair (rotation schedule covering
// cross-bit pairs). Layer2: 4 output bits over fixed pairs of concat(raw8, hidden8).
// Snap: argmax per gate -> discrete tables; certify(): associativity over 16^3 state
// triples + pad identity + exhaustive W<=3 snapped end-to-end + random W100 snapped.
const SB=4, Hh=16, RIN=12;
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
let rng=mulberry32(999);
function zeros(n){return new Float64Array(n);}
function randn(n,s){const o=new Float64Array(n);for(let i=0;i<n;i++)o[i]=(rng()*2-1)*s;return o;}
const FK=[
 (u,v)=>[0,0,0], (u,v)=>[1,0,0], (u,v)=>[u,1,0], (u,v)=>[1-u,-1,0],
 (u,v)=>[v,0,1], (u,v)=>[1-v,0,-1], (u,v)=>[u*v,v,u], (u,v)=>[1-u*v,-v,-u],
 (u,v)=>[u+v-u*v,1-v,1-u], (u,v)=>[1-u-v+u*v,-(1-v),-(1-u)],
 (u,v)=>[u+v-2*u*v,1-2*v,1-2*u], (u,v)=>[1-u-v+2*u*v,-(1-2*v),-(1-2*u)],
 (u,v)=>[u*(1-v),1-v,-u], (u,v)=>[(1-u)*v,-v,1-u],
 (u,v)=>[1-u+u*v,-(1-v),u], (u,v)=>[1-v+u*v,u,-(1-v)]
];
const FK_BOOL=[
 (u,v)=>0,(u,v)=>1,(u,v)=>u,(u,v)=>1-u,(u,v)=>v,(u,v)=>1-v,(u,v)=>u&v,(u,v)=>1-(u&v),
 (u,v)=>u|v,(u,v)=>1-(u|v),(u,v)=>u^v,(u,v)=>1-(u^v),(u,v)=>u&(1-v),(u,v)=>(1-u)&v,
 (u,v)=>(1-u)|v,(u,v)=>(1-v)|u
];
const PAIRS1=[[0,1],[2,3],[4,5],[6,7],[0,2],[1,3],[4,6],[5,7]];
const PAIRS2=[[8,9],[10,11],[12,13],[14,15],[0,8],[1,9],[2,10],[3,11]]; // over concat(raw8,hid8)=16; use first 4 slots? we need 4 outputs: pairs over 16 chosen below
const PAIRS2B=[[8,0],[9,1],[10,2],[11,3]]; // hidden bits paired with raw bits (cross)
const HID=8;
const P={};
P.lW1=randn(HID*16,0.8); P.lW2=randn(SB*16,0.8);
P.cW1=randn(HID*16,0.8); P.cW2=randn(SB*16,0.8);
P.rW1=randn(Hh*RIN,0.3);P.rb1=zeros(Hh);P.rW2=randn(10*Hh,0.3);P.rb2=zeros(10);
P.sW=randn(SB,0.3);P.sb=zeros(1);
const GN={}; for(const k in P)GN[k]=zeros(P[k].length);
let TAU=1.0;
let STE=0; // 1 = forward uses argmax-snapped gates (one-hot probs), backward soft (tau scale set by caller)
function gateLayerFwd(Wlogits,inp,pairs,nOut){
  const out=zeros(nOut); const probs=[],fks=[];
  for(let j=0;j<nOut;j++){
    const u=inp[pairs[j][0]],v=inp[pairs[j][1]];
    let mx=-1e30;const sc=zeros(16);
    for(let k=0;k<16;k++){sc[k]=Wlogits[j*16+k]/TAU;if(sc[k]>mx)mx=sc[k];}
    let sum=0;const pr=zeros(16);
    for(let k=0;k<16;k++){pr[k]=Math.exp(sc[k]-mx);sum+=pr[k];}
    let o=0;const fv=new Float64Array(16);
    for(let k=0;k<16;k++){pr[k]/=sum;fv[k]=FK[k](u,v)[0];o+=pr[k]*fv[k];}
    if(STE){
      let bk=0,bv=-1e30;for(let k=0;k<16;k++){if(Wlogits[j*16+k]>bv){bv=Wlogits[j*16+k];bk=k;}}
      pr.fill(0);pr[bk]=1;o=fv[bk];
    }
    out[j]=o;probs.push(pr);fks.push(fv);
  }
  return {out,probs,fks};
}
function gateLayerBwd(Wlogits,gW,inp,pairs,nOut,layerOut,probs,fks,dout,dx){
  for(let j=0;j<nOut;j++){
    const u=inp[pairs[j][0]],v=inp[pairs[j][1]];
    let du=0,dv=0;
    for(let k=0;k<16;k++){
      const f=FK[k](u,v);
      gW[j*16+k]+=dout[j]*probs[j][k]*(f[0]-layerOut[j])/TAU;
      du+=probs[j][k]*f[1]; dv+=probs[j][k]*f[2];
    }
    dx[pairs[j][0]]+=dout[j]*du; dx[pairs[j][1]]+=dout[j]*dv;
  }
}
function nodeFwd(kind,inp8){
  const W1=kind==='leaf'?P.lW1:P.cW1, W2=kind==='leaf'?P.lW2:P.cW2;
  const L1=gateLayerFwd(W1,inp8,PAIRS1,HID);
  const cat=new Float64Array(16); cat.set(inp8,0); cat.set(L1.out,8);
  const L2=gateLayerFwd(W2,cat,PAIRS2B,SB);
  return {kind,inp8,L1,cat,L2,out:L2.out,g:zeros(SB)};
}
function nodeBwd(nd,dout){
  const W1=nd.kind==='leaf'?P.lW1:P.cW1, W2=nd.kind==='leaf'?P.lW2:P.cW2;
  const gW1=nd.kind==='leaf'?GN.lW1:GN.cW1, gW2=nd.kind==='leaf'?GN.lW2:GN.cW2;
  const dcat=zeros(16);
  gateLayerBwd(W2,gW2,nd.cat,PAIRS2B,SB,nd.L2.out,nd.L2.probs,nd.L2.fks,dout,dcat);
  const dhid=dcat.subarray(8);
  const dinp1=zeros(8);
  gateLayerBwd(W1,gW1,nd.inp8,PAIRS1,HID,nd.L1.out,nd.L1.probs,nd.L1.fks,dhid,dinp1);
  const dx=zeros(8);
  for(let i=0;i<8;i++)dx[i]=dinp1[i]+dcat[i];
  return dx;
}
function readFwd(x){
  const hp=zeros(Hh);for(let i=0;i<Hh;i++){let s=P.rb1[i];const ro=i*RIN;for(let j=0;j<RIN;j++)s+=P.rW1[ro+j]*x[j];hp[i]=s;}
  const h=zeros(Hh);for(let i=0;i<Hh;i++)h[i]=Math.tanh(hp[i]);
  const out=zeros(10);for(let i=0;i<10;i++){let s=P.rb2[i];const ro=i*Hh;for(let j=0;j<Hh;j++)s+=P.rW2[ro+j]*h[j];out[i]=s;}
  return {kind:'read',x,h,out,g:zeros(10)};
}
function readBwd(nd,dout){
  const dh=zeros(Hh);
  for(let i=0;i<10;i++){const d=dout[i];GN.rb2[i]+=d;const ro=i*Hh;for(let j=0;j<Hh;j++){GN.rW2[ro+j]+=d*nd.h[j];dh[j]+=d*P.rW2[ro+j];}}
  const dhp=zeros(Hh);for(let i=0;i<Hh;i++)dhp[i]=dh[i]*(1-nd.h[i]*nd.h[i]);
  const dx=zeros(RIN);
  for(let i=0;i<Hh;i++){const d=dhp[i];GN.rb1[i]+=d;const ro=i*RIN;for(let j=0;j<RIN;j++){GN.rW1[ro+j]+=d*nd.x[j];dx[j]+=d*P.rW1[ro+j];}}
  return dx;
}
function bitsOf(d){return [d&1,(d>>1)&1,(d>>2)&1,(d>>3)&1];}
function forward(a,b){
  const W=a.length;let NP=1;while(NP<W)NP*=2;
  const graph=[];const leaves=[];
  for(let i=0;i<NP;i++){
    const da=i<W?a[i]:0,db=i<W?b[i]:0;
    const ab=bitsOf(da),bb=bitsOf(db);
    const inp=new Float64Array(8);
    for(let j=0;j<4;j++){inp[2*j]=ab[j];inp[2*j+1]=bb[j];}
    const nd=nodeFwd('leaf',inp);graph.push(nd);leaves.push(nd);
  }
  let cur=leaves.map(nd=>({v:nd.out,g:zeros(SB),src:nd}));
  const levelsArr=[cur];
  while(cur.length>1){
    const nxt=[];
    for(let i=0;i<cur.length;i+=2){
      const inp=new Float64Array(8);
      for(let j=0;j<4;j++){inp[2*j]=cur[i].v[j];inp[2*j+1]=cur[i+1].v[j];}
      const nd=nodeFwd('comb',inp);graph.push(nd);
      nxt.push({v:nd.out,g:zeros(SB),src:nd,left:cur[i],right:cur[i+1]});
    }
    levelsArr.push(nxt);cur=nxt;
  }
  const root=cur[0];
  const prefs=[];
  for(let i=0;i<W;i++){
    if(i===0){prefs.push({v:zeros(SB),g:null,src:null});continue;}
    const segs=[];let pos=0;
    while(pos<i){let lvl=0;while(pos+(1<<(lvl+1))<=i&&pos%((1<<(lvl+1)))===0)lvl++;segs.push(levelsArr[lvl][pos>>lvl]);pos+=1<<lvl;}
    let acc=segs[0];
    for(let k=1;k<segs.length;k++){
      const inp=new Float64Array(8);
      for(let j=0;j<4;j++){inp[2*j]=acc.v[j];inp[2*j+1]=segs[k].v[j];}
      const nd=nodeFwd('comb',inp);graph.push(nd);
      acc={v:nd.out,g:zeros(SB),src:nd,left:acc,right:segs[k]};
    }
    prefs.push(acc);
  }
  const reads=[];
  for(let i=0;i<W;i++){
    const x=zeros(RIN);const ab=bitsOf(a[i]),bb=bitsOf(b[i]);
    for(let j=0;j<4;j++){x[j]=ab[j];x[4+j]=bb[j];}
    x.set(prefs[i].v,8);
    const nd=readFwd(x);graph.push(nd);reads.push({nd,pref:prefs[i]});
  }
  let signLogit=P.sb[0];for(let j=0;j<SB;j++)signLogit+=P.sW[j]*root.v[j];
  const fw={graph,leaves,levelsArr,prefs,reads,root,signLogit,W};
  fw.stateList=[];const seen=new Set();
  const walk=s=>{if(!s||seen.has(s))return;seen.add(s);fw.stateList.push(s);if(s.left)walk(s.left);if(s.right)walk(s.right);};
  walk(fw.root);for(const p of fw.prefs)walk(p);
  fw.combKids=new Map();
  for(const s of fw.stateList){if(s.src&&s.src.kind==='comb'&&s.left&&s.right)fw.combKids.set(s.src,[s.left,s.right]);}
  return fw;
}
function targetDigits(a,b){
  const W=a.length,out=new Array(W);let bin=0;
  for(let i=0;i<W;i++){const d=a[i]-bin-b[i];const neg=d<0;out[i]=neg?d+10:d;bin=neg?1:0;}
  return {digits:out,neg:bin};
}
function argmax10(o){let am=0;for(let k=1;k<10;k++)if(o[k]>o[am])am=k;return am;}
function trainStep(batch,opt){
  for(const k in GN)GN[k].fill(0);
  let totLoss=0,totCorr=0,totPos=0;
  for(const ex of batch){
    const fw=forward(ex.a,ex.b);const tgt=targetDigits(ex.a,ex.b);
    for(let i=0;i<fw.W;i++){
      const nd=fw.reads[i].nd,t=tgt.digits[i];
      let mx=-1e30;for(let k=0;k<10;k++)mx=Math.max(mx,nd.out[k]);
      let sum=0;const pr=zeros(10);
      for(let k=0;k<10;k++){pr[k]=Math.exp(nd.out[k]-mx);sum+=pr[k];}
      for(let k=0;k<10;k++)pr[k]/=sum;
      totLoss+=-Math.log(pr[t]+1e-300)/fw.W;
      if(argmax10(nd.out)===t)totCorr++;totPos++;
      for(let k=0;k<10;k++)nd.g[k]=(pr[k]-(k===t?1:0))/fw.W/batch.length;
    }
    const ps=1/(1+Math.exp(-fw.signLogit));
    const dsign=(ps-tgt.neg)*0.5/batch.length;
    for(let j=0;j<SB;j++){GN.sW[j]+=dsign*fw.root.v[j];fw.root.g[j]+=dsign*P.sW[j];}
    GN.sb[0]+=dsign;
    totLoss+=0.5*(-(tgt.neg*Math.log(ps+1e-300)+(1-tgt.neg)*Math.log(1-ps+1e-300)))/batch.length;
    for(let i=0;i<fw.W;i++){
      const nd=fw.reads[i].nd;
      const dx=readBwd(nd,nd.g);
      const pref=fw.prefs[i];
      if(pref&&pref.g){for(let j=0;j<SB;j++)pref.g[j]+=dx[8+j];}
    }
    for(let gi=fw.graph.length-1;gi>=0;gi--){
      const nd=fw.graph[gi];
      if(nd.kind==='read')continue;
      const gout=nd.g;
      for(const s of fw.stateList){if(s.src===nd){for(let j=0;j<SB;j++)gout[j]+=s.g[j];}}
      const dx=nodeBwd(nd,gout);
      if(nd.kind==='comb'){
        const kids=fw.combKids.get(nd);
        if(kids){for(let j=0;j<SB;j++){kids[0].g[j]+=dx[2*j];kids[1].g[j]+=dx[2*j+1];}}
      }
    }
  }
  {let n2=0;for(const k in GN){const g=GN[k];for(let i=0;i<g.length;i++)n2+=g[i]*g[i];}
   const n=Math.sqrt(n2);if(n>5){const s=5/n;for(const k in GN){const g=GN[k];for(let i=0;i<g.length;i++)g[i]*=s;}}}
  const lr=opt.lr,b1=0.9,b2=0.999,eps=1e-8;opt.t++;
  for(const k in P){
    const p=P[k],g=GN[k],m=opt.m[k],v=opt.v[k];
    for(let i=0;i<p.length;i++){
      m[i]=b1*m[i]+(1-b1)*g[i];v[i]=b2*v[i]+(1-b2)*g[i]*g[i];
      const mh=m[i]/(1-Math.pow(b1,opt.t)),vh=v[i]/(1-Math.pow(b2,opt.t));
      p[i]-=lr*mh/(Math.sqrt(vh)+eps);
    }
  }
  return {loss:totLoss/batch.length,acc:totCorr/Math.max(1,totPos)};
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
  const r2=mulberry32(seed);let ex=0;
  for(let c=0;c<n;c++){
    const a=[],b=[];
    for(let j=0;j<W;j++){a.push(Math.floor(r2()*10));b.push(Math.floor(r2()*10));}
    const fw=forward(a,b);const tgt=targetDigits(a,b);let ok=1;
    for(let i=0;i<W;i++){if(argmax10(fw.reads[i].nd.out)!==tgt.digits[i])ok=0;}
    const sgn=(1/(1+Math.exp(-fw.signLogit)))>0.5?1:0;
    if(sgn!==tgt.neg)ok=0;
    if(ok)ex++;
  }
  return ex/n;
}
function snapModule(W1,W2){
  const snap=W=>{const t=[];for(let j=0;j<W.length/16;j++){let bk=0,bv=-1e30;for(let k=0;k<16;k++){if(W[j*16+k]>bv){bv=W[j*16+k];bk=k;}}t.push(bk);}return t;};
  return {l1:snap(W1),l2:snap(W2)};
}
function nodeEvalDiscrete(mod,inp8){
  const hid=[];
  for(let j=0;j<HID;j++)hid.push(FK_BOOL[mod.l1[j]](inp8[PAIRS1[j][0]],inp8[PAIRS1[j][1]]));
  const cat=[...inp8,...hid];
  const out=[];
  for(let j=0;j<SB;j++)out.push(FK_BOOL[mod.l2[j]](cat[PAIRS2B[j][0]],cat[PAIRS2B[j][1]]));
  return out;
}
function bitsToInt(bits){let v=0;for(let j=0;j<SB;j++)if(bits[j]>0.5)v|=1<<j;return v;}
function intBits(x){const o=[];for(let j=0;j<SB;j++)o.push((x>>j)&1);return o;}
function discreteForward(a,b,tabs){
  const W=a.length;let NP=1;while(NP<W)NP*=2;
  const leafBits=i=>{const da=i<W?a[i]:0,db=i<W?b[i]:0;const ab=bitsOf(da),bb=bitsOf(db);
    const inp=[];for(let j=0;j<4;j++){inp.push(ab[j]);inp.push(bb[j]);}
    return nodeEvalDiscrete(tabs.leaf,inp);};
  let cur=[];for(let i=0;i<NP;i++)cur.push(leafBits(i));
  const levels=[cur];
  while(cur.length>1){
    const nxt=[];
    for(let i=0;i<cur.length;i+=2){
      const inp=[];for(let j=0;j<4;j++){inp.push(cur[i][j]);inp.push(cur[i+1][j]);}
      nxt.push(nodeEvalDiscrete(tabs.comb,inp));
    }
    levels.push(nxt);cur=nxt;
  }
  const rootBits=cur[0];
  const prefs=[];
  for(let i=0;i<W;i++){
    if(i===0)prefs.push([0,0,0,0]);
    else{
      const segs=[];let pos=0;
      while(pos<i){let lvl=0;while(pos+(1<<(lvl+1))<=i&&pos%((1<<(lvl+1)))===0)lvl++;segs.push(levels[lvl][pos>>lvl]);pos+=1<<lvl;}
      let acc=segs[0];
      for(let k=1;k<segs.length;k++){
        const inp=[];for(let j=0;j<4;j++){inp.push(acc[j]);inp.push(segs[k][j]);}
        acc=nodeEvalDiscrete(tabs.comb,inp);
      }
      prefs.push(acc);
    }
  }
  const digits=[];
  for(let i=0;i<W;i++){
    const x=zeros(RIN);const ab=bitsOf(a[i]),bb=bitsOf(b[i]);
    for(let j=0;j<4;j++){x[j]=ab[j];x[4+j]=bb[j];}
    for(let j=0;j<SB;j++)x[8+j]=prefs[i][j];
    digits.push(argmax10(readFwd(x).out));
  }
  let sl=P.sb[0];for(let j=0;j<SB;j++)sl+=P.sW[j]*rootBits[j];
  return {digits,sign:sl>0?1:0,prefs,rootBits};
}
function certify(){
  const tabs={leaf:snapModule(P.lW1,P.lW2),comb:snapModule(P.cW1,P.cW2)};
  const C=[];
  for(let x=0;x<16;x++){C.push([]);for(let y=0;y<16;y++){
    const xb=intBits(x),yb=intBits(y);const inp=[];
    for(let j=0;j<4;j++){inp.push(xb[j]);inp.push(yb[j]);}
    C[x].push(bitsToInt(nodeEvalDiscrete(tabs.comb,inp)));
  }}
  let assocBad=0;
  for(let x=0;x<16;x++)for(let y=0;y<16;y++)for(let z=0;z<16;z++){if(C[C[x][y]][z]!==C[x][C[y][z]])assocBad++;}
  const padBits=nodeEvalDiscrete(tabs.leaf,[0,0,0,0,0,0,0,0]);
  const pad=bitsToInt(padBits);
  let identBad=0;
  for(let x=0;x<16;x++){if(C[pad][x]!==x||C[x][pad]!==x)identBad++;}
  let exhBad=0,exhN=0;
  for(let W=1;W<=3;W++){
    const totalTuples=Math.pow(100,W);
    for(let t=0;t<totalTuples;t++){
      let tt=t;const a=[],b=[];
      for(let i=0;i<W;i++){const d=tt%100;a.push(Math.floor(d/10));b.push(d%10);tt=Math.floor(tt/100);}
      const r=discreteForward(a,b,tabs);const tgt=targetDigits(a,b);exhN++;
      let ok=r.sign===tgt.neg;
      for(let i=0;i<W;i++)if(r.digits[i]!==tgt.digits[i])ok=0;
      if(!ok)exhBad++;
    }
  }
  const r2=mulberry32(31337);let rndBad=0;
  for(let c=0;c<200;c++){
    const W=100;const a=[],b=[];
    for(let j=0;j<W;j++){a.push(Math.floor(r2()*10));b.push(Math.floor(r2()*10));}
    const r=discreteForward(a,b,tabs);const tgt=targetDigits(a,b);
    let ok=r.sign===tgt.neg;
    for(let i=0;i<W;i++)if(r.digits[i]!==tgt.digits[i])ok=0;
    if(!ok)rndBad++;
  }
  // snapped large-W eval
  let snapW1000=0;const r3=mulberry32(4242);
  for(let c=0;c<20;c++){
    const W=1000;const a=[],b=[];
    for(let j=0;j<W;j++){a.push(Math.floor(r3()*10));b.push(Math.floor(r3()*10));}
    const r=discreteForward(a,b,tabs);const tgt=targetDigits(a,b);
    let ok=r.sign===tgt.neg;
    for(let i=0;i<W;i++)if(r.digits[i]!==tgt.digits[i])ok=0;
    if(ok)snapW1000++;
  }
  return {assocBad,identBad,padState:pad,exhaustive:{n:exhN,bad:exhBad},randomW100:{n:200,bad:rndBad},snapW1000:snapW1000+'/20',
    certified:(assocBad===0&&identBad===0&&exhBad===0&&rndBad===0)};
}
function hops(W){let h=0,n=1;while(n<W){n*=2;h++;}return 2*h+1;}
function snapshotP(){const o={};for(const k in P)o[k]=new Float64Array(P[k]);return o;}
function restoreP(s){for(const k in P)P[k].set(s[k]);}
function train(iters,batchN,Wmax,lr,evalEvery,tau0,tauFloor){
  const opt={t:0,lr,m:{},v:{}};
  for(const k in P){opt.m[k]=zeros(P[k].length);opt.v[k]=zeros(P[k].length);}
  const t0=Date.now();let bestLoss=1e30,bestSnap=null,lastLoss=1e30;
  for(let it=1;it<=iters;it++){
    TAU=Math.max(tauFloor||0.08,(tau0||1.0)*Math.pow(0.5,it/6000));
    const r=trainStep(makeBatch(batchN,Wmax),opt);
    lastLoss=r.loss;
    if(it%evalEvery===0||it===1){
      const e8=evalExact(8,20,776);
      if(r.loss<bestLoss){bestLoss=r.loss;bestSnap=snapshotP();}
      console.log('iter',it,'loss',r.loss.toExponential(2),'acc',r.acc.toFixed(3),'tau',TAU.toFixed(2),'evalW8soft',e8.toFixed(2),'bestLoss',bestLoss.toExponential(2),'sec',((Date.now()-t0)/1000).toFixed(1));
    }
  }
  if(bestSnap)restoreP(bestSnap);
  console.log('FINAL(bestLoss) W8',evalExact(8,50,776),'W100',evalExact(100,30,775),'W1000',evalExact(1000,10,774),'bestLoss',bestLoss.toExponential(2));
}
const PLANNED_DL_A=[[6000,32,3,0.005,3000,1.0,0.4],[30000,32,8,0.003,5000,0.6,0.18]];
const PLANNED_DL_B=[[6000,16,64,0.002,3000,0.2,0.1],[8000,32,8,0.001,2000,1.0,1.0]];
function parityEstimate(sliceIters,phase,certifyToo){
  const planned=(phase==='B')?PLANNED_DL_B:PLANNED_DL_A;
  const snap0=snapshotP(); const segs=[]; let measured=0,projected=0;
  for(let s=0;s<planned.length;s++){
    const [pit,batch,wmax,lr,,tau0,tauFloor]=planned[s];
    if(phase==='B'&&s===1)STE=1;
    TAU=tau0;
    const opt={t:0,lr,m:{},v:{}};
    for(const k in P){opt.m[k]=zeros(P[k].length);opt.v[k]=zeros(P[k].length);}
    const t0=Date.now();
    for(let it=0;it<sliceIters;it++)trainStep(makeBatch(batch,wmax),opt);
    const sec=(Date.now()-t0)/1000;
    segs.push({planned_iters:pit,slice_iters:sliceIters,batchN:batch,Wmax:wmax,ste:(phase==='B'&&s===1)?1:0,sec:+sec.toFixed(3),ms_per_iter:+(sec*1000/sliceIters).toFixed(3),projected_sec:+(sec*pit/sliceIters).toFixed(3)});
    measured+=sec; projected+=sec*pit/sliceIters;
  }
  STE=0; restoreP(snap0);
  let certSec=null;
  if(certifyToo){ const t0=Date.now(); certify(); certSec=(Date.now()-t0)/1000; projected+=certSec; }
  return {arch:'ptree-dl2',parity:true,runtime_class:(typeof process!=='undefined'&&process.env&&process.env.PARITY_RUNTIME)||'JS-single-thread-unknown-host',phase:phase||'A',slice_iters:sliceIters,segments:segs,sec_measured:+measured.toFixed(3),certify_sec:certSec===null?null:+certSec.toFixed(3),projected_total_sec:+projected.toFixed(3),note:'pure trainStep loop timing; excludes eval/FINAL overheads; certify_sec only if certifyToo; projection valid ONLY on named runtime_class host'};
}
if(typeof module!=='undefined'&&module.exports){module.exports={train,evalExact,certify,P,hops,setSTE:v=>{STE=v;},parityEstimate};}
if(typeof process!=='undefined'&&process.argv&&process.argv[1]&&process.argv[1].endsWith('ptree-dl2.js')){
  const fsx=require('fs');
  let out='dl-result.json',saveP=null,loadP=null,phase='full',parityN=0,parityCert=false;
  for(let i=2;i<process.argv.length;i++){
    const a=process.argv[i];
    if(a==='--out')out=process.argv[++i];
    else if(a==='--saveP')saveP=process.argv[++i];
    else if(a==='--loadP')loadP=process.argv[++i];
    else if(a==='--phase')phase=process.argv[++i];
    else if(a==='--parity')parityN=parseInt(process.argv[++i]);
    else if(a==='--parity-cert')parityCert=true;
  }
  if(loadP){const s=JSON.parse(fsx.readFileSync(loadP,'utf8'));for(const k in P)P[k].set(s[k]);}
  const t0=Date.now();
  if(parityN>0){ const pe=parityEstimate(parityN,phase,parityCert); const res={arch:'ptree-dl2',parity:true,phase,...pe}; fsx.writeFileSync(out,JSON.stringify(res,null,1)); console.log('DONE',JSON.stringify(res)); process.exit(0); }
  if(phase==='A'||phase==='full'){
    train(6000,32,3,0.005,3000,1.0,0.4);
    train(30000,32,8,0.003,5000,0.6,0.18);
  }
  if(phase==='B'){
    train(6000,16,64,0.002,3000,0.2,0.1);
    STE=1;TAU=1.0;
    train(8000,32,8,0.001,2000,1.0,1.0);
    STE=0;
  }
  if(saveP)fsx.writeFileSync(saveP,JSON.stringify(Object.fromEntries(Object.entries(P).map(([k,v])=>[k,Array.from(v)]))));
  const cert=certify();
  const res={arch:'ptree-dl2',phase,softW8:evalExact(8,50,776),softW1000:evalExact(1000,10,774),cert:{assocBad:cert.assocBad,identBad:cert.identBad,pad:cert.padState,exh:cert.exhaustive,rnd:cert.randomW100,snapW1000:cert.snapW1000,certified:cert.certified},sec:(Date.now()-t0)/1000};
  fsx.writeFileSync(out,JSON.stringify(res,null,1));
  console.log('DONE',JSON.stringify(res));
} else if(typeof module==='undefined'){
  train(6000,32,3,0.005,2000,1.0,0.3);
  train(12000,32,8,0.003,3000,0.5,0.12);
  console.log('CERT',JSON.stringify(certify()));
}
