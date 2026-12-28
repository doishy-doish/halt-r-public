// HR1181 F-09 same-host parity reference: faithful JS mirror of track2-routing-ad.c.
// Node-for-node port of forwardEx/backward/trainEpoch; same xorshift RNG, same Adam+clip.
// Usage: node track2-routing-ad-ref.js --parity 3 --epochs 3000 [--seed N] [--lr 0.008]
const MAXL=8,NH=24,NF=12,NPTR=2*MAXL+1;
const W1SZ=NF*NH+NH,W2SZ=NH*NPTR+NPTR,NPAR=W1SZ+W2SZ;
const NWIT=8,NTRAIN=40;
const OP={CONST:0,PARAM:1,ADD:2,SUB:3,MUL:4,DIV:5,TANH:6,EXP:7,LOG:8};
const CT=[[0,0,2],[0,1,2],[0,2,2]],cmpCls=(a,b)=>b>a?0:(b===a?1:2);
const WIT=[[0,1,2,1],[1,2,2,2],[0,3,2,0],[1,0,2,3],[0,2,1,4],[1,4,2,1],[0,0,2,2],[1,1,1,5]];
let rngS=314159,stepT=0;
const urand=()=>{rngS^=rngS<<13;rngS^=rngS>>>17;rngS^=rngS<<5;return (rngS>>>0)/4294967296;};
const irand=n=>Math.floor(urand()*n);
const Tv=new Float64Array(65536),Tg=new Float64Array(65536),Top=new Int32Array(65536),Ta=new Int32Array(65536),Tb=new Int32Array(65536);
let NN=0;
const W=new Float64Array(NPAR),WG=new Float64Array(NPAR),M=new Float64Array(NPAR),V=new Float64Array(NPAR),PNODE=new Int32Array(NPAR);
function node(v,op,a,b){const i=NN++;if(i>=65536){console.error("TAPE_OVERFLOW");process.exit(3);}Tv[i]=v;Tg[i]=0;Top[i]=op;Ta[i]=a;Tb[i]=b;return i;}
const cst=v=>node(v,OP.CONST,-1,-1),par=i=>PNODE[i];
const add=(a,b)=>node(Tv[a]+Tv[b],OP.ADD,a,b),sub=(a,b)=>node(Tv[a]-Tv[b],OP.SUB,a,b);
const mul=(a,b)=>node(Tv[a]*Tv[b],OP.MUL,a,b),divn=(a,b)=>node(Tv[a]/Tv[b],OP.DIV,a,b);
const tanhn=a=>node(Math.tanh(Tv[a]),OP.TANH,a,-1),expn=a=>node(Math.exp(Tv[a]),OP.EXP,a,-1),logn=a=>node(Math.log(Tv[a]),OP.LOG,a,-1);
function backward(root){
  Tg[root]=1.0;
  for(let i=NN-1;i>=0;i--){const g=Tg[i];if(g===0.0)continue;const a=Ta[i],b=Tb[i];
    switch(Top[i]){
      case OP.PARAM: WG[a]+=g; break;
      case OP.ADD: Tg[a]+=g; Tg[b]+=g; break;
      case OP.SUB: Tg[a]+=g; Tg[b]-=g; break;
      case OP.MUL: Tg[a]+=g*Tv[b]; Tg[b]+=g*Tv[a]; break;
      case OP.DIV: Tg[a]+=g/Tv[b]; Tg[b]-=g*Tv[a]/(Tv[b]*Tv[b]); break;
      case OP.TANH: Tg[a]+=g*(1.0-Tv[i]*Tv[i]); break;
      case OP.EXP: Tg[a]+=g*Tv[i]; break;
      case OP.LOG: Tg[a]+=g/Tv[a]; break;
      default: break;
    }
  }
}
function linNodes(x,nin,wOff,bOff,nout){const out=new Int32Array(nout);
  for(let j=0;j<nout;j++){let s=par(bOff+j);for(let i=0;i<nin;i++)s=add(s,mul(par(wOff+j*nin+i),x[i]));out[j]=s;}
  return out;
}
function softmaxNodes(lg,K){let mx=-1e300;for(let k=0;k<K;k++)if(Tv[lg[k]]>mx)mx=Tv[lg[k]];
  const mc=cst(mx),num=new Int32Array(K);let den=-1;
  for(let k=0;k<K;k++)num[k]=expn(sub(lg[k],mc));
  for(let k=0;k<K;k++)den=(k===0)?num[k]:add(den,num[k]);
  const out=new Int32Array(K);for(let k=0;k<K;k++)out[k]=divn(num[k],den);return out;
}
function initParams(seed){rngS=seed;stepT=0;for(let i=0;i<NPAR;i++)W[i]=(urand()*2-1)*0.08;M.fill(0);V.fill(0);}
function fillArithmetic(e,D){
  const L=Math.max(e.la,e.lb);let s=1;
  for(let r=0;r<L;r++){
    const av=r<e.la?e.A[r]:0,bv=r<e.lb?e.B[r]:0,borrow=s===0?1:0;
    let d=av-bv-borrow;if(d<0)d+=10;
    D[r]=d;s=CT[s][cmpCls(av,bv)];
  }
}
function payloadTarget(e,D,r){
  const j=r-e.delta;
  if(j>=0&&j<e.m){const S=e.src===0?e.A:e.B,len=e.src===0?e.la:e.lb;if(e.k+j<len)return S[e.k+j];}
  return D[r];
}
function makeExample(e,src,k,m,delta,seedRef){
  for(let tries=0;tries<200;tries++){
    e.src=src;e.k=k;e.m=m;e.delta=delta;
    e.la=1+irand(MAXL);e.lb=1+irand(MAXL);if(e.la===e.lb)continue;
    const L=Math.max(e.la,e.lb),slen=src===0?e.la:e.lb;
    if(delta<0||delta+m>L||k+m>slen)continue;
    for(let i=0;i<e.la;i++)e.A[i]=irand(10);
    for(let i=0;i<e.lb;i++)e.B[i]=irand(10);
    fillArithmetic(e,e.D);
    for(let r=0;r<L;r++)e.O[r]=payloadTarget(e,e.D,r);
    return;
  }
  console.error("EXAMPLE_GEN_FAIL");process.exit(4);
}
const EX=[];
function makeData(seed){
  rngS=seed;EX.length=0;
  for(let w=0;w<NWIT;w++) for(let j=0;j<NTRAIN;j++){
    const e={la:0,lb:0,src:0,k:0,m:0,delta:0,A:new Uint8Array(MAXL),B:new Uint8Array(MAXL),D:new Uint8Array(MAXL),O:new Uint8Array(MAXL)};
    makeExample(e,WIT[w][0],WIT[w][1],WIT[w][2],WIT[w][3],{seed});
    EX.push(e);
  }
}
function features(e,r){
  const L=Math.max(e.la,e.lb);
  return [e.src===0?1.0:0.0,e.src===1?1.0:0.0,e.k/7.0,e.m===1?1.0:0.0,e.m===2?1.0:0.0,
    e.delta/7.0,r/12.0,(r-e.k)/12.0,(r-e.delta)/12.0,e.la/8.0,e.lb/8.0,L/8.0];
}
function forwardEx(e){
  NN=0;for(let i=0;i<NPAR;i++)PNODE[i]=node(W[i],OP.PARAM,i,-1);
  const L=Math.max(e.la,e.lb);let loss=-1;
  for(let r=0;r<L;r++){
    const fv=features(e,r),x=new Int32Array(NF);
    for(let i=0;i<NF;i++)x[i]=cst(fv[i]);
    const h=linNodes(x,NF,0,NF*NH,NH);for(let i=0;i<NH;i++)h[i]=tanhn(h[i]);
    const lg=linNodes(h,NH,NF*NH+NH,NF*NH+NH+NH*NPTR,NPTR),p=softmaxNodes(lg,NPTR);
    const pd=new Int32Array(10);for(let d=0;d<10;d++)pd[d]=cst(0);
    for(let q=0;q<NPTR;q++){
      let val;
      if(q<MAXL) val=q<e.la?e.A[q]:e.D[r];
      else if(q<2*MAXL){const i=q-MAXL;val=i<e.lb?e.B[i]:e.D[r];}
      else val=e.D[r];
      for(let d=0;d<10;d++)pd[d]=add(pd[d],mul(p[q],cst(d===val?1.0:0.0)));
    }
    const ce=sub(cst(0),logn(add(pd[e.O[r]],cst(1e-12))));
    loss=(r===0)?ce:add(loss,ce);
  }
  return {root:loss,val:Tv[loss]};
}
function trainEpoch(n,lr){
  WG.fill(0);let total=0;
  for(let k=0;k<n;k++){const r=forwardEx(EX[k]);total+=r.val;backward(r.root);}
  for(let i=0;i<NPAR;i++)WG[i]/=n;
  const b1=0.9,b2=0.999,eps=1e-8;stepT++;
  const bc1=1-Math.pow(b1,stepT),bc2=1-Math.pow(b2,stepT);let nrm=0;
  for(let i=0;i<NPAR;i++)nrm+=WG[i]*WG[i];nrm=Math.sqrt(nrm);
  if(!isFinite(nrm)){console.log(JSON.stringify({NAN_GRAD:true,step:stepT}));process.exit(2);}
  if(lr>0){
    if(nrm>5.0){const sc=5.0/(nrm+1e-12);for(let i=0;i<NPAR;i++)WG[i]*=sc;}
    for(let i=0;i<NPAR;i++){
      M[i]=b1*M[i]+(1-b1)*WG[i];V[i]=b2*V[i]+(1-b2)*WG[i]*WG[i];
      W[i]-=lr*(M[i]/bc1)/(Math.sqrt(V[i]/bc2)+eps);
    }
  }
  return total/n;
}
const argv=process.argv.slice(2);
const opt=(name,def)=>{const i=argv.indexOf(name);return i>=0&&i+1<argv.length?argv[i+1]:def;};
const epochs=parseInt(opt("--epochs","3000"),10),parityN=parseInt(opt("--parity","0"),10),lr=parseFloat(opt("--lr","0.003")),seed=parseInt(opt("--seed","314159"),10)>>>0;
const n=NWIT*NTRAIN;
makeData(seed);initParams(seed);
const t0=performance.now();
if(argv.includes("--gradcheck")){
  const idxs=[0,17,NF*NH,NWIT-1,W1SZ,W1SZ+NH,NWIT+5,NPAR-1,NPAR/2,3,NF*NH+NH+3,W1SZ+NH*NPTR-1];
  for(let trial=0;trial<3;trial++){
    const ns=trial===0?1:(trial===1?2:8);
    makeData(seed);initParams(seed);
    const base=trainEpoch(ns,0.0),ga=Float64Array.from(WG);
    let maxAbs=0,maxScaled=0;
    for(const i of idxs){
      const eps=1e-6,save=W[i];W[i]=save+eps;const lp=trainEpoch(ns,0.0);
      // NOTE: trainEpoch clears WG but does not modify W at lr=0, so loss parity is exact.
      W[i]=save-eps;const lm=trainEpoch(ns,0.0);W[i]=save;
      const num=(lp-lm)/(2*eps),diff=Math.abs(num-ga[i]);
      if(diff>maxAbs)maxAbs=diff;
      const sc=diff/(1+Math.abs(num)+Math.abs(ga[i]));if(sc>maxScaled)maxScaled=sc;
    }
    console.log(JSON.stringify({arch:"track2-routing-ad-JS-ref",gradcheck:true,ns,base_loss:base,max_abs_err:maxAbs,max_scaled_err:maxScaled,pass:isFinite(base)&&maxAbs<1e-6&&maxScaled<1e-3}));
  }
  process.exit(0);
}
if(parityN>0){
  const s0=performance.now();for(let e=0;e<parityN;e++)trainEpoch(n,lr);
  const sec=(performance.now()-s0)/1000;
  console.log(JSON.stringify({arch:"track2-routing-ad-JS-ref",parity:true,slice_epochs:parityN,planned_epochs:epochs,sec_measured:sec,projected_total_sec:sec*epochs/parityN,params:NPAR,n_ex:n,runtime_class:process.env.PARITY_RUNTIME||"R2 GH-JS"}));
}else{
  let lastLoss=0;for(let e=0;e<epochs;e++)lastLoss=trainEpoch(n,lr);
  console.log(JSON.stringify({arch:"track2-routing-ad-JS-ref",epochs,n_ex:n,seed,final_loss:lastLoss,sec:(performance.now()-t0)/1000}));
}
