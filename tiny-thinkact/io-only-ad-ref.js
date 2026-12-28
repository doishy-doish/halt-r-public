// HR1181 F-09 same-host parity reference: faithful JS mirror of io-only-ad.c.
// Node-for-node port of forwardSeq/backward/trainEpoch; same xorshift RNG, same Adam+clip.
// Usage: node io-only-ad-ref.js --parity 3 --epochs 120 --n 3000 [--labeled] [--seed N]
const HE=24,HC=16,HR=24;
const NE=20*HE+HE+HE*3+3,NC=6*HC+HC+HC*3+3,NR=23*HR+HR+HR*10+10,NS=4,NP0=3,NPAR=NE+NC+NR+NS+NP0;
const MAXL=8,NSEQ=3000;
const OP={CONST:0,PARAM:1,ADD:2,SUB:3,MUL:4,DIV:5,TANH:6,EXP:7,LOG:8};
const CT=[[0,0,2],[0,1,2],[0,2,2]];
const cmpCls=(a,b)=>b>a?0:(b===a?1:2);
let rngS=314159, stepT=0, labeled=0;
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
function ceNode(lg,K,target){let mx=-1e300;for(let k=0;k<K;k++)if(Tv[lg[k]]>mx)mx=Tv[lg[k]];
  const mc=cst(mx),num=new Int32Array(K);let den=-1;
  for(let k=0;k<K;k++)num[k]=expn(sub(lg[k],mc));
  for(let k=0;k<K;k++)den=(k===0)?num[k]:add(den,num[k]);
  return sub(cst(0),logn(add(divn(num[target],den),cst(1e-12))));
}
function initParams(seed){rngS=seed;stepT=0;for(let i=0;i<NPAR;i++)W[i]=(urand()*2-1)*0.08;
  M.fill(0);V.fill(0);for(let i=NE+NC+NR+NS;i<NPAR;i++)W[i]=0;}
const DATA=[];
function subDigits(A,B,L){const D=new Uint8Array(L);let br=0;for(let i=0;i<L;i++){let d=A[i]-B[i]-br;if(d<0){d+=10;br=1;}else br=0;D[i]=d;}return {D,sign:br===0?1:0};}
function makeData(n,seed){rngS=seed;DATA.length=0;for(let k=0;k<n;k++){
  const L=2+irand(MAXL-1),A=new Uint8Array(L),B=new Uint8Array(L);
  for(let i=0;i<L;i++){let d=irand(10);if(i===L-1&&d===0)d=1+irand(9);A[i]=d;}
  for(let i=0;i<L;i++){let d=irand(10);if(i===L-1&&d===0)d=1+irand(9);B[i]=d;}
  const {D,sign}=subDigits(A,B,L);DATA.push({A,B,D,L,sign});
}}
function forwardSeq(s){NN=0;for(let i=0;i<NPAR;i++)PNODE[i]=node(W[i],OP.PARAM,i,-1);
  const p0=softmaxNodes(new Int32Array([par(NE+NC+NR+NS),par(NE+NC+NR+NS+1),par(NE+NC+NR+NS+2)]),3);
  let pLeft=Int32Array.from(p0),loss=-1,sGt=1;
  for(let t=0;t<s.L;t++){
    const x=new Int32Array(20);for(let i=0;i<20;i++)x[i]=cst(0);x[s.A[t]]=cst(1);x[10+s.B[t]]=cst(1);
    const eh=linNodes(x,20,0,20*HE,HE);for(let i=0;i<HE;i++)eh[i]=tanhn(eh[i]);
    const elg=linNodes(eh,HE,20*HE+HE,20*HE+HE+HE*3,3),e=softmaxNodes(elg,3);
    const xc=new Int32Array(6);xc.set(p0.subarray(0,3));xc.set(e,3);
    const ch=linNodes(xc,6,NE,NE+6*HC,HC);for(let i=0;i<HC;i++)ch[i]=tanhn(ch[i]);
    const clg=linNodes(ch,HC,NE+6*HC+HC,NE+6*HC+HC+HC*3,3),q=softmaxNodes(clg,3);
    const xr=new Int32Array(23);for(let i=0;i<23;i++)xr[i]=cst(0);xr[s.A[t]]=cst(1);xr[10+s.B[t]]=cst(1);xr.set(pLeft.subarray(0,3),20);
    const rh=linNodes(xr,23,NE+NC,NE+NC+23*HR,HR);for(let i=0;i<HR;i++)rh[i]=tanhn(rh[i]);
    const rlg=linNodes(rh,HR,NE+NC+23*HR+HR,NE+NC+23*HR+HR+HR*10,10),d=softmaxNodes(rlg,10);
    let negce=sub(cst(0),logn(add(d[s.D[t]],cst(1e-12))));
    if(labeled){
      const egt=cmpCls(s.A[t],s.B[t]),tgt=CT[sGt][egt];
      let db=s.A[t]-s.B[t]-(sGt===0?1:0);if(db<0)db+=10;
      negce=add(negce,add(ceNode(elg,3,egt),add(ceNode(clg,3,tgt),ceNode(rlg,10,db))));
      sGt=tgt;
    }
    loss=(t===0)?negce:add(loss,negce);
    pLeft=Int32Array.from(q);
  }
  let sLogit=par(NE+NC+NR+3);for(let j=0;j<3;j++)sLogit=add(sLogit,mul(par(NE+NC+NR+j),pLeft[j]));
  const ps=divn(cst(1),add(cst(1),expn(sub(cst(0),sLogit))));
  const sLoss=s.sign?logn(add(ps,cst(1e-12))):logn(add(sub(cst(1),ps),cst(1e-12)));
  loss=add(loss,sub(cst(0),sLoss));
  return {root:loss,val:Tv[loss]};
}
function forwardLoss(n){let L=0;for(let k=0;k<n;k++)L+=forwardSeq(DATA[k]).val;return L/n;}
function trainEpoch(n,lr){
  WG.fill(0);let total=0;
  for(let k=0;k<n;k++){const r=forwardSeq(DATA[k]);total+=r.val;backward(r.root);}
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
const epochs=parseInt(opt("--epochs","120"),10),n=Math.min(NSEQ,parseInt(opt("--n","3000"),10));
const parityN=parseInt(opt("--parity","0"),10),lr=parseFloat(opt("--lr","0.005")),seed=parseInt(opt("--seed","314159"),10)>>>0;
labeled=argv.includes("--labeled");
makeData(n,seed);initParams(seed);
const t0=performance.now();
if(argv.includes("--gradcheck")){
  const idxs=[0,7,20,NE,NE+5,NE+NC,NE+NC+17,NE+NC+NR,NE+NC+NR+2,NE+NC+NR+NS+1];
  for(let trial=0;trial<3;trial++){
    const ns=trial===0?1:(trial===1?2:8);
    makeData(ns,seed);initParams(seed);
    const base=trainEpoch(ns,0.0),ga=Float64Array.from(WG);
    let maxRel=0,maxAbs=0,maxScaled=0,wi=-1,worst=0;
    for(let q=0;q<idxs.length;q++){
      const i=idxs[q],eps=1e-6,save=W[i];
      W[i]=save+eps;const lp=forwardLoss(ns);
      W[i]=save-eps;const lm=forwardLoss(ns);W[i]=save;
      const num=(lp-lm)/(2*eps),d=Math.abs(num-ga[i])/(Math.abs(num)+Math.abs(ga[i])+1e-9);
      if(d>maxRel)maxRel=d;
      if(Math.abs(num-ga[i])>maxAbs){maxAbs=Math.abs(num-ga[i]);wi=i;worst=num;}
      const sc=Math.abs(num-ga[i])/(1+Math.abs(num)+Math.abs(ga[i]));if(sc>maxScaled)maxScaled=sc;
    }
    console.log(JSON.stringify({arch:"io-only-ad-JS-ref",gradcheck:true,mode:labeled?"labeled":"io-only",ns,base_loss:base,max_rel_err:maxRel,max_abs_err:maxAbs,max_scaled_err:maxScaled,worst_i:wi,worst_num:worst,tolerance:"max_abs<1e-6 && max_scaled<1e-3",pass:isFinite(base)&&maxAbs<1e-6&&maxScaled<1e-3}));
  }
  process.exit(0);
}
if(parityN>0){
  const s0=performance.now();for(let e=0;e<parityN;e++)trainEpoch(n,lr);
  const sec=(performance.now()-s0)/1000;
  console.log(JSON.stringify({arch:"io-only-ad-JS-ref",parity:true,mode:labeled?"labeled":"io-only",slice_epochs:parityN,planned_epochs:epochs,sec_measured:sec,projected_total_sec:sec*epochs/parityN,params:NPAR,n_ex:n,runtime_class:process.env.PARITY_RUNTIME||"R2 GH-JS"}));
}else{
  let lastLoss=0;for(let e=0;e<epochs;e++)lastLoss=trainEpoch(n,lr);
  console.log(JSON.stringify({arch:"io-only-ad-JS-ref",mode:labeled?"labeled":"io-only",epochs,n_ex:n,seed,final_loss:lastLoss,sec:(performance.now()-t0)/1000}));
}
