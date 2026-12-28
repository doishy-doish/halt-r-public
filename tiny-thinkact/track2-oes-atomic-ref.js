// HR1183 Shot 2 faithful JS reference mirror of track2-oes-atomic.c (F-09 same-host pair).
// Atomic grammar only; zero pre-baked macros; identical enumeration order and verifier scopes.
const fs = require('fs');
const MAXL=8, NR=1878, NW=Math.ceil(NR/32), CALL_BRICK=2*MAXL, PROBE=32;
const VAN=['r','k','delta','m','la','lb','0','1'];
const VOPN=['+','-','*','min','max'];
const BOPN=['<','<=','=='];
const TM=['read_ctrl','read_a','read_b'];
let pairPct=100, out='scratch/halt-r/track2-oes-atomic-ref.json';
for(let i=2;i<process.argv.length;i++){
  if(process.argv[i]==='--parity') pairPct=+process.argv[++i];
  else if(process.argv[i]==='--out') out=process.argv[++i];
}
const t0=performance.now(); const now=()=>(performance.now()-t0)/1000;
function progCount(src,k,m,delta,la,lb){const L=Math.max(la,lb),slen=src===0?la:lb;return delta>=0&&delta+m<=L&&k+m<=slen;}
function exactPtr(src,k,m,delta,la,lb,r){const j=r-delta;if(j>=0&&j<m){const len=src===0?la:lb;if(k+j<len)return src*MAXL+k+j;}return CALL_BRICK;}
const RCtx=[], WANT=new Int16Array(NR); let NRows=0;
const WIT=[[0,1,2,1],[1,2,2,2],[0,3,2,0],[1,0,2,3],[0,2,1,4],[1,4,2,1],[0,0,2,2],[1,1,1,5]];
for(const [src,k,m,delta] of WIT) for(let la=1;la<=MAXL;la++) for(let lb=1;lb<=MAXL;lb++){
  if(la===lb||!progCount(src,k,m,delta,la,lb))continue;
  const L=Math.max(la,lb);
  for(let r=0;r<L;r++){RCtx.push({r,k,delta,m,la,lb,src});WANT[NRows]=exactPtr(src,k,m,delta,la,lb,r);NRows++;}
}
function keyOf(a){let h1=2166136261>>>0,h2=4294967291>>>0;for(let i=0;i<a.length;i++){const v=a[i];h1=Math.imul(h1^v,16777619)>>>0;h2=Math.imul(h2^((v<<3)|(v>>>13)),2246822519)>>>0;}return h1.toString(16)+'-'+h2.toString(16);}
const V=[], hmV=new Map();
function evalVal(e,c){
  if(e.depth===0){switch(e.a){case 0:return c.r;case 1:return c.k;case 2:return c.delta;case 3:return c.m;case 4:return c.la;case 5:return c.lb;case 6:return 0;default:return 1;}}
  const x=evalVal(V[e.a],c), y=evalVal(V[e.b],c);
  switch(e.op){case 0:return x+y;case 1:return x-y;case 2:return x*y;case 3:return x<y?x:y;default:return x>y?x:y;}
}
const cmpStr=(a,b)=>a<b?-1:(a>b?1:0);
function addVal(name,depth,ops,a,b,op){
  const e={name,depth,ops,op,a,b,sig:new Int16Array(NR)};
  for(let i=0;i<NR;i++) e.sig[i]=evalVal(e,RCtx[i]);
  const k=keyOf(e.sig);
  if(hmV.has(k)){const id=hmV.get(k),e0=V[id];if(ops<e0.ops||(ops===e0.ops&&cmpStr(name,e0.name)<0))V[id]=e;return id;}
  const id=V.length;V.push(e);hmV.set(k,id);return id;
}
const B=[], hmB=new Map();
function evalBool(e,c){
  if(e.depth===1){const x=evalVal(V[e.a],c),y=evalVal(V[e.b],c);return e.op===0?x<y:(e.op===1?x<=y:x===y);}
  if(e.op===3)return !evalBool(B[e.a],c);
  const x=evalBool(B[e.a],c),y=evalBool(B[e.b],c);return e.op===0?(x&&y):(x||y);
}
function addBool(name,depth,ops,a,b,op){
  const e={name,depth,ops,op,a,b,sig:new Uint32Array(NW)};
  for(let i=0;i<NR;i++) if(evalBool(e,RCtx[i])) e.sig[i>>5]|=(1<<(i&31));
  const k=keyOf(e.sig);
  if(hmB.has(k)){const id=hmB.get(k),e0=B[id];if(ops<e0.ops||(ops===e0.ops&&cmpStr(name,e0.name)<0))B[id]=e;return id;}
  const id=B.length;B.push(e);hmB.set(k,id);return id;
}
const P=[], hmP=new Map();
function evalPtr(e,c){
  if(e.tape===3)return CALL_BRICK;
  const idx=evalVal(V[e.valIdx],c);
  if(idx<0||idx>=MAXL)return CALL_BRICK;
  return e.tape===0?c.src*MAXL+idx:(e.tape===2?MAXL+idx:idx);
}
function addPtr(name,depth,ops,valIdx,tape){
  const e={name,depth,ops,tape,valIdx,sig:new Int16Array(NR)};
  for(let i=0;i<NR;i++) e.sig[i]=evalPtr(e,RCtx[i]);
  const k=keyOf(e.sig);
  if(hmP.has(k)){const id=hmP.get(k),e0=P[id];if(ops<e0.ops||(ops===e0.ops&&cmpStr(name,e0.name)<0))P[id]=e;return id;}
  const id=P.length;P.push(e);hmP.set(k,id);return id;
}
const atomId=[]; for(let a=0;a<8;a++) atomId[a]=addVal(VAN[a],0,0,a,0,0);
for(let a=0;a<8;a++)for(let b=0;b<8;b++)for(let op=0;op<5;op++)
  addVal(`(${VAN[a]}${VOPN[op]}${VAN[b]})`,1,1,atomId[a],atomId[b],op);
const nD1=V.length;
for(let a=0;a<8;a++)for(let j=8;j<nD1;j++)for(let op=0;op<5;op++)for(let dir=0;dir<2;dir++)
  addVal(dir===0?`(${VAN[a]}${VOPN[op]}${V[j].name})`:`(${V[j].name}${VOPN[op]}${VAN[a]})`,2,2,dir===0?atomId[a]:j,dir===0?j:atomId[a],op);
const nSmall=V.length;
for(let i=0;i<nSmall;i++)for(let j=0;j<nSmall;j++){
  if(V[i].depth+V[j].depth>1)continue;
  for(let op=0;op<3;op++) addBool(`(${V[i].name}${BOPN[op]}${V[j].name})`,1,1+V[i].ops+V[j].ops,i,j,op);
}
const nAtomB=B.length;
for(let i=0;i<nAtomB;i++)for(let j=0;j<nAtomB;j++){
  if(B[i].ops+B[j].ops+1>4)continue;
  addBool(`(${B[i].name}&&${B[j].name})`,2,B[i].ops+B[j].ops+1,i,j,0);
  addBool(`(${B[i].name}||${B[j].name})`,2,B[i].ops+B[j].ops+1,i,j,1);
}
for(let i=0;i<nAtomB;i++){ if(B[i].ops+1>4)continue; addBool(`(!${B[i].name})`,2,B[i].ops+1,i,0,3); }
addPtr('call_brick()',0,0,0,3);
for(let i=0;i<V.length;i++)for(let t=0;t<3;t++) addPtr(`${TM[t]}(${V[i].name})`,V[i].depth+1,V[i].ops+1,i,t);
const tBuild=now()-t0, tSearchStart=now();
const stride=pairPct>0?Math.floor(100/pairPct):1;
const perfect=[];
for(let ti=0;ti<P.length;ti++){
  const ts=P[ti].sig;
  for(let ei=0;ei<P.length;ei++){
    if(ti===ei)continue;
    if(pairPct>0&&((ti*P.length+ei)%stride)!==0)continue;
    const es=P[ei].sig; let ok=true;
    for(let i=0;i<PROBE;i++){if(WANT[i]!==ts[i]&&WANT[i]!==es[i]){ok=false;break;}}
    if(!ok)continue;
    const bits=new Uint32Array(NW);
    for(let i=0;i<NR;i++) if(ts[i]!==es[i]&&WANT[i]===ts[i]) bits[i>>5]|=(1<<(i&31));
    const ci=hmB.get(keyOf(bits)); if(ci===undefined)continue;
    const cs=B[ci].sig; let good=true;
    for(let i=0;i<NR;i++){const q=(cs[i>>5]>>>(i&31)&1)?ts[i]:es[i];if(q!==WANT[i]){good=false;break;}}
    if(!good)continue;
    perfect.push({c:ci,t:ti,e:ei,ops:B[ci].ops+P[ti].ops+P[ei].ops});
  }
}
perfect.sort((a,b)=>a.ops-b.ops||cmpStr(B[a.c].name,B[b.c].name)||cmpStr(P[a.t].name,P[b.t].name)||cmpStr(P[a.e].name,P[b.e].name));
const tSearch=now()-tSearchStart, tTotal=now()-t0;
const CT=[[0,0,2],[0,1,2],[0,2,2]];
const cmpCls=(a,b)=>b>a?0:(b===a?1:2);
function arithDigits(A,B,la,lb,L){const D=new Uint8Array(L);let s=1;for(let r=0;r<L;r++){const av=r<la?A[r]:0,bv=r<lb?B[r]:0,borrow=s===0?1:0;let d=av-bv-borrow;if(d<0)d+=10;D[r]=d;s=CT[s][cmpCls(av,bv)];}return {D,neg:s};}
function payloadTarget(src,k,m,delta,A,B,la,lb,D,r){const j=r-delta;if(j>=0&&j<m){const S=src===0?A:B,len=src===0?la:lb;if(k+j<len)return S[k+j];}return D[r];}
function ptrOracle(src,k,m,delta,la,lb,r){
  const j=r-delta; if(j>=0&&j<m){const len=src===0?la:lb;if(k+j<len)return {bank:src,off:k+j};}
  return null;
}
function progBankOff(pr,c){
  if(!evalBool(B[pr.c],c))return null;
  const pe=P[pr.t];
  if(pe.tape===3)return null;
  const idx=evalVal(V[pe.valIdx],c);
  if(idx<0||idx>=100000)return null;
  return pe.tape===0?{bank:c.src,off:idx}:(pe.tape===2?{bank:1,off:idx}:{bank:0,off:idx});
}
function patternFill(A,B,la,lb,pat,delta,m){const L=Math.max(la,lb);for(let i=0;i<L;i++){
  if(pat===0){A[i]=0;B[i]=0;} else if(pat===1){A[i]=9;B[i]=9;}
  else if(pat===2){A[i]=i%10;B[i]=9-(i%10);}
  else if(pat===3){if(i>=delta-10&&i<delta+m+10){A[i]=0;B[i]=9;}else{A[i]=(i*7+3)%10;B[i]=(i*3+1)%10;}}
  else {A[i]=(i*13+5)%10;B[i]=(i*11+7)%10;}
}}
function blank(){return {ptr:0,ptrOk:0,routedDigit:0,seq:0,seqOk:0,payload:0,payloadOk:0,arith:0,arithOk:0,spill:0,spillOk:0};}
function accumVer(v,pr,src,k,m,delta,la,lb,pat){
  const L=Math.max(la,lb),A=new Uint8Array(L),Bu=new Uint8Array(L); patternFill(A,Bu,la,lb,pat,delta,m);
  const {D}=arithDigits(A,Bu,la,lb,L);
  for(let r=0;r<L;r++){
    const c={r,k,delta,m,la,lb,src};
    const q=progBankOff(pr,c), want=ptrOracle(src,k,m,delta,la,lb,r);
    v.ptr++; if((!q&&!want)||(q&&want&&q.bank===want.bank&&q.off===want.off))v.ptrOk++;
    if(q){const len=q.bank===0?la:lb;if(q.off<len)v.routedDigit+=10;}
    let val=D[r]; if(q){const len=q.bank===0?la:lb;if(q.off<len)val=q.bank===0?A[q.off]:Bu[q.off];}
    const tw=payloadTarget(src,k,m,delta,A,Bu,la,lb,D,r), inWin=(r>=delta&&r<m+delta);
    const spill=(pat===3&&r>=delta-10&&r<delta+m+10&&r>0&&D[r-1]!==D[r]);
    if(spill){v.spill++;if(val===tw)v.spillOk++;}
    if(val===tw){v.seqOk++;if(inWin)v.payloadOk++;else v.arithOk++;}
    v.seq++; if(inWin)v.payload++; else v.arith++;
  }
}
const Vb=blank(),Bb=blank(),Cb=blank();
if(pairPct===100&&perfect.length>0){
  const pr=perfect[0];
  for(let src=0;src<2;src++)for(let k=0;k<MAXL;k++)for(let m=1;m<=2;m++)for(let delta=0;delta<MAXL;delta++)
    for(let la=1;la<=MAXL;la++)for(let lb=1;lb<=MAXL;lb++){
      if(la===lb||!progCount(src,k,m,delta,la,lb))continue;
      for(let pat=0;pat<3;pat++) accumVer(Vb,pr,src,k,m,delta,la,lb,pat);
    }
  const LAS=[500,999,1000],KS=[0,7,100],DS=[0,5,50],DN=[-1,-7,-50];
  for(let src=0;src<2;src++)for(const la of LAS)for(const lb of LAS){
    if(la===lb)continue;
    for(const k of KS)for(const delta of DS){
      if(!progCount(src,k,m50(),delta,la,lb))continue;
      for(let pat=0;pat<5;pat++) accumVer(Bb,pr,src,k,50,delta,la,lb,pat);
    }
    for(const k of KS)for(const delta of DN){
      const slen=src===0?la:lb; if(k+50>slen)continue;
      for(let pat=0;pat<5;pat++) accumVer(Cb,pr,src,k,50,delta,la,lb,pat);
    }
  }
}
function m50(){return 50;}
function frac(v){const x=v.split('/');return `${x[0]}/${x[1]}`;}
const pass=(pairPct===100&&perfect.length>0&&
  Vb.ptr===Vb.ptrOk&&Vb.seq===Vb.seqOk&&Vb.payload===Vb.payloadOk&&Vb.arith===Vb.arithOk&&
  Bb.ptr===Bb.ptrOk&&Bb.seq===Bb.seqOk&&Bb.payload===Bb.payloadOk&&Bb.arith===Bb.arithOk&&
  Cb.ptr===Cb.ptrOk&&Cb.seq===Cb.seqOk&&Cb.payload===Cb.payloadOk&&Cb.arith===Cb.arithOk);
const champion=perfect.length?{cond:B[perfect[0].c].name,T:P[perfect[0].t].name,E:P[perfect[0].e].name,ops:perfect[0].ops}:null;
const res={arch:'track2-oes-atomic-JS-ref',runtime_class:'R2 GH-JS',pairPct,
  grammar:{valAtoms:VAN,valOps:VOPN,boolOps:['<','<=','==','&&','||','!'],tape:['read_ctrl','read_a','read_b','call_brick'],program:'if(cond,T,E)',bounds:'value<=2ops, bool<=4ops, W<=8'},
  witnessRows:NRows,valClasses:V.length,boolClasses:B.length,ptrClasses:P.length,distinctWitnessPerfect:perfect.length,
  timings:{buildSec:tBuild,searchSec:tSearch,totalSec:tTotal,projected_total_sec:tBuild+tSearch*(pairPct>0?100/pairPct:1)},
  champion,
  scopeA_exhaustive_W8:{ptr:frac(`${Vb.ptrOk}/${Vb.ptr}`),seq:frac(`${Vb.seqOk}/${Vb.seq}`),payload:frac(`${Vb.payloadOk}/${Vb.payload}`),arith:frac(`${Vb.arithOk}/${Vb.arith}`)},
  scopeB_largeW1000_m50_deltaPos:{ptr:frac(`${Bb.ptrOk}/${Bb.ptr}`),seq:frac(`${Bb.seqOk}/${Bb.seq}`),payload:frac(`${Bb.payloadOk}/${Bb.payload}`),arith:frac(`${Bb.arithOk}/${Bb.arith}`)},
  scopeC_largeW1000_m50_deltaNeg:{ptr:frac(`${Cb.ptrOk}/${Cb.ptr}`),seq:frac(`${Cb.seqOk}/${Cb.seq}`),payload:frac(`${Cb.payloadOk}/${Cb.payload}`),arith:frac(`${Cb.arithOk}/${Cb.arith}`),borrowSpillover:frac(`${Cb.spillOk}/${Cb.spill}`)},
  verdict:pass?'PASS_EXHAUSTIVE_CERT':'FAIL_OR_SLICE'};
fs.writeFileSync(out,JSON.stringify(res,null,2)+'\n');
console.log(`DONE val=${V.length} bool=${B.length} ptr=${P.length} perfect=${perfect.length} totalSec=${tTotal.toFixed(4)} verdict=${res.verdict}`);
