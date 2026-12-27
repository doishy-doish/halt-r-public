// l9_judge.mjs — substrate-agnostic L9 judge (HR1119 slate build 0).
// Generates frozen case streams per task and scores candidate prediction files
// into the shared row schema: {arch,task,W,n,exact,cell,seq_hops,op_count,
// active_frac_end,closure_cert}.
// Tasks: aligned (strip subtraction, sign), unaligned (la!=lb independent lengths),
// mult (schoolbook product digits). Digits are LSB-first arrays.
// Candidate preds JSON: [{case_id, digits:[...], neg:(0|1, aligned only),
//   hops, op_count, active_frac_end, closure_cert}] — missing fields -> null.
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
export function genCases(task,W,n,seed){
  const rng=mulberry32(seed);
  const cases=[];
  for(let c=0;c<n;c++){
    if(task==='aligned'){
      const a=[],b=[];
      for(let j=0;j<W;j++){a.push(Math.floor(rng()*10));b.push(Math.floor(rng()*10));}
      cases.push({case_id:c,a,b,la:W,lb:W});
    } else if(task==='unaligned'){
      const la=Math.max(1,W-3+Math.floor(rng()*4));
      const lb=Math.max(1,W-3+Math.floor(rng()*4));
      const a=[],b=[];
      for(let j=0;j<la;j++)a.push(Math.floor(rng()*10));
      for(let j=0;j<lb;j++)b.push(Math.floor(rng()*10));
      cases.push({case_id:c,a,b,la,lb});
    } else if(task==='mult'){
      const a=[],b=[];
      for(let j=0;j<W;j++){a.push(Math.floor(rng()*10));b.push(Math.floor(rng()*10));}
      cases.push({case_id:c,a,b,la:W,lb:W});
    } else throw new Error('unknown task '+task);
  }
  return cases;
}
export function oracleTarget(task,cs){
  const {a,b}=cs;
  if(task==='mult'){
    const W=a.length;
    const prod=new Array(2*W).fill(0);
    for(let i=0;i<W;i++)for(let j=0;j<W;j++)prod[i+j]+=a[i]*b[j];
    let carry=0;const dig=[];
    for(let i=0;i<2*W;i++){const v=prod[i]+carry;dig.push(v%10);carry=Math.floor(v/10);}
    while(carry>0){dig.push(carry%10);carry=Math.floor(carry/10);}
    while(dig.length>1&&dig[dig.length-1]===0)dig.pop();
    return {digits:dig,neg:0};
  }
  // subtraction a-b with independent lengths (pad zeros)
  const W=Math.max(a.length,b.length);
  const dig=[];let bin=0;
  for(let i=0;i<W;i++){
    const ai=i<a.length?a[i]:0, bi=i<b.length?b[i]:0;
    let d=ai-bin-bi;
    if(d<0){d+=10;bin=1;}else bin=0;
    dig.push(d);
  }
  return {digits:dig,neg:bin};
}
function trim(d){const o=d.slice();while(o.length>1&&o[o.length-1]===0)o.pop();return o;}
export function score(task,W,cases,preds,arch){
  const byId=new Map();
  for(const p of preds)byId.set(p.case_id,p);
  let exactN=0,cellOK=0,cellTot=0;
  let hops=null,ops=null,af=null,cert=null;
  for(const cs of cases){
    const tgt=oracleTarget(task,cs);
    const p=byId.get(cs.case_id);
    if(!p)continue;
    const pd=trim(p.digits||[]);
    const td=trim(tgt.digits);
    const L=Math.max(pd.length,td.length);
    let ok=(p.neg??tgt.neg)===tgt.neg;
    for(let i=0;i<L;i++){
      cellTot++;
      if((pd[i]||0)===(td[i]||0))cellOK++; else ok=0;
    }
    if(ok)exactN++;
    if(p.hops!=null)hops=p.hops;
    if(p.op_count!=null)ops=p.op_count;
    if(p.active_frac_end!=null)af=p.active_frac_end;
    if(p.closure_cert!=null)cert=p.closure_cert;
  }
  const n=cases.length;
  return {arch:arch||'unknown',task,W,n,exact:n?exactN/n:0,cell:cellTot?cellOK/cellTot:0,
    seq_hops:hops,op_count:ops,active_frac_end:af,closure_cert:cert||'NONE'};
}
export function scoreboard(rows){
  return rows.map(r=>[r.arch,r.task,'W'+r.W,'n='+r.n,'exact='+r.exact.toFixed(4),'cell='+r.cell.toFixed(4),
    'hops='+(r.seq_hops??'-'),'ops='+(r.op_count??'-'),'af='+(r.active_frac_end??'-'),'cert='+r.closure_cert].join(' ')).join('\n');
}
if(typeof process!=='undefined'&&process.argv&&process.argv[1]&&process.argv[1].endsWith('l9_judge.mjs')){
  const fsx=await import('fs');
  const args=process.argv.slice(2);
  const get=(k,d)=>{const i=args.indexOf(k);return i>=0?args[i+1]:d;};
  const task=get('--task','aligned'),W=parseInt(get('--W','100')),n=parseInt(get('--n','20')),
        seed=parseInt(get('--seed','4242')),predsFile=get('--preds',''),arch=get('--arch','candidate');
  const cases=genCases(task,W,n,seed);
  if(args.includes('--selftest')){
    const hopsFor=w=>{let h=0,nn=1;while(nn<w){nn*=2;h++;}return 2*h+1;};
    const mk=(t2,w2,s2)=>{const cs2=genCases(t2,w2,20,s2);
      const oP=cs2.map(cs=>{const t=oracleTarget(t2,cs);return {case_id:cs.case_id,digits:t.digits,neg:t.neg,hops:hopsFor(w2),op_count:null,active_frac_end:null,closure_cert:'SAMPLED'};});
      const zP=cs2.map(cs=>{const t=oracleTarget(t2,cs);return {case_id:cs.case_id,digits:t.digits.map(()=>0),neg:0};});
      return {oracle:score(t2,w2,cs2,oP,'oracle'),zeros:score(t2,w2,cs2,zP,'zeros')};};
    const rows={alignedW100:mk('aligned',100,4242),alignedW1000:mk('aligned',1000,4242),unalignedW50:mk('unaligned',50,4242),multW8:mk('mult',8,4242),multW16:mk('mult',16,4242)};
    const cs0=genCases('aligned',100,20,4242);
    const p7=cs0.map(cs=>{const t=oracleTarget('aligned',cs);return {case_id:cs.case_id,digits:t.digits,neg:t.neg,hops:7,op_count:42};});
    const pass=score('aligned',100,cs0,p7,'passthrough');
    console.log(JSON.stringify({rows,passthrough:{seq_hops:pass.seq_hops,op_count:pass.op_count,exact:pass.exact}},null,1));
    process.exit(0);
  }
  const preds=predsFile?JSON.parse(fsx.readFileSync(predsFile,'utf8')):[];
  const row=score(task,W,cases,preds,arch);
  console.log(JSON.stringify(row,null,1));
}
