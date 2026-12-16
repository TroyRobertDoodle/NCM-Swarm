const el=id=>document.getElementById(id)
let cases=[],index=0,seed=81729,last=null
const cells=Array.from({length:81},(_,i)=>{
 const c=document.createElement('input')
 c.setAttribute('aria-label','Row '+(1+Math.floor(i/9))+' column '+(1+i%9))
 c.inputMode='numeric';c.className='cell';c.autocomplete='off'
 c.onfocus=()=>c.select()
 c.oninput=()=>{
  const v=c.value.replace(/[^0-9]/g,'').slice(-1)
  c.className='cell';c.value=v==='0'?'':v
  reset();custom()
  el('board').value=cells.map(x=>x.value||'0').join('')
  if(c.value&&i<80)cells[i+1].focus()
 }
 el('grid').appendChild(c)
 return c
})
function reset(){
 last=null
 for(const c of cells)if(c.classList.contains('solved')){c.className='cell';c.value=''}
 el('status').className='';el('status').textContent='Ready'
 for(const id of ['ms','count','steps'])el(id).textContent='—'
 el('stages').replaceChildren();el('verdict').textContent='Run a puzzle to see each stage.';el('save').hidden=true
}
function custom(){seed=81729;el('example').textContent='Custom board'}
function display(s){
 reset()
 const digits=s.replace(/\s/g,'').replaceAll('.','0')
 cells.forEach((c,i)=>c.value=/^[1-9]$/.test(digits[i])?digits[i]:'')
}
function load(){
 const p=cases[index];seed=p.seed;el('example').textContent='Board #'+p.index
 el('board').value=p.board;display(p.board)
}
function hint(){
 const m=el('mode').value
 el('cap').disabled=m==='classical'
 el('hint').textContent=m==='classical'?'Minimum remaining values search with 256 assignment attempts.':m==='hybrid'?'After one failure, try two 64-assignment repairs before neural retries.':+el('cap').value===1?'Single NCM pass. No retries.':'Stop at the first batch with a verified solution. Otherwise abstain.'
}
function busy(b){
 document.querySelectorAll('button,input,select').forEach(x=>x.disabled=b)
 if(!b)hint()
}
function error(e){
 el('status').className='error';el('status').textContent='Error';el('verdict').textContent=e.message
}
el('next').onclick=()=>{index=(index+1)%cases.length;load()}
el('board').oninput=()=>{custom();display(el('board').value)}
el('clear').onclick=()=>{custom();el('board').value='';display('');cells[0].focus()}
el('mode').onchange=el('cap').onchange=()=>{reset();hint()}
el('go').onclick=async()=>{
 reset();busy(true);el('status').textContent='Running…';el('verdict').textContent='Waiting for local inference…'
 const req={board:el('board').value,seed,mode:el('mode').value,cap:+el('cap').value}
 try{
  const res=await fetch('/api/solve',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(req)})
  const x=await res.json()
  if(!res.ok)throw Error(x.error)
  last={request:req,result:x}
  el('status').textContent=x.solved?'Verified':'Abstained'
  el('ms').textContent=x.ms.toFixed(1)+' ms';el('steps').textContent=x.stages.length;el('count').textContent=x.candidates
  if(x.answer)cells.forEach((c,i)=>{if(!c.value){c.value=x.answer[i];c.className='cell solved'}})
  for(const s of x.stages){
   const row=document.createElement('div');row.className='stage'+(s.verified?' pass':'')
   const name={identity:'Original',symmetry:'Symmetry',varied_soft:'Varied soft',soft_hard:'Soft / hard',guided_repair:'Guided repair',unguided_repair:'Unguided repair',classical:'Classical'}[s.strategy]
   for(const val of [name+(s.width?' × '+s.width:' · '+s.nodes+' tries'),s.verified?'Passed':'Failed',s.ms.toFixed(1)+' ms']){
    const span=document.createElement('span');span.textContent=val;row.appendChild(span)
   }
   el('stages').appendChild(row)
  }
  el('verdict').textContent=x.solved?'All clues and 27 units verified.':'Budget exhausted. No verified answer.'
  el('save').hidden=false
 }catch(e){error(e)}finally{busy(false)}
}
el('save').onclick=()=>{
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([JSON.stringify(last,null,2)],{type:'application/json'}))
 a.download='ncm-'+last.result.mode+'-'+last.result.seed+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
busy(true)
Promise.all(['/api/info','/examples.json'].map(u=>fetch(u).then(r=>r.json()))).then(([info,examples])=>{
 el('chip').textContent=(info.gpu||info.device.toUpperCase())+' · '+info.precision.toUpperCase()
 cases=examples;load();busy(false)
}).catch(error)
