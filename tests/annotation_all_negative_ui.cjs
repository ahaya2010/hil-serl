// Execute the shipped page's handlers with a minimal DOM; no production labels.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
class Element {
  constructor(){this.value='';this.checked=false;this.disabled=false;this.dataset={};this.style={};this.children=[];}
  append(x){this.children.push(x);}
  replaceChildren(...x){this.children=x;}
  insertRow(){const x=new Element();this.append(x);return x;}
  insertCell(){const x=new Element();this.append(x);return x;}
  removeAttribute(){}
}
const elements = new Map();
const context = vm.createContext({
  document:{getElementById(id){if(!elements.has(id))elements.set(id,new Element());return elements.get(id);},createElement(){return new Element();}},
  window:{addEventListener(){}},confirm:()=>true,alert:()=>{},setTimeout,clearTimeout,
});
const html = fs.readFileSync('scripts/luoshi_reward_annotate.html','utf8');
vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1].replace(/refresh\(\);\s*$/, ''), context);
const run = code => vm.runInContext(code, context);
run(`data=[{id:'failure',name:'failure',steps:5,mode:'online',outcome:'failure',data_version:'insertion-v5-test',annotated:false,annotation:null,revision:null,image_keys:['wrist_left']}];
for(const id of ['source','progress','outcome'])el(id).value='all';
el('episodes').value='failure';select();`);
assert.equal(run("el('single').checked"), false);
assert.equal(run("el('noinsertions').checked"), false); // Failure is not an automatic frame label.
run("start=2;end=null;el('noinsertions').checked=true;el('noinsertions').onchange();");
assert.equal(run('start===null&&end===null&&ranges.length===0'), true);
assert.equal(run("el('start').disabled&&el('single').disabled"), true);
assert.equal(run("el('save').disabled"), true); // Explicit review confirmation remains required.
run("el('complete').checked=true;el('complete').onchange();");
assert.equal(run("el('save').disabled"), false);
assert.match(run("el('status').textContent"), /全部负样本/);
// Replacing existing intervals is explicit, cancellable, and initially only a draft.
run("el('noinsertions').checked=false;ranges=[{start:2,end:5,label:'inserted'}];showRanges();");
context.confirm=()=>false;
run("el('allnegative').onclick();");
assert.equal(run('ranges.length'),1);
assert.equal(run("el('noinsertions').checked"),false);
context.confirm=()=>true;
run("el('allnegative').onclick();el('complete').checked=true;el('complete').onchange();");
let payload;
context.fetch=async(url,options)=>{
  assert.equal(url,'/annotations');payload=JSON.parse(options.body);
  return {ok:true,json:async()=>({saved:true,revision:'test-revision',annotation:{ranges:payload.ranges,no_insertions:payload.no_insertions}})};
};
(async()=>{
  await run("el('save').onclick()");
  assert.deepEqual(payload.ranges,[]);
  assert.equal(payload.no_insertions,true);
  assert.equal(payload.complete,true);
  assert.equal(run('current.annotated'),true);
  assert.match(run('savedText(current)'),/全部负样本/);
  run('select()'); // Reloading the saved entry must preserve all-negative and lock edits.
  assert.equal(run("el('noinsertions').checked&&el('allnegative').disabled"),true);
  assert.equal(run('ranges.length'),0);
  console.log('All-negative UI transitions and save payload passed');
})().catch(error=>{console.error(error);process.exitCode=1;});
