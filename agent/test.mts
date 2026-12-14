import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {once} from 'node:events';
import {mkdtempSync,readFileSync} from 'node:fs';
import {execFileSync} from 'node:child_process';
import {explicitMarkers,strip,run,originalSystem} from './perfect.mts';

const marker='[ANSWER_LEAKAGE_DETECTED]';
const system={role:'system',content:'hidden'};
const user={role:'user',content:'public'};
const call=(id:string)=>({id,type:'function',function:{name:'list_tables',arguments:'{}'}});
const result=(id:string,text:string)=>({role:'tool',tool_call_id:id,content:text});
const action=(...ids:string[])=>({role:'assistant',content:'',tool_calls:ids.map(call)});

test('remove precisely the blocked pair; restore original prompts and preserve source',()=>{
  const src=[system,user,action('a','b'),result('a',marker),result('b','OK')];
  assert.deepEqual(strip(src,new Set(['a']),'original'),[
    {role:'system',content:'original'},user,action('b'),result('b','OK')]);
  assert.equal(src[0].content,'hidden');
  assert.deepEqual(strip([system,user,action('a'),result('a',marker)],new Set(['a']),'original').slice(1),[user]);
});

test('malformed pairing and unverified removals fail closed',()=>{
  for(const parts of [[action('a')],[result('a','OK')],[action('a','a'),result('a','OK')],
    [action('a'),result('a',marker)],[action('a'),user,result('a','OK')]]){
    assert.throws(()=>strip([system,user,...parts],new Set(),'original'));
  }
  assert.throws(()=>strip([system,user,action('a'),result('a','OK')],new Set(['a']),'original'));
  assert.throws(()=>strip([system,user],new Set(['x']),'original'));
});

test('replay restores the historical system and rejects unknown injections',()=>{
  const historical={role:'system',content:'Older prompt\nPrivate reference SQL for this training example. Guidance.\nSELECT 2'};
  assert.equal(originalSystem([historical,user]),'Older prompt');
  assert.throws(()=>originalSystem([system,user]),/unknown pilot/);
});

test('screen both assistant fields, not tool observations',()=>{
  assert.equal(explicitMarkers([{role:'assistant',reasoning_content:'Private reference'},
    {role:'assistant',content:'given SQL'},result('x','reference SQL')]),2);
});

test('only training tasks can enter answer-guided collection',async()=>{
  await assert.rejects(run({id:'dev-42',reference:'SELECT 1'},'/tmp'),/training task/);
});

test('real Pi hook, simultaneous calls, causal edits and SQLite execution with scripted local responses',async t=>{
  const dir=mkdtempSync('/tmp/datarsi-qa-');
  execFileSync('python3',['-c',`import sqlite3
db=sqlite3.connect('/db/qa.sqlite')
db.executescript("CREATE TABLE hidden_tab(col INT);INSERT INTO hidden_tab VALUES(3);")`]);
  let turn=0;
  const edits:any[]=[];
  const keywordSources:string[]=[];
  const plans=[
    [['list_tables',{}],['describe_table',{tables:['hidden_tab']}]],
    [['describe_table',{tables:['hidden_tab']}]],
    [['execute_sql',{sql:'SELECT col FROM hidden_tab'}]]
  ];
  const server=createServer(async(req,res)=>{
    let body='';for await(const part of req)body+=part;
    const payload=JSON.parse(body);
    if(!payload.stream){
      const input=JSON.parse(payload.messages[1].content);
      let value;
      if(typeof input==='string'){
        keywordSources.push(input);
        value={keys:['hidden_tab','col'].filter(k=>input.includes(k))};
      }else{
        edits.push(input);
        value=Object.fromEntries(Object.keys(payload.response_format.json_schema.schema.properties)
          .map(k=>[k,input.current[k]==='initial note'?'cleaned note':'KEEP']));
      }
      res.setHeader('content-type','application/json');
      res.end(JSON.stringify({choices:[{message:{content:JSON.stringify(value)},finish_reason:'stop'}]}));
      return;
    }
    const i=turn++;
    const tools=plans[i]?.map(([name,args],j)=>({index:j,id:'call_'+i+'_'+j,type:'function',
      function:{name,arguments:JSON.stringify(args)}}));
    const delta=tools?{role:'assistant',content:i===0?'initial note':'check',tool_calls:tools}:
      {role:'assistant',content:'SELECT col FROM hidden_tab'};
    res.setHeader('content-type','text/event-stream');
    for(const [d,finish] of [[delta,null],[{},tools?'tool_calls':'stop']]){
      const chunk={id:'mock-'+i,object:'chat.completion.chunk',created:1,model:'base',
        choices:[{index:0,delta:d,finish_reason:finish}]};
      res.write('data: '+JSON.stringify(chunk)+'\n\n');
    }
    res.end('data: [DONE]\n\n');
  });
  server.listen(8000,'127.0.0.1');await once(server,'listening');
  t.after(()=>{server.closeAllConnections();server.close();});
  await run({id:'train-42',db_id:'qa',question:'Return the value',evidence:'',
             reference:'SELECT col FROM hidden_tab'},dir);
  const read=(name:string)=>JSON.parse(readFileSync(dir+'/train-42.'+name+'.json','utf8'));
  const stats=read('stats');
  assert.equal(stats.executed,3);
  assert.equal(stats.blocked,1);
  assert.equal(stats.checksPassed,true);
  assert.equal(read('hook')[1].missing[0],'hidden_tab');
  assert.equal(read('hook')[2].missing.length,0);
  assert.ok(JSON.stringify(read('raw')).includes(marker));
  assert.ok(!JSON.stringify(read('clean')).includes(marker));
  assert.ok(!keywordSources[0].includes('hidden_tab'));
  assert.ok(!keywordSources.join(' ').includes(marker));
  assert.equal(edits.length,4);
  assert.deepEqual(edits[0].past.map((m:any)=>m.role),['system','user']);
  assert.equal(edits[1].past[2].content,'cleaned note');
  assert.ok(!JSON.stringify(edits[0]).includes('hidden_tab'));
  assert.ok(!JSON.stringify(edits).includes('Private reference'));
  assert.equal(read('clean').messages.filter((m:any)=>m.role==='tool').length,3);
  // The just-discovered table must be unknown again on the next task.
  turn=0;
  await run({id:'train-43',db_id:'qa',question:'Return the value',evidence:'',
             reference:'SELECT col FROM hidden_tab'},dir);
  const next=JSON.parse(readFileSync(dir+'/train-43.stats.json','utf8'));
  assert.equal(next.blocked,1);
  assert.equal(next.checksPassed,true);
});
