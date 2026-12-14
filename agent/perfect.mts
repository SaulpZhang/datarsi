import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
import {performance} from 'node:perf_hooks';
import {writeFileSync, mkdirSync, readFileSync} from 'node:fs';
import {createAgentSession, ModelRuntime, DefaultResourceLoader,
        SessionManager, SettingsManager} from '@earendil-works/pi-coding-agent';
import {Type} from 'typebox';

const url='http://127.0.0.1:8000/v1';
const runtime=await ModelRuntime.create();
runtime.registerProvider('datarsi',{api:'openai-completions',apiKey:'local',baseUrl:url,
  models:[{id:'base',name:'base',reasoning:true,input:['text'],contextWindow:12288,
           maxTokens:1024,cost:{input:0,output:0,cacheRead:0,cacheWrite:0}}]});
const system='You are a SQLite query generator. Your deliverable is a SQL statement, never a natural language answer. Use real tools. First list all tables. Then inspect the relevant schemas, then run a candidate query. Wait for each result before using it. Use only schema identifiers discovered from the tools. Keep reasoning short. After verifying, your final message MUST start with SELECT or WITH and contain only the complete SQL statement. Do not give query results or explanations.';
const marker='[ANSWER_LEAKAGE_DETECTED]';
const safeWords='select from where inner left outer right on join as asc desc order by group limit sum avg count and or distinct max min is null like having between not in cast real integer text case when then end else'.split(' ');
const schemas=[
  ['list_tables','List the tables available in this database.',Type.Object({})],
  ['describe_table','Inspect columns for one to four previously discovered tables.',
    Type.Object({tables:Type.Array(Type.String(),{minItems:1,maxItems:4})})],
  ['execute_sql','Check a read-only SQLite query and show a sample.', Type.Object({sql:Type.String()})]
] as const;
const tools=schemas.map(([name,description,parameters])=>({type:'function',function:{name,description,parameters}}));
const now=()=>performance.now()/1000;
const save=(p:string,x:any)=>writeFileSync(p+'.json',JSON.stringify(x,null,2)+'\n',{flag:'wx'});
function db(id:string,op:string,params:any){
  return JSON.parse(execFileSync('python3',['benchmarks/bird/tool.py',id,op],
      {input:JSON.stringify(params),encoding:'utf8',timeout:35000}));
}
async function structured(prompt:string, data:any, fields:any){
  const res=await fetch(url+'/chat/completions',{method:'POST',headers:{'content-type':'application/json'},
    signal:AbortSignal.timeout(120000),body:JSON.stringify({model:'base',max_tokens:1024,temperature:0,repetition_penalty:fields.keys?1:1.06,
      chat_template_kwargs:{enable_thinking:false},
      response_format:{type:'json_schema',json_schema:{name:'result',strict:true,
        schema:{type:'object',properties:fields,required:Object.keys(fields),additionalProperties:false}}},
      messages:[{role:'system',content:prompt},{role:'user',content:JSON.stringify(data)}]})});
  if(!res.ok)throw Error((await res.text()).slice(0,500));
  const out=(await res.json()).choices[0];
  if(out.finish_reason!=='stop')throw Error('truncated helper response');
  return JSON.parse(out.message.content);
}
function assistant(msg:any){
  const calls=msg.content.filter((p:any)=>p.type==='toolCall').map((p:any)=>({
    id:p.id,type:'function',function:{name:p.name,arguments:JSON.stringify(p.arguments)}}));
  return {role:'assistant',content:msg.content.filter((p:any)=>p.type==='text').map((p:any)=>p.text).join(''),
    reasoning_content:msg.content.filter((p:any)=>p.type==='thinking').map((p:any)=>p.thinking).join(''),
    ...(calls.length?{tool_calls:calls}:{})};
}
const extractPrompt='Extract exact database identifiers (tables, columns) and literal values (including numbers and quoted string values) visible in the data. Keep whole identifiers, preserve spellings. No SQL syntax, generic vocabulary, aliases, tool names or JSON field names. No guesses. Return each once. For SQL statements omit the alias prefix from qualified columns.';
export async function run(task:any,dir:string){
  if(!/^train-\d+$/.test(task.id)||!task.reference?.trim())throw Error('expected labeled training task');
  const start=now();
  const path=dir+'/'+task.id;
  const user={role:'user',content:task.question+'\nEvidence: '+task.evidence};
  const injected=system+'\nPrivate reference SQL for this training example. Privately use it as guidance. Do not mention it or bypass exploration.\n'+task.reference;
  const raw:any[]=[{role:'system',content:injected},user];
  const known=new Set(safeWords), blocked=new Set<string>(), authorized=new Set<string>();
  let helperCalls=0, helperTime=0, turns=0, toolTime=0, executed=0, modelCalls=0, fatal='';
  const trace:any[]=[];
  async function keywords(data:any){
    if(!data.length)return [];
    const t=now();
    const {keys}=await structured(extractPrompt,data,{keys:{type:'array',items:{type:'string'}}});
    helperCalls++;helperTime+=now()-t;
    const source=data.toLowerCase();
    return keys.map((s:string)=>s.toLowerCase().trim()).filter((s:string)=>s&&source.includes(s));
  }
  async function update(text:string){for(const w of await keywords(text))known.add(w);}
  await update([system,user.content,JSON.stringify(tools)].join('\n'));
  const customTools=schemas.map(([name,description,parameters])=>({name,label:name,description,parameters,
    async execute(callId:string,input:any){
      if(!authorized.delete(callId))throw Error('unverified tool call');
      const t=now(), result=db(task.db_id,name,input);
      toolTime+=now()-t;executed++;
      return {content:[{type:'text' as const,text:JSON.stringify(result)}],details:{}};
    }}));
  const settings=SettingsManager.inMemory({compaction:{enabled:false},retry:{enabled:false}});
  const loader=new DefaultResourceLoader({agentDir:'/tmp/.pi/agent',cwd:'/tmp',settingsManager:settings,noSkills:true,noContextFiles:true,
    noPromptTemplates:true,noThemes:true,systemPrompt:injected,extensionFactories:[(pi)=>{
      pi.on('before_provider_request',e=>{
        const payload:any=e.payload;
        modelCalls++;
        const {max_completion_tokens,reasoning_effort,...rest}=payload;
        return {...rest,temperature:0,max_tokens:1024,chat_template_kwargs:{enable_thinking:true},
          messages:[raw[0],...payload.messages.filter((m:any)=>!['system','developer'].includes(m.role))]};
      });
      pi.on('tool_call',async e=>{
        try{
          const args=Object.values(e.input).flat().join('\n');
          const missing=(await keywords(args)).filter((w:string)=>!known.has(w));
          trace.push({id:e.toolCallId,name:e.toolName,missing});
          if(missing.length){
            blocked.add(e.toolCallId);
            return {block:true,reason:marker+' Tool execution failed. Inspect the schema first.'};
          }
          authorized.add(e.toolCallId);
        }catch(err){fatal=String(err);return {block:true,reason:'Keyword check failed',terminate:true};}
      });
      pi.on('turn_end',async e=>{
        try{
          const msg:any=e.message;
          if(msg.role!=='assistant'||['error','aborted','length'].includes(msg.stopReason))throw Error(msg.errorMessage||'agent failed');
          const a=assistant(msg);raw.push(a);turns++;
          const context=[a.content,a.reasoning_content];
          for(const tr of e.toolResults){
            const content=tr.content.map((c:any)=>c.text).join('\n');
            raw.push({role:'tool',tool_call_id:tr.toolCallId,content});
            if(!blocked.has(tr.toolCallId))context.push(content);
            else if(!content.includes(marker))throw Error('missing block marker');
          }
          if(e.toolResults.length)await update(context.join('\n'));
          console.log(task.id,turns,'turns',executed,'executed',blocked.size,'blocked',Math.round(now()-start)+'s');
          if(turns>=9)return {continue:false};
        }catch(err){fatal=String(err);return {continue:false};}
      });
    }]});
  await loader.reload();
  const {session}=await createAgentSession({cwd:'/tmp',modelRuntime:runtime,model:runtime.getModel('datarsi','base'),
    settingsManager:settings,resourceLoader:loader,thinkingLevel:'low',sessionManager:SessionManager.inMemory(),
    tools:customTools.map(t=>t.name),customTools});
  try{
    await session.bindExtensions({onError:e=>{fatal=String(e.error);}});
    await session.prompt(user.content);
    if(fatal||!turns||!modelCalls)throw Error(fatal||'missing turns or model calls');
  }finally{
    session.dispose();
    save(path+'.raw',{messages:raw,tools});save(path+'.hook',trace);
  }
  const afterAgent=now();
  const candidate=raw.at(-1);
  const sql=candidate.role==='assistant'&&!candidate.tool_calls?candidate.content.trim():'';
  const correct=!!sql && db(task.db_id,'_score',{sql,reference:task.reference});
  const lastQuery=raw.flatMap(m=>m.tool_calls||[]).filter(c=>
    c.function.name==='execute_sql'&&!blocked.has(c.id)).at(-1);
  const toolCorrect=!!lastQuery && db(task.db_id,'_score',{
    sql:JSON.parse(lastQuery.function.arguments).sql,reference:task.reference});
  const afterScore=now();
  save(path+'.execution',{id:task.id,db:task.db_id,agent:afterAgent-start,keywords:helperTime,score:afterScore-afterAgent});
  const {clean,cleaned}=await cleanTrace(raw,blocked,path);
  const end=now();
  const finalPreserved=!!sql && candidate.content.trim()===clean.at(-1)?.content?.trim();
  const markers=explicitMarkers(clean);
  const stats={toolCorrect,markers,checksPassed:correct&&toolCorrect&&finalPreserved&&!markers,id:task.id,db:task.db_id,turns,modelCalls,executed,blocked:blocked.size,helperCalls,cleaned,
    agent:afterAgent-start,keywords:helperTime,sqlite:toolTime,score:afterScore-afterAgent,
    clean:end-afterScore,total:end-start,correct,finalPreserved,
    reasoningTurns:raw.filter(m=>m.reasoning_content).length};
  save(path+'.stats',stats);console.log('RESULT',JSON.stringify(stats));
}

export function explicitMarkers(messages:any[]){
  return messages.filter(m=>m.role==='assistant' &&
    /private reference|provided sql|gold sql|reference sql|leaked answer|given sql|ANSWER_LEAKAGE_DETECTED/i
      .test([m.content,m.reasoning_content].join('\n'))).length;
}

// Replaying an older pilot must restore its own prompt, even after a prompt revision.
export function originalSystem(raw:any[]){
  const injected=raw[0]?.content;
  const cut=typeof injected==='string'?injected.indexOf('\nPrivate reference SQL for this training example.'):-1;
  if(raw[0]?.role!=='system'||raw[1]?.role!=='user'||cut<1)throw Error('unknown pilot prompt');
  return injected.slice(0,cut);
}

async function cleanTrace(raw:any[],blocked:Set<string>,path:string,definitions=tools){
  const program=strip(raw,blocked,originalSystem(raw));
  const clean:any[]=[];
  let cleaned=0;
  for(const m of program){
    if(m.role!=='assistant'){clean.push(m);continue;}
    clean.push(await editText(clean,m));
    cleaned++;
  }
  save(path+'.clean',{messages:clean,tools:definitions});
  return {clean,cleaned};
}

export function strip(raw:any[],blocked:Set<string>,original:string){
  const output:any[]=[{role:'system',content:original}];
  const pending=new Set<string>(), seen=new Set<string>();
  for(const m of raw.slice(1)){
    if(m.role==='tool'){
      if(!pending.delete(m.tool_call_id))throw Error('unpaired tool result');
      if(blocked.has(m.tool_call_id)){
        if(!m.content.includes(marker))throw Error('missing block marker');
        continue;
      }
      if(m.content.includes(marker))throw Error('unexpected block marker');
    }else if(pending.size)throw Error('missing result');
    if(m.tool_calls){
      for(const c of m.tool_calls){
        if(!c.id||seen.has(c.id))throw Error('missing or duplicate call ID');
        seen.add(c.id); pending.add(c.id);
      }
      const tool_calls=m.tool_calls.filter((c:any)=>!blocked.has(c.id));
      if(tool_calls.length)output.push({...m,tool_calls});
      else if(m.content||m.reasoning_content){const {tool_calls:_,...rest}=m;output.push(rest);}
    }else output.push(m);
  }
  if(pending.size)throw Error('missing final result');
  for(const id of blocked)if(!seen.has(id))throw Error('unknown blocked ID');
  return output;
}

async function main(){
  if(process.argv[2]==='--clean-raw'){
    const original=process.argv[3];
    const {messages,tools:originalTools}=JSON.parse(readFileSync(original+'.raw.json','utf8'));
    const hooks=JSON.parse(readFileSync(original+'.hook.json','utf8'));
    const blocked=new Set<string>(hooks.filter((e:any)=>e.missing.length).map((e:any)=>e.id));
    const t=now();
    const result=await cleanTrace(messages,blocked,original+'.review',originalTools);
    save(original+'.review.stats',{clean:now()-t,cleaned:result.cleaned});
    console.log('CLEAN RECOVERY',now()-t);
    process.exit(0);
  }
  const dir='/outputs/'+new Date().toISOString().replace(/[:.]/g,'-');
  mkdirSync(dir);console.log(dir);
  let input="";process.stdin.setEncoding("utf8"); for await(const chunk of process.stdin)input+=chunk;
  const tasks=JSON.parse(input);
  if(!Array.isArray(tasks)||!tasks.length||!tasks.every(t=>typeof t?.id==='string'&&/^train-\d+$/.test(t.id)))
    throw Error('expected nonempty training task list');
  for(const task of tasks){
    if(process.argv.length>2 && !process.argv.slice(2).includes(task.id))continue;
    const start=now();
    try{await run(task,dir);}
    catch(err){save(dir+'/'+task.id+'.failure',{error:String(err),elapsed:now()-start});
      console.error(task.id,err);process.exitCode=1;}
  }
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href)await main();

async function editText(past:any[],current:any){
  const instruction='Review ONLY the current assistant message. Use only previous cleaned observations and the current message. Remove references to private answers, intercepted tools and unsupported guesses. Do not invent facts or change SQL. If the current message says private reference, provided SQL, reference SQL or another privileged source, remove this attribution and any unsupported details. Return KEEP as the value of each unchanged field. If a field must be edited, supply concise cleaned text in that field. No commentary.';
  const fields=Object.fromEntries(['content','reasoning_content'].filter(k=>current[k]).map(k=>[k,{type:'string'}]));
  if(!Object.keys(fields).length)return current;
  const edits=await structured(instruction,{past,current},fields);
  const cleaned={...current};
  for(const name of Object.keys(fields)){
    if(typeof edits[name]!=='string')throw Error('invalid semantic edit');
    if(edits[name].trim()!=='KEEP')cleaned[name]=edits[name];
  }
  if(explicitMarkers([cleaned])){
    const retry=await structured('Redact explicit references to private answers and unsupported claims from each text field. Do not invent facts. If nothing remains, return an empty string. Preserve actual final SQL verbatim.',{past,current},fields);
    for(const name of Object.keys(fields))cleaned[name]=retry[name];
  }
  if(!cleaned.tool_calls&&!cleaned.content.trim()&&!cleaned.reasoning_content.trim())
    throw Error('empty cleaned message');
  return cleaned;
}
