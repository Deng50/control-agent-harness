/** Replay original signed proposals in an isolated workspace using the current native command services. */
import assert from 'node:assert/strict';
import {cp, mkdir, mkdtemp, readFile, readdir, writeFile} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {zstdDecompressSync} from 'node:zlib';
import {createHost,project} from '../harness-plugin/tests/history-host.mjs';

const original = resolve(process.argv[2] ?? project);
const cases = [
  ['test_11_28_02','5d9b106e-ea3e-4d5b-9d3c-6211bce971b6'],
  ['test_11_29_01','ee2efcc8-a5b0-4c12-8500-788c548e0082'],
];
const output = join(project,'test-output','historical-reviews');
const hostOptions={confirmFixturePlans:false,pythonPath:process.env.CONTROL_TEST_PYTHON};
async function reviewCommand(host,args,name='control-prepare-review') {
  for(let attempt=0; ;attempt++) {
    const result=await host.command(name,args);
    if(result.kind==='success' || attempt>=3) return result;
    let diagnostic;
    try {diagnostic=JSON.parse(result.text);} catch {return result;}
    if(diagnostic.code!=='WORKSPACE_PREFLIGHT_FAILED' || diagnostic.work_started!==false ||
        !['atomic_replace','publish_history_hardlink'].includes(diagnostic.operation)) return result;
    await new Promise(resolve=>setTimeout(resolve,200*(attempt+1)));
  }
}
async function clonePublished(source,prefix,root=output) {
  const workspace=await mkdtemp(join(root,prefix+'-'));
  await cp(join(source,'artifacts'),join(workspace,'artifacts'),{recursive:true});
  await cp(join(source,'manifest.json'),join(workspace,'manifest.json'));
  await mkdir(join(workspace,'.case-plans'));
  await writeFile(join(workspace,'.case-plans','test-fixture.json'),JSON.stringify({kind:'control-case-plan-test-fixture-v1',workspace}));
  return workspace;
}
await mkdir(output,{recursive:true});
const formal=process.argv.indexOf('--formal');
if (formal>=0) {
  const summaries=[];
  for(const [offset,label] of ['first','second'].entries()) {
    const runRoot=resolve(process.argv[formal+1+offset]);
    const operations=JSON.parse(await readFile(join(runRoot,'operations.json'),'utf8'));
    const source=join(runRoot,'workspace'), workspace=await clonePublished(source,'formal-'+label);
    const host=await createHost(workspace,'formal-'+label,hostOptions);
    async function sign(name,stage,variant) {
      const args={workspace,agent:'lightweight',operation:stage.operation,inputs:stage.inputs,config:stage.config,intent_id:variant+'-'+name};
      const fresh=await reviewCommand(host,args);
      assert.equal(fresh.kind,'success',fresh.text);
      const card=JSON.parse(fresh.text), signature=await host.command('control-confirm',{workspace,card_id:card.card_id});
      assert.equal(signature.kind,'success',signature.text);
      assert.equal(JSON.parse(signature.text).confirmation_source,'test_fixture');
      return {name,operation:stage.operation,card_id:card.card_id};
    }
    try {
      const normal=[];
      for(const [name,stage] of Object.entries(operations)) normal.push(await sign(name,stage,'separate'));
      assert.equal(normal.length,label==='first'?5:4);
      const summary={case:label,workspace,actual_numerical_configuration:normal};
      if(label==='second') {
        const combined=[];
        for(const [name,stage] of Object.entries(operations)) {
          if(name==='evaluation') continue;
          const config=name==='optimize'?{...stage.config,evaluate_after_training:true}:stage.config;
          combined.push(await sign(name,{...stage,config},'combined'));
        }
        const extra=[];
        const [historicName,historicId]=cases[1];
        const ownerDir=(await readdir(join(original,'.dsh/sessions'))).find(s=>s.endsWith('-'+historicName+'--'));
        const bytes=await readFile(join(original,'.dsh/sessions',ownerDir,'session-'+historicId,'session.v4.jsonl.zstd'));
        const rows=zstdDecompressSync(bytes,{maxOutputLength:64*1024*1024}).toString('utf8').trim().split('\n').map(line=>JSON.parse(line));
        for(const [name,seq] of [['qualification_data',768],['qualify',1067]]) {
          const historical=JSON.parse(rows.find(r=>r.seq===seq&&r.type==='tool/call').data.arguments);
          extra.push(await sign(name,historical,'fresh-qualification'));
        }
        Object.assign(summary,{reuse_qualified_model:combined,additional_fresh_qualification:extra});
      }
      summaries.push(summary);
    } finally {await host.close();}
  }
  const file=join(output,'formal-card-counts.json');
  await writeFile(file,JSON.stringify(summaries,null,2)+'\n');
  console.log(JSON.stringify({report:file,summaries},null,2));
}
for (const [name,id] of formal>=0?[]:cases) {
  const source = join(original,'workspaces',name), sessionId='session-'+id;
  const ownerDir=(await readdir(join(original,'.dsh/sessions'))).find(s=>s.endsWith('-'+name+'--'));
  const bytes=await readFile(join(original,'.dsh/sessions',ownerDir,sessionId,'session.v4.jsonl.zstd'));
  const rows=zstdDecompressSync(bytes,{maxOutputLength:64*1024*1024}).toString('utf8').trim().split('\n').map(line=>JSON.parse(line));
  const clicks=rows.filter(r=>r.type==='command/run'&&r.data.name==='control-confirm'&&r.data.source?.kind==='user');
  // Only published inputs are copied. No historical authority, native attempts or model credentials enter the replay.
  // Torch and the external-policy exporter create nested bundle staging paths. Keep this Windows fixture short.
  const workspace=await clonePublished(source,name===cases[0][0]?'s1':'s2',join(project,'test-output'));
  const recordsDir=join(source,'.case-plans','review-cards'), scopes=await readdir(recordsDir);
  const host=await createHost(workspace,id+'-replay',hostOptions);
  const results=[];
  let approvedTraining, combined;
  try {
    for (const click of clicks) {
      const {card_id}=JSON.parse(click.data.args);
      let card;
      for (const scope of scopes) {
        try {
          const envelope=JSON.parse(await readFile(join(recordsDir,scope,card_id+'.review','record.json'),'utf8'));
          card=JSON.parse(envelope.body); break;
        } catch(error) { if(error.code!=='ENOENT')throw error; }
      }
      assert.equal(card?.session_id,sessionId);
      assert.equal(card.card_id,card_id);
      const call=rows.filter(r=>r.seq<click.seq&&r.type==='tool/call'&&r.data.name==='control_prepare_review').at(-1);
      const args=JSON.parse(call.data.arguments);
      assert.equal(args.operation,card.operation);
      if(args.config_file) {
        // A repeatedly overwritten file cannot recover its earlier versions. The archived review contains each exact version.
        args.config=card.requirements.find(r=>r.scope==='sampling').reviewPayload.summary;
        delete args.config_file;
      }
      args.workspace=workspace;
      args.intent_id='replay-'+card.intent_id.slice(-24);
      const prepared=await reviewCommand(host,args);
      if(prepared.kind!=='success') {
        results.push({seq:call.seq,operation:args.operation,state:'blocked_before_signature',detail:prepared.text});
        continue;
      }
      const fresh=JSON.parse(prepared.text);
      const confirmed=await host.command('control-confirm',{workspace,card_id:fresh.card_id});
      assert.equal(confirmed.kind,'success',confirmed.text);
      assert.equal(JSON.parse(confirmed.text).confirmation_source,'test_fixture');
      results.push({seq:call.seq,operation:args.operation,state:'signed_fixture'});
      if (args.operation==='optimize_external_policy') approvedTraining=args;
    }
    const expected = name==='test_11_28_02'?[384,444]:[814,869,981];
    const blocked=results.filter(r=>r.state==='blocked_before_signature');
    assert.deepEqual(blocked.map(r=>r.seq),expected,JSON.stringify(results));
    const reasons={384:/Duplicate physical expert conditions/,444:/reference_sequence\[0\]/,814:/Validation domain must stay inside physical bounds/,
      869:/Jacobian probe must address an actually selected validation row/,981:/overlaps a frozen validation\/test physical prefix/};
    for(const row of blocked) assert.match(row.detail,reasons[row.seq]);
    if (approvedTraining && process.argv.includes('--combined')) {
      // A separate, short prospective run: exactly one epoch and a separately reviewed combined stopping point.
      const args={...approvedTraining,intent_id:'replay-combined',config:{...approvedTraining.config,epochs:1,evaluate_after_training:true}};
      const unpack = r => {assert.equal(r.kind,'success',r.text);return JSON.parse(r.text);};
      const card=unpack(await reviewCommand(host,args));
      const handle={workspace,agent:args.agent,operation:args.operation,card_id:card.card_id};
      assert.equal((await host.command('control',handle)).kind,'error');
      const confirmation=unpack(await host.command('control-confirm',{workspace,card_id:card.card_id}));
      assert.equal(confirmation.confirmation_source,'test_fixture');
      const altered=await host.command('control',{...args,card_id:card.card_id,config:{...args.config,epochs:2}});
      assert.equal(altered.kind,'error');
      const started=unpack(await reviewCommand(host,handle,'control'));
      assert.deepEqual(unpack(await reviewCommand(host,handle,'control')),started);
      assert.deepEqual(unpack(await reviewCommand(host,{...args,card_id:card.card_id},'control')),started);
      const settled=await host.ctx.jobs.wait(started.jobId,120000,host.agent.id);
      const {record}=unpack(await host.command('control-status',{workspace,attemptId:started.attemptId}));
      const verdict=record.result;
      assert.equal(verdict?.kind,'external_optimized_policy',JSON.stringify({settled,detail:record.detail}));
      assert.match(verdict.trained_candidate,/^external_pgac_candidate-/);
      const gate=JSON.parse(await readFile(join(verdict.artifact_path,'report.json'),'utf8'));
      assert.equal(gate.candidate,verdict.trained_candidate);
      assert.equal(gate.test_used_for_checkpoint_or_hyperparameter_selection,false);
      assert.equal(gate.confirmation_sources.find(r=>r.scope==='training')?.source.command_id,confirmation.source.command_id);
      combined={signatures:1,attempts:1,epochs:1,jobId:started.jobId,attemptId:started.attemptId,gate:gate.status,
        candidate:verdict.trained_candidate,artifact:verdict.artifact_id};
    }
    const summary={sessionId,original_clicks:clicks.length,signed:results.filter(r=>r.state==='signed_fixture').length,
      results,workspace,...(combined?{combined}:{})};
    await writeFile(join(workspace,'review-replay.json'),JSON.stringify(summary,null,2)+'\n');
    await writeFile(join(output,sessionId+'.json'),JSON.stringify(summary,null,2)+'\n');
    console.log(JSON.stringify(summary,null,2));
  } finally { await host.close(); }
}
