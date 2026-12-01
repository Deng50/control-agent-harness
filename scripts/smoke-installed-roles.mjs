/** Exercise the installed bundles over the authenticated local Web API with synthetic data only. */
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { readFile, realpath, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { command, connectHarness, prepareSmokeWorkspace, project, runStage, writeSmokeEvidence } from './harness-rpc.mjs';

const { values } = parseArgs({ options: {
  roles: { type: 'string', default: 'model,controller,lightweight' }, 'web-log': { type: 'string' },
  evidence: { type: 'string' }, help: { type: 'boolean' },
} });
if (values.help) {
  console.log('node scripts/smoke-installed-roles.mjs --web-log <local host log> --roles model,controller,lightweight [--evidence result.json]');
  process.exit(0);
}
const requested = values.roles.split(',');
const valid = ['model', 'controller', 'lightweight'];
assert.ok(requested.length && requested.every(role => valid.includes(role)) && new Set(requested).size === requested.length);
const run = resolve(project, 'test-output', 'installed-' + randomUUID());
const output = resolve(values.evidence ?? join(run, 'result.json'));
const evidence = { status: 'running', checked: [], jobs: [], fixtures: 'synthetic', apiCalls: 'local Harness, no language model' };

function tabularFixture(expert) {
  const headers = ['time', 'trip', 'x', 'prev', 'action'];
  const column = index => ({ index, header: headers[index], worksheet: null });
  const signals = [
    ['x', 'output', 'observation'], ['prev', 'control', 'previous_action'], ['action', 'control', 'expert_action'],
  ].map(([name, role, expert_role], i) => ({ name, role, ...(expert ? { expert_role } : {}),
    column: column(i + 2), unit: '1', delay_steps: 0, observable: true }));
  const csv = [headers.join(',')];
  for (let trip = 0; trip < 6; trip++) {
    let previous = 0;
    for (let step = 0; step < 16; step++) {
      const x = Math.sin(.2 * step + trip);
      const action = .35 * x + .12 * previous;
      csv.push([step * .1, trip, x, previous, action].join(','));
      previous = action;
    }
  }
  return { csv: csv.join('\n') + '\n', definition: {
    schema_version: 1, interface_kind: 'tabular_supervised', task: 'dynamic_prediction',
    sample_time: .1, time_column: column(0), trip_column: column(1), signals,
    features: ['x', 'prev'].map(signal => ({ signal, window: 1, lag: 0 })), targets: [{ signal: 'action', offset: 0 }],
  } };
}

async function checkRole(rpc, role) {
  const workspace = join(run, role);
  await prepareSmokeWorkspace(workspace);
  const { workspace: native } = await rpc('workspace/create', { request: { path: workspace } });
  const session = await rpc('session/create', { request: { workspaceId: native.workspaceId, agentPreset: 'control-' + role } });
  assert.equal(session.agentPreset, 'control-' + role);
  const send = line => command(rpc, session.sessionId, line);
  await send('/control-workspace {}');
  const health = await send('/control-check-' + role);
  assert.deepEqual(health.visible, [role]);
  assert.equal(await realpath(health.resourceBase.path), await realpath(join(project, 'harness-plugin/skills', health.skill)));
  let marked = false;
  async function stage(operation, inputs, config) {
    const request = { agent: role, operation, workspace, inputs, config };
    const card = await send('/control-prepare-review ' + JSON.stringify(request));
    if (card.card_id) {
      // The restricted worker creates the plan directory after the native
      // workspace grant. A host-created directory could inherit another ACL.
      if (!marked) {
        await writeFile(join(workspace, '.case-plans/test-fixture.json'), JSON.stringify({
          kind: 'control-case-plan-test-fixture-v1', workspace, synthetic: true,
        }), { flag: 'wx' });
        marked = true;
      }
      const approval = await send('/control-confirm ' + JSON.stringify({ workspace, card_id: card.card_id }));
      assert.equal(approval.confirmation_source, 'test_fixture');
      request.card_id = card.card_id;
    }
    const { result } = await runStage(rpc, session.sessionId, request);
    evidence.jobs.push({ role, operation, status: result.status, artifact: result.kind });
    await writeSmokeEvidence(output, evidence);
    assert.equal(result.status, 'verified', operation);
    return result;
  }
  if (role === 'controller') {
    const axis = name => ({ name, unit: '1', lower: -2, upper: 2 });
    const model_spec = { representation: 'discrete_polynomial', A: [[.85]], B: [[.2]], C: [[1]], E: [[]], terms: [],
      interface: { schema_version: 1, name: 'synthetic first-order plant', time_semantics: 'discrete_state_transition',
        sample_time: .1, states: [axis('x')], controls: [axis('u')], outputs: [axis('y')], disturbances: [] } };
    const design = await stage('synthesize_mpc', {}, {
      prediction: { method: 'equations', model_spec }, controller: { horizon: 3 },
      solver_check: { x: [.3], reference: [.1], disturbance: [], previous: [0] },
    });
    const report = JSON.parse(await readFile(join(design.artifact_path, 'report.json'), 'utf8'));
    assert.equal(report.solver_check.status, 'passed');
  } else {
    const expert = role === 'lightweight';
    const { csv, definition } = tabularFixture(expert);
    const local_path = join(workspace, 'synthetic.csv');
    await writeFile(local_path, csv, { flag: 'wx' });
    const material = await stage('register_material', { local_path }, {});
    const config = { interface: definition, split: { mode: 'trip', train: .5, validation: 1/6, test: 1/3 },
      scaler: 'standard', source: { kind: expert ? 'declared_simulation' : 'synthetic', description: 'Synthetic first-order feedback samples for installation verification' } };
    if (expert) {
      config.source.previous_action_semantics = 'actual_applied_action_before_current_decision';
      config.source_mapping = { signals: { prev: { time_semantics: 'already_previous_applied_action', action_target: 'action' } } };
      config.action_constraints = { bounds: [[-1, 1]], rate_bounds: [[-2, 2]], rate_semantics: 'per_control_step' };
    }
    const prepared = await stage(expert ? 'import_expert_data' : 'prepare_supervised_dataset', { material: material.artifact_id }, config);
    const network = { hidden_dims: [4], epochs: 3, seed: 42, batch_size: 16, learning_rate: .01 };
    const trained = await stage(expert ? 'train_external_imitation' : 'train_supervised', { dataset: prepared.artifact_id },
      expert ? { network, action_metric_scale: [1] } : network);
    assert.equal(trained.kind, expert ? 'external_imitation_policy' : 'supervised_model');
  }
  evidence.checked.push({ role, skill: health.skill, reference: health.reference, sha256: health.sha256 });
}

try {
  const rpc = await connectHarness({ logPath: values['web-log'] });
  const { presets } = await rpc('agentPresets/list', {});
  const selected = presets.filter(row => valid.some(id => row.id === 'control-' + id));
  assert.deepEqual(selected.map(row => row.id.slice(8)).sort(), [...requested].sort(), 'Installed preset roster');
  for (const row of selected) assert.ok(!row.broken, JSON.stringify(row));
  for (const role of requested) await checkRole(rpc, role);
  evidence.status = 'passed';
} catch (error) {
  evidence.status = 'failed';
  evidence.error = error.message;
  throw error;
} finally {
  await writeSmokeEvidence(output, evidence);
  console.log(JSON.stringify({ status: evidence.status, evidence: output }));
}
