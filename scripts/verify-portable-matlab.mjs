/** Exercise the installed official stdio server in the disposable MATLAB started by the installer. */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {randomUUID} from 'node:crypto';
import {mkdtemp, readFile, readdir, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {createInterface} from 'node:readline';

const [server, toolkit, directory, requireOptimization] = process.argv.slice(2);
const appData = join(directory, 'appdata');
const identity = JSON.parse(await readFile(join(appData, 'control-harness-session.json'), 'utf8'));
// The official watchdog uses a Windows AF_UNIX socket inside its log folder.
// A project/profile path can easily exceed sockaddr_un's 108-byte limit.
const logDirectory = await mkdtemp(join(tmpdir(), 'ch-mcp-'));
const environment = {...process.env, APPDATA: appData};
for (const key of Object.keys(environment)) {
  if (/^MW_MCP_SERVER_/i.test(key)) delete environment[key];
}
const child = spawn(server, ['--matlab-session-mode=existing', '--disable-telemetry=true',
  '--extension-file=' + join(toolkit, 'tools', 'tools.json'), '--log-folder=' + logDirectory, '--log-level=error'], {
  cwd: directory, env: environment, windowsHide: true, stdio: ['pipe','pipe','pipe'],
});
// A vendor diagnostic can contain user paths or a connector token. Report
// known failure categories and never copy arbitrary vendor output to a receipt.
const startupDiagnostics = [
  [/socket file access timed out/i,'watchdog socket timed out (check Windows temp path length)'],
  [/failed to connect to watchdog socket/i,'watchdog connection failed'],
  [/failed to initialize MCP server/i,'official server initialization failed'],
  [/permission denied|access is denied/i,'access denied'],
  [/unknown flag|unknown option|unrecognized option/i,'unsupported server option'],
  [/sessionDetails|session connection details/i,'private session discovery failed'],
  [/connection refused/i,'local connector refused the connection'],
];
let stderr = '';
child.stderr.setEncoding('utf8');
child.stderr.on('data', chunk => { stderr = (stderr + chunk).slice(-4096); });
const lines = createInterface({input: child.stdout, crlfDelay: Infinity});
const closed = new Promise(resolve => child.once('close', resolve));
const pending = new Map();
let nextId = 0;
function rejectAll(error) {
  for (const {reject} of pending.values()) reject(error);
}
child.on('error', rejectAll);
child.on('exit', code => rejectAll(new Error('MATLAB MCP exited: ' + code)));
child.stdin.on('error', rejectAll);
function send(payload) { child.stdin.write(JSON.stringify({jsonrpc:'2.0', ...payload}) + '\n'); }
lines.on('line', line => {
  try {
    const packet = JSON.parse(line);
    if (packet.method === 'ping' && packet.id != null) return send({id:packet.id, result:{}});
    const waiter = pending.get(packet.id);
    if (!waiter) return;
    if (packet.error) waiter.reject(new Error('MCP error: ' + packet.error.message));
    else waiter.resolve(packet.result);
  } catch (error) { rejectAll(error); }
});
async function request(method, params) {
  const id = ++nextId;
  let timer;
  try {
    return await new Promise((resolve, reject) => {
      pending.set(id, {resolve, reject});
      timer = setTimeout(() => reject(new Error('MATLAB MCP timed out: ' + method)), 90000);
      send({id, method, params});
    });
  } finally {
    clearTimeout(timer);
    pending.delete(id);
  }
}
async function callTool(name, args) {
  const result = await request('tools/call', {name, arguments:args});
  const output = (result.content ?? []).filter(block => block.type === 'text').map(block => block.text).join('\n');
  if (result.isError) throw new Error(name + ' failed: ' + output.slice(0,1200));
  return output;
}
try {
  const negotiation = await request('initialize', {protocolVersion:'2025-03-26', capabilities:{},
    clientInfo:{name:'control-plugin-install-check', version:'1.0.0'}});
  send({method:'notifications/initialized'});
  const names = new Set();
  let cursor;
  do {
    const result = await request('tools/list', cursor ? {cursor} : {});
    for (const tool of result.tools) names.add(tool.name);
    cursor = result.nextCursor;
  } while (cursor);
  for (const name of ['evaluate_matlab_code', 'model_read', 'model_edit']) {
    assert.ok(names.has(name), 'Missing registered MATLAB / Simulink tool: ' + name);
  }
  const id = randomUUID().replaceAll('-','');
  const prefix = 'CONTROL_INSTALL_' + id + '=';
  const model = 'portable_' + id.slice(0,12);
  const code = [
    "cd('" + directory.replaceAll("'","''") + "');",
    "p=struct('release',version('-release'),'pid',feature('getpid'),'session',getenv('CONTROL_HARNESS_SESSION_ID'),'arithmetic',6*7);",
    "p.matlab=license('checkout','MATLAB'); p.simulink=~isempty(ver('simulink')) && license('checkout','SIMULINK');",
    "p.optimizationInstalled=~isempty(which('quadprog')); p.optimizationLicensed=p.optimizationInstalled && license('test','Optimization_Toolbox');",
    "assert(p.matlab,'MATLAB license unavailable'); assert(p.simulink,'Simulink installation or license unavailable');",
    ...(requireOptimization === 'yes' ? ["assert(p.optimizationInstalled,'Optimization Toolbox is missing (quadprog)'); assert(license('checkout','Optimization_Toolbox'),'Optimization Toolbox license unavailable'); p.optimizationLicensed=true;"] : []),
    "p.modelEdit=which('model_edit');",
    "m='" + model + "'; new_system(m); add_block('simulink/Sources/Constant',[m '/ProbeConstant'],'Value','42');",
    "add_block('simulink/Sinks/To Workspace',[m '/Result'],'VariableName','probeOutput','SaveFormat','Array');",
    "add_line(m,'ProbeConstant/1','Result/1'); set_param(m,'StopTime','1','SolverType','Fixed-step','Solver','FixedStepDiscrete','FixedStep','1');",
    "save_system(m,fullfile(pwd,[m '.slx'])); runResult=sim(m,'ReturnWorkspaceOutputs','on'); samples=runResult.get('probeOutput'); p.simulation=samples(end);",
    "fprintf('" + prefix + "%s\\n',jsonencode(p));",
  ].join('\n');
  const output = await callTool('evaluate_matlab_code', {code, project_path:directory});
  const record = output.split(/\r?\n/).find(line => line.startsWith(prefix));
  if (!record) throw new Error('MATLAB did not return the install receipt: ' + output.slice(-1400));
  const data = JSON.parse(record.slice(prefix.length));
  assert.equal(data.arithmetic,42);
  assert.equal(data.simulation,42);
  assert.equal(data.session,identity.session_id);
  assert.equal(data.pid,identity.matlab_pid);
  assert.equal(data.release,identity.matlab_release);
  const editPath = resolve(data.modelEdit).toLowerCase();
  assert.ok(['model_edit.p','model_edit.m'].some(file => editPath === resolve(toolkit,'tools','model_edit',file).toLowerCase()),
    'model_edit resolved outside the private package');
  const modelOutput = await callTool('model_read', {model:join(directory,model + '.slx'), scope:'root', depth:'0'});
  assert.ok(modelOutput.includes('ProbeConstant'), 'model_read did not find the generated block: ' + modelOutput.slice(-1200));
  console.log(JSON.stringify({release:'R'+data.release, server:negotiation.serverInfo, registeredTools:names.size,
    matlabLicensed:!!data.matlab, simulinkLicensed:!!data.simulink, optimizationInstalled:data.optimizationInstalled,
    optimizationLicensed:data.optimizationLicensed, arithmetic:data.arithmetic, simulation:data.simulation,
    modelRead:'ProbeConstant', privateSessionVerified:true}));
} catch (error) {
  const messages = [stderr];
  const files = (await readdir(logDirectory)).filter(name => /^server-\d+\.log$/.test(name));
  for (const file of files) {
    for (const line of (await readFile(join(logDirectory,file), 'utf8')).trim().split(/\r?\n/).slice(-3)) {
      try {
        const entry = JSON.parse(line);
        if (entry.level === 'ERROR') messages.push(String(entry.msg),String(entry.error));
      } catch { /* no structured diagnostic available */ }
    }
  }
  for (const [pattern, diagnostic] of startupDiagnostics) {
    if (messages.some(message => pattern.test(message))) console.error('MATLAB MCP: ' + diagnostic);
  }
  throw error;
} finally {
  lines.close();
  child.stdin.end();
  child.kill();
  await closed;
  await rm(logDirectory,{recursive:true,force:true,maxRetries:10,retryDelay:250});
}
