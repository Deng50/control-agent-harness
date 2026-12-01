/** Build native Harness profile layers from the checked-in, pinned preset composition. */
import { mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { agents } from '../harness-plugin/src/roles.mjs';
import { insertedRows, jsTag, parseTaggedYaml, patchPath, project, roleIds, YAML } from './sync-control-presets.mjs';

const hostVersion = '0.2.2-alpha.2';

function patch(rows) {
  const result = parseTaggedYaml('- insert: []\n');
  const insert = insertedRows(result);
  insert.flow = false;
  insert.items = rows;
  return result.toString({ lineWidth: 0 });
}

async function writeBundle(directory, manifest, rows) {
  await mkdir(directory, { recursive: true });
  await writeFile(join(directory, 'package.json'), JSON.stringify(manifest, null, 2) + '\n', { flag: 'wx' });
  await writeFile(join(directory, 'cordis.patch.yml'), patch(rows), { flag: 'wx' });
}

export async function buildBundles(output, version = '1.0.0') {
  if (!/^\d+\.\d+\.\d+$/.test(version)) throw new Error('Expected a release version such as 1.0.0');
  await mkdir(output, { recursive: true });
  if ((await readdir(output)).length) throw new Error('Use an empty bundle staging directory');
  const source = parseTaggedYaml(await readFile(patchPath, 'utf8'));
  const rows = insertedRows(source).items;
  const core = JSON.parse(await readFile(join(project, 'harness-plugin/package.json'), 'utf8'));
  delete core.devDependencies;
  delete core.scripts;
  core.version = version;
  core.engines = { dsh: hostVersion };
  core.controlDelivery = { externalRoles: true };
  core.exports['./role-tool'] = './src/role-tool.mjs';
  const coreRows = rows.filter(row => !row.get('id').startsWith('preset-control-'));
  await writeBundle(join(output, 'harness-plugin'), core, coreRows);
  for (const role of roleIds) {
    const preset = rows.find(row => row.get('id') === `preset-control-${role}`);
    if (!preset) throw new Error(`Missing native preset for ${role}`);
    const group = preset.getIn(['config', 'plugins'], true).items.find(row => row.get('id') === 'delegation');
    const spawn = group.get('config', true).items.find(row => row.get('id') === 'tool-subagent');
    const available = new YAML.Scalar(`(process.env.CONTROL_ENABLED_ROLES || '${role}').split(',').map(r => 'control-' + r.trim())`);
    available.tag = jsTag;
    spawn.setIn(['config', 'allowedAgentPresets'], available);
    const activate = source.createNode({
      id: `control-${role}-tool`, name: core.name + '/role-tool', config: { role },
    });
    await writeBundle(join(output, 'plugins', role), {
      name: `@control-engineering/${role}`, version, private: true, type: 'module',
      description: agents[role].title, engines: { dsh: hostVersion },
      peerDependencies: { [core.name]: version },
      dsh: { bundle: { patch: './cordis.patch.yml' } },
    }, [activate, preset]);
  }
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  if (!process.argv[2]) throw new Error('Usage: node scripts/build-control-bundles.mjs EMPTY_DIRECTORY [VERSION]');
  await buildBundles(resolve(process.argv[2]), process.argv[3]);
}
