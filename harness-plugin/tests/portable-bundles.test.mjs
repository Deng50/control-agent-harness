import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import test from 'node:test';
import { buildBundles } from '../../scripts/build-control-bundles.mjs';
import { operationHelp } from '../src/catalog.mjs';
import { roleIds } from '../src/roles.mjs';
import { composeEntries, loadOverlayPatches } from '../../vendor/deepseek-harness/packages/boot/app-boot/lib/index.js';

test('pinned native composer loads each role alone and in combination without duplicating shared registrations', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'control-plugin-bundles-'));
  try {
    await buildBundles(directory);
    const layer = async key => {
      const path = resolve(directory, key);
      const manifest = JSON.parse(await readFile(join(path, 'package.json'), 'utf8'));
      return loadOverlayPatches('dsh', join(path, manifest.dsh.bundle.patch));
    };
    const core = await layer('harness-plugin');
    for (let selection = 0; selection < (1 << roleIds.length); selection++) {
      const roles = roleIds.filter((_, index) => selection & (1 << index));
      const profile = composeEntries([core, ...await Promise.all(roles.map(role => layer('plugins/' + role)))]);
      const ids = profile.map(row => row.id);
      assert.equal(new Set(ids).size, ids.length);
      assert.deepEqual(ids.filter(id => id.startsWith('preset-control-')), roles.map(role => 'preset-control-' + role));
      assert.deepEqual(profile.filter(row => row.name.endsWith('/role-tool')).map(row => row.config.role), roles);
      assert.equal(ids.filter(id => id === 'control-engineering').length, 1);
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('single-plugin help advertises only its own and shared workflow operations', () => {
  const installed = ['controller', 'workflow'];
  const catalog = operationHelp({}, installed);
  assert.deepEqual(Object.keys(catalog.agents), installed);
  assert.ok(catalog.operations.some(row => row.operation === 'synthesize_mpc'));
  assert.ok(!catalog.operations.some(row => row.operation === 'train_external_imitation'));
  assert.throws(() => operationHelp({ operation: 'train_supervised' }, installed), /disabled/);
});
