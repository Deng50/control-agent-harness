import z from '@deepseek-ai/schemastery';
import { randomUUID } from 'node:crypto';
import { agents, roleIds } from './roles.mjs';

export const name = 'control-professional-tool';
export const inject = ['tools', 'commands', 'controlEngineering', 'agentPresets'];
export const Config = z.object({ role: z.union(roleIds).required() });

export function apply(ctx, { role }) {
  ctx.tools.register(ctx.controlEngineering.roleTool(role));
  ctx.commands.register({
    name: `control-check-${role}`, definitionId: `@control-engineering/${role}/check`,
    description: 'Check the active role, its native skill and a bundled reference without a model call.',
    async handler({ agent, signal }) {
      try {
        if (ctx.agentPresets.composedPreset(agent.ctx) !== agents[role].preset) {
          throw new Error(`Select the ${agents[role].preset} preset for this check`);
        }
        async function call(name, args) {
          const batch = await ctx.tools.execute({ agent, signal, calls: [{
            type: 'tool-call', id: randomUUID(), name, arguments: JSON.stringify(args),
          }] });
          const result = batch.results[0]?.result;
          if (!result || result.isError) throw new Error(result?.error?.message ?? `Failed to call ${name}`);
          return result.value;
        }
        const skill = await call('skill', { name: agents[role].skill });
        const query = { model: 'audit-train-tabular-model', controller: 'verify-mpc-prediction', lightweight: 'clone-control-policy' }[role];
        const [match] = (await call('control_library_search', { query, role, limit: 1 })).matches;
        if (match?.role !== role) throw new Error(`No installed reference for ${role}`);
        const reference = await call('control_library_read', { path: match.code, length: 64 });
        const visible = roleIds.filter(id => ctx.tools.get(`control_${id}`, agent));
        return { kind: 'success', text: JSON.stringify({ role, visible, skill: skill.name,
          resourceBase: skill.resourceBase, reference: reference.path, sha256: reference.sha256 }) };
      } catch (error) { return { kind: 'error', text: error.message }; }
    },
  });
}
