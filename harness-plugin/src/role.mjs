/** Native preset contribution: scoped persona and professional-tool routing only. */
import z from '@deepseek-ai/schemastery';
import { roleIds, rolePrompt } from './roles.mjs';

export const name = 'control-engineering-role';
export const inject = ['tools', 'systemPrompt', 'controlEngineering'];
export const Config = z.object({ role: z.union(roleIds).required() });

export function apply(ctx, config) {
  if (!roleIds.includes(config.role)) throw new Error(`Unknown control role: ${config.role}`);
  // A single-role install has no sibling tools. The native registry rejects
  // restrictions on unknown names, so consult actual global registrations.
  const deny = roleIds.filter(role => role !== config.role)
    .map(role => `control_${role}`).filter(name => ctx.tools.get(name));
  if (deny.length) ctx.tools.restrict({ deny });
  ctx.systemPrompt.section({ name: 'deployment:persona-prefix',
    order: ctx.systemPrompt.getSectionOrder('DEPLOYMENT_PERSONA_PREFIX'),
    interpolate: false, text: rolePrompt(config.role) });
  ctx.systemPrompt.section({ name: 'deployment:persona-suffix',
    order: ctx.systemPrompt.getSectionOrder('DEPLOYMENT_PERSONA_SUFFIX'), text: '' });
}
