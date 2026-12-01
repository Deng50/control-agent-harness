"""One validation-selected PGAC candidate, independently tested on its Plant.

The original source is resolved through the immutable S10 baseline ancestry.
Validation fixes a version before any test rollout. Test may reject that one
candidate and retain an already feasible baseline; it never selects an epoch.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np
import torch
import threadpoolctl

from .artifacts import atomic_json,read_json,file_hash
from .contracts import ContractError,DataInterface,canonical_hash
from .runtime import OperationContext,Cancelled
from . import external_policy_evaluation as ep
from .external_expert import _collect_python,ExpertCollectionStopped,ExpertCollectionCancelled
from .external_policy import load_external_policy
from .policy_export import export_external_policy_state
from .pgac_scenarios import ensure_new_physical_conditions, scenario_series
from .pgac_tracking import BUDGET_FIELDS, RMS_FIELDS, paired_tracking_report, tracking_gate, tracking_index, tracking_less, tracking_summary

NAMES=('expert','imitation','candidate')


class _CoveragePlant:
    """Guard the actual original adapter's every physical step, without a proxy."""
    def __init__(self,plant,domain):
        from .matlab_expert import validate_coverage_domain
        self.plant=plant;self.interface=plant.interface;self.domain=validate_coverage_domain(domain,self.interface)
        self.guard={'schema_version':1,'enabled':True,'domain_hash':canonical_hash(self.domain),'before_checks':0,'after_checks':0,'passed_subticks':0,'violations':0,'status':'passed'}
    def __getattr__(self,name):return getattr(self.plant,name)
    def _inside(self,key,value):
        raw=np.asarray(value,dtype=np.float64);bounds=np.asarray(self.domain[key],dtype=np.float64).reshape(-1,2)
        return raw.shape==(len(bounds),) and np.isfinite(raw).all() and np.all(raw>=bounds[:,0]) and np.all(raw<=bounds[:,1])
    def _failed(self,phase,key,value):
        raw=np.asarray(value,dtype=np.float64);bounds=np.asarray(self.domain[key],dtype=np.float64).reshape(-1,2)
        details={'phase':phase,'signal_group':key}
        if raw.shape==(len(bounds),) and np.isfinite(raw).all():
            details.update(value=raw.tolist(),max_excess=float(np.maximum(bounds[:,0]-raw,raw-bounds[:,1]).max()))
        self.guard.update(violations=1,status='failed',first_observed_violation=details)
        raise ContractError('Original Plant leaves qualified x/u/d coverage '+phase+' an actual physical subtick; baseline is not replaced')
    def step(self,u,d=None):
        d=np.empty(0) if d is None and not self.interface.nd else d;self.guard['before_checks']+=1
        for key,value in [('x',self.plant.state),('u',u),('d',d)]:
            if not self._inside(key,value):self._failed('before',key,value)
        value=self.plant.step(u,d);self.guard['after_checks']+=1
        if not self._inside('x',value):self._failed('after','x',value)
        self.guard['passed_subticks']+=1;return value
    def describe(self):return {**self.plant.describe(),'coverage_guard':copy.deepcopy(self.guard),'coverage_scope':'before x/u/d and after x for every actual original Plant dt step'}


def evaluation_config(value):
    gates = {'min_relative_improvement', 'max_worst_case_relative_regression'}
    tracking_fields = {'tracking_output', 'max_tracking_rmse_expert_ratio', *BUDGET_FIELDS}
    allowed = gates | tracking_fields | {'q','r','s','comparison_atol','primary_metric'}
    if not isinstance(value,dict) or set(value)-allowed or not {'q','r','s'}<=value.keys():
        raise ContractError('Original-Plant evaluation requires explicit normalized quadratic q/r/s and supported settings')
    metric = value.get('primary_metric', 'quadratic')
    if metric not in ('quadratic', 'tracking_rmse'):
        raise ContractError('Unsupported PGAC primary_metric')
    if metric == 'tracking_rmse':
        if not set(BUDGET_FIELDS) <= value.keys():
            raise ContractError('Tracking RMSE requires both frozen action and increment RMS budgets')
        if 'tracking_output' in value and (not isinstance(value['tracking_output'],str) or not value['tracking_output'].strip()):
            raise ContractError('tracking_output must be a nonempty physical output name')
    elif tracking_fields & value.keys():
        raise ContractError('Tracking output and RMS budgets require primary_metric=tracking_rmse')
    result={k:v for k,v in value.items() if k not in {'primary_metric','tracking_output'}}
    result.setdefault('comparison_atol',1e-12)
    if any(type(v) not in {int,float} or not math.isfinite(v) for v in result.values()) or result['q']<=0 or result['r']<0 or result['s']<0 or result['comparison_atol']!=1e-12:
        raise ContractError('q must be positive, r/s nonnegative, and frozen comparison_atol must be 1e-12')
    if any(result[key] < 0 for key in (gates | set(BUDGET_FIELDS)) & result.keys()) or result.get('min_relative_improvement', 0) > 1:
        raise ContractError('Relative acceptance thresholds must be nonnegative fractions, with minimum improvement at most 1')
    if result.get('max_tracking_rmse_expert_ratio', 1) <= 0:
        raise ContractError('The frozen tracking RMSE limit relative to the expert must be positive')
    return {**{key:float(number) for key,number in result.items()},
            **{key:value[key] for key in ('primary_metric','tracking_output') if key in value}}


def _selection(workspace,candidate_id):
    root,meta=workspace.resolve(candidate_id,kind='external_pgac_candidate');descriptor=read_json(root/'policy.json')
    names=('imitation_policy','rollout_model','model_validation','external_expert_dataset','expert','plant')
    if any(not isinstance(descriptor.get(key),str) for key in names):raise ContractError('PGAC candidate must bind its actual baseline/model/validation/dataset/expert/Plant IDs')
    closure=ep._closure(workspace,candidate_id)
    if any(descriptor[key] not in closure for key in names):raise ContractError('A candidate source is not an immutable ancestor')
    selection=ep._selection(workspace,descriptor['imitation_policy'],pgac_seed=True)
    if not selection['applicable']:raise ContractError('PGAC original-source evaluation is not applicable: '+selection['reason'])
    if any(descriptor[key]!=selection[target] for key,target in [('external_expert_dataset','dataset_id'),('expert','expert_id'),('plant','plant_id')]):raise ContractError('PGAC source differs from the exact baseline dataset ancestry')
    from .differentiable_validation import read_differentiable_validation
    qualification=read_differentiable_validation(workspace,descriptor['model_validation'],candidate_id=descriptor['rollout_model'],original_id=selection['plant_id'])
    columns,reason=ep._features(selection)
    if columns is None:raise ContractError(reason)
    report=read_json(root/'report.json');frozen=report.get('original_evaluation_config')
    if not isinstance(frozen,dict) or set(frozen)-{'scenarios','evaluation','benchmark','condition_source'} or not {'scenarios','evaluation'}<=frozen.keys():raise ContractError('Candidate must retain its prospectively frozen original_evaluation_config')
    if meta['interface']!=selection['policy_meta']['interface']:raise ContractError('PGAC candidate changed its original action DataInterface')
    for name in ['network.json','scaler.json','data_interface.json','features.json','action_constraints.json','physical_context.json']:
        if read_json(root/'bundle'/name)!=read_json(selection['policy_root']/'bundle'/name):raise ContractError('PGAC candidate changed baseline deployment semantics: '+name)
    baseline_runtime=load_external_policy(selection['policy_root']);candidate_runtime=load_external_policy(root)
    if not _baseline_release_eligible(selection):
        from .restricted_pgac import _state_hash
        if (descriptor.get('training_seed') != selection['training_seed'] or
                report.get('initial_weights_sha256') != _state_hash(baseline_runtime.network.state_dict()) or
                report.get('selected_weights_sha256') != _state_hash(candidate_runtime.network.state_dict())):
            raise ContractError('Research candidate weights or provenance differ from the recorded PGAC update')
    if candidate_runtime.binding!=baseline_runtime.binding or candidate_runtime.deployment_mapping!=baseline_runtime.deployment_mapping or candidate_runtime.deployment_scope!=baseline_runtime.deployment_scope:
        raise ContractError('PGAC candidate changed the actual effective baseline deployment mapping or binding')
    domain=report.get('domain');coverage=qualification.get('coverage',{}).get('domain')
    if not isinstance(domain,dict) or set(domain)!={'x','u','d'} or not isinstance(coverage,dict):raise ContractError('Candidate must retain its qualified rollout x/u/d domain')
    from .matlab_expert import validate_coverage_domain
    domain=validate_coverage_domain(domain,selection['physical']);report['domain']=domain
    for key,variables in [('x',selection['physical'].states),('u',selection['physical'].controls),('d',selection['physical'].disturbances)]:
        box=np.asarray(domain[key],dtype=np.float64).reshape(-1,2);bound=np.asarray(coverage[key],dtype=np.float64).reshape(-1,2)
        if box.shape!=(len(variables),2) or bound.shape!=box.shape or not np.isfinite(box).all() or np.any(box[:,0]>=box[:,1]) or np.any(box[:,0]<bound[:,0]) or np.any(box[:,1]>bound[:,1]):raise ContractError('Candidate domain differs from qualified model coverage: '+key)
    return {**selection,'candidate_id':candidate_id,'candidate_root':root,'candidate_meta':meta,'candidate_descriptor':descriptor,
        'candidate_report':report,'frozen_evaluation':frozen,'columns':columns}


def normalize_original_evaluation(selection,config):
    """Static pre-training normalization; no Plant, expert or NN is executed."""
    if not isinstance(config,dict) or set(config)-{'scenarios','evaluation','benchmark','plan_refs','condition_source'}:raise ContractError('Unknown original PGAC evaluation setting')
    if not isinstance(config.get('scenarios'),list) or not config['scenarios']:raise ContractError('Review all explicit original validation/test scenarios before evaluation')
    objective=evaluation_config(config.get('evaluation'))
    if objective.get('primary_metric') == 'tracking_rmse':
        tracking_index(objective, selection['physical'])
    plan,reason=ep._evaluation_plan(selection,config);bound,_=ep._evaluation_plan(selection,{})
    if plan is None:raise ContractError(reason)
    identity=lambda row:canonical_hash({'condition':ep._condition_hash(row),'steps':row['steps'],'split':row['split']})
    if not plan['split']['validation'] or not plan['split']['test']:
        raise ContractError('PGAC requires independent validation and test conditions')
    mode = config.get('condition_source', 'exact_bound')
    if mode == 'fresh_holdout':
        collection = read_json(selection['dataset_root']/'collection-plan.json')
        ensure_new_physical_conditions(collection['trajectories'], plan['trajectories'])
    elif mode != 'exact_bound' or sorted(map(identity,plan['trajectories']))!=sorted(map(identity,bound['trajectories'])):
        raise ContractError('PGAC comparison must contain every exact original bound validation/test condition and duration')
    i=selection['physical'];logical=3*sum(row['steps'] for row in plan['trajectories'])*(2*i.nx+3*i.nu+3*i.ny+i.nd+len(selection['expert']['observations'])+8)
    if logical>5_000_000:raise ContractError('One three-controller original evaluation exceeds the five-million-value batch boundary; use smaller confirmed condition batches')
    return {'scenarios':copy.deepcopy(config['scenarios']),'evaluation':objective,
            **({'condition_source':mode} if 'condition_source' in config else {}),
            **({'benchmark':ep.benchmark_config(config['benchmark'])} if 'benchmark' in config else {})}


def _plan(selection,config):
    normalized=normalize_original_evaluation(selection,config)
    if normalized!=selection['frozen_evaluation']:raise ContractError('Original evaluation cases/objective changed after PGAC training')
    plan,_=ep._evaluation_plan(selection,normalized)
    return plan,normalized['evaluation'],normalized.get('benchmark')


def _subplan(plan,part,spec=None):
    result=copy.deepcopy(plan);result['trajectories']=[row for row in result['trajectories'] if row['split']==part]
    result['split']={name:[row['trajectory_id'] for row in result['trajectories'] if row['split']==name] for name in ['train','validation','test']}
    if spec is not None:result['expert_spec_hash']=canonical_hash(spec)
    result.pop('plan_hash',None);result['plan_hash']=canonical_hash(result);return result


def epoch_zero_original_validation(workspace, selection, original, context):
    """Run the immutable initial actor before updates, without expert solves or test rollouts."""
    from .model_adapters import load_python_adapter
    from .plants import _TorchAdapter

    plan, reason = ep._evaluation_plan(selection, original)
    columns, mapping_error = ep._features(selection)
    if plan is None or columns is None:
        raise ContractError(reason or mapping_error)
    validation = _subplan(plan, 'validation')
    record = {'epoch':0, 'policy_id':selection['policy_id'], 'plant_id':selection['plant_id'],
              'bundle_weight_sha256':file_hash(selection['policy_root']/'bundle/model.pt'),
              'partition':'validation', 'plan_hash':validation['plan_hash'], 'expert_solves':0}
    if selection['expert']['backend'] == 'matlab_function':
        return {**record, 'status':'deferred_to_native_batch', 'student_steps':0,
                'reason':'The original MATLAB Plant runs only in a native Host batch. The final comparison includes the frozen initial Actor.'}
    policy = load_external_policy(selection['policy_root'])
    actor = ep._PolicyAdapter(policy, selection['expert'], columns)
    plant = (load_python_adapter(selection['plant_root'], selection['plant_spec'],
                                 expected_file_hashes=selection['plant_material']['files'])
             if selection['plant_spec'] is not None else _TorchAdapter(workspace, selection['plant_id']))
    try:
        try:
            result = _collect_python(plant, actor, validation, context)
        except ExpertCollectionCancelled:
            raise
        except ExpertCollectionStopped as error:
            result = {'status':error.report['status'], 'arrays':error.arrays, 'report':error.report}
        result['action_constraints'] = read_json(selection['dataset_root']/'action_constraints.json')
        score = quadratic_result(result, selection['physical'], validation, original['evaluation'])
        return {**record, 'student_steps':len(result['arrays']['time']), 'status':result['status'], 'score':score}
    finally:
        plant.close()


def quadratic_result(result,physical,plan,objective,domain=None):
    """Recompute score and hard feasibility from each controller's own rows."""
    objective=evaluation_config(objective);a=result['arrays'];records=[]
    target = tracking_index(objective, physical) if objective.get('primary_metric') == 'tracking_rmse' else None
    tracking_records = []
    yr=np.asarray([v.upper-v.lower for v in physical.outputs]);ur=np.asarray([v.upper-v.lower for v in physical.controls])
    constraints=read_json(Path(result['constraints_path'])) if 'constraints_path' in result else result.get('action_constraints')
    if not isinstance(constraints,dict):raise ContractError('Original evaluation must retain inherited action constraints')
    rate=constraints['rate_bounds'];complete=result['status']=='completed';expected=sum(row['steps'] for row in plan['trajectories'])
    if len(a['time'])!=expected:complete=False
    checks={'completed_all_trajectories':bool(complete),'state':True,'output':True,'input':True,'input_rate':True,'causal_chain':True,'finite':True,'qualified_domain':True,'subtick_coverage':True}
    if domain is not None:
        for name,key in [('x','x'),('next_x','x'),('u','u'),('d','d')]:
            bounds=np.asarray(domain[key],dtype=np.float64).reshape(-1,2);raw=np.asarray(a[name])
            checks['qualified_domain']&=bool(np.isfinite(raw).all() and np.all(raw>=bounds[:,0]) and np.all(raw<=bounds[:,1]))
        guard=result.get('coverage_guard',result.get('report',{}).get('coverage_guard',{}));ticks=expected*plan['plant_substeps']
        checks['subtick_coverage']=bool(guard.get('enabled') is True and guard.get('domain_hash')==canonical_hash(domain) and guard.get('status')=='passed' and guard.get('violations')==0
            and all(type(guard.get(key)) is int and guard[key]==ticks for key in ['before_checks','after_checks','passed_subticks']))
        # An empty safe prefix is not evidence that the complete original run
        # remained in coverage; include the actual subtick guard outcome.
        checks['qualified_domain']&=checks['subtick_coverage']
    for name,variables in [('x',physical.states),('next_x',physical.states),('plant_y',physical.outputs),('next_y',physical.outputs),('u',physical.controls)]:
        raw=np.asarray(a[name]);lo=np.asarray([v.lower for v in variables]);hi=np.asarray([v.upper for v in variables]);finite=np.isfinite(raw).all();checks['finite']&=bool(finite)
        key='state' if name in {'x','next_x'} else 'output' if name in {'plant_y','next_y'} else 'input'
        checks[key]&=bool(finite and np.all(raw>=lo-1e-6) and np.all(raw<=hi+1e-6))
    for condition in plan['trajectories']:
        indexes=np.flatnonzero(a['trajectory_id']==condition['trajectory_id']);count=len(indexes)
        if count!=condition['steps']:complete=False
        if not count:records.append({'trajectory_id':condition['trajectory_id'],'score':None,'steps':0});continue
        u,previous=np.asarray(a['u'][indexes]),np.asarray(a['previous_u'][indexes]);x=np.asarray(a['x'][indexes]);xn=np.asarray(a['next_x'][indexes])
        checks['causal_chain']&=bool(np.allclose(x[0],condition['x0'],atol=1e-12,rtol=0) and np.allclose(previous[0],condition['initial_action'],atol=1e-12,rtol=0)
            and np.allclose(x[1:],xn[:-1],atol=1e-12,rtol=0) and np.allclose(previous[1:],u[:-1],atol=1e-12,rtol=0)
            and np.allclose(a['time'][indexes],condition['time'][:count],atol=1e-12,rtol=0)
            and np.allclose(a['reference'][indexes],scenario_series(condition,'reference')[:count],atol=1e-12,rtol=0)
            and np.allclose(a['d'][indexes],scenario_series(condition,'disturbance')[:count],atol=1e-12,rtol=0))
        if rate is not None:
            bounds=np.asarray(rate);delta=u-previous;checks['input_rate']&=bool(np.all(delta>=bounds[:,0]-1e-6) and np.all(delta<=bounds[:,1]+1e-6))
        tracking=np.mean(((a['next_y'][indexes]-a['reference'][indexes])/yr)**2,axis=1)
        action=np.mean((u/ur)**2,axis=1);increment=np.mean(((u-previous)/ur)**2,axis=1)
        terms={'tracking':float(np.mean(tracking)),'action':float(np.mean(action)),'increment':float(np.mean(increment))}
        score=objective['q']*terms['tracking']+objective['r']*terms['action']+objective['s']*terms['increment']
        checks['finite']&=math.isfinite(score)
        records.append({'trajectory_id':condition['trajectory_id'],'family':condition.get('family'),'noise_seed':condition.get('noise_seed'),
                        'steps':count,'terms':terms,'score':score if math.isfinite(score) else None,
                        'tracking_rmse_physical':np.sqrt(np.mean((a['next_y'][indexes]-a['reference'][indexes])**2,axis=0)).tolist(),
                        'peak_abs_state':np.maximum(np.abs(x).max(axis=0),np.abs(xn).max(axis=0)).tolist(),
                        'peak_abs_action':np.abs(u).max(axis=0).tolist(),'peak_abs_increment':np.abs(u-previous).max(axis=0).tolist()})
        if target is not None:
            tracking_records.append({'trajectory_id':condition['trajectory_id'], 'name':condition.get('name'),
                                     'family':condition.get('family'), 'noise_seed':condition.get('noise_seed'),
                                     'tracking_rmse':records[-1]['tracking_rmse_physical'][target],
                                     'action_rms':math.sqrt(terms['action']), 'increment_rms':math.sqrt(terms['increment'])})
    checks['completed_all_trajectories']&=bool(complete)
    feasible=all(checks.values());score=float(np.mean([row['score'] for row in records])) if feasible else None
    tracking_report = {}
    if target is not None:
        comparable = complete and checks['causal_chain'] and checks['finite']
        tracking_report['tracking'] = tracking_summary(tracking_records) if comparable else None
    return {'feasible':bool(feasible),'score':score,'checks':checks,'per_scenario':records,**tracking_report,
        'aggregation':'mean per-control-step normalized q/r/s, equal mean across complete scenarios','internal_subticks':'S09 collector checks every physical state/output subtick; rows record the next control tick',
        'qualified_domain_scope':'actual original before x/u/d and after x at every physical Plant dt subtick, plus logged control endpoints; not a proof of joint coverage' if domain is not None else 'not_applied_to_expert_or_retained_imitation'}


def _passes_performance_gate(baseline, candidate, objective, *, validation):
    tol = objective['comparison_atol']
    improvement = baseline['score'] - candidate['score']
    minimum = baseline['score'] * objective.get('min_relative_improvement', 0.)
    if (validation and improvement <= tol) or improvement + tol < minimum:
        return False
    if 'max_worst_case_relative_regression' in objective:
        base = {row['trajectory_id']:row['score'] for row in baseline['per_scenario']}
        limit = objective['max_worst_case_relative_regression']
        return all(row['score'] <= base[row['trajectory_id']] * (1.+limit) + tol
                   for row in candidate['per_scenario'])
    return True


def _expert_quality(score, expert, objective):
    ratio = objective.get('max_tracking_rmse_expert_ratio')
    if ratio is None:
        return True
    if not expert or not expert['feasible'] or not expert.get('tracking') or not score.get('tracking'):
        return False
    return not tracking_less(expert['tracking']['tracking_rmse'] * ratio, score['tracking']['tracking_rmse'])


def validation_choice(scores,objective,*,candidate_eligible=True,baseline_release_eligible=True):
    baseline,candidate=scores['imitation'],scores['candidate'];objective=evaluation_config(objective)
    gate = _release_comparison(baseline,candidate,objective,validation=True,expert=scores.get('expert'))
    if candidate_eligible and candidate['feasible'] and gate['passed']:choice='candidate';reason='candidate_strictly_better_on_original_validation' if baseline['feasible'] else 'candidate_only_feasible_original_validation'
    elif baseline_release_eligible and baseline['feasible'] and _expert_quality(baseline,scores.get('expert'),objective):choice='imitation';reason='feasible_imitation_retained_without_required_improvement'
    else:choice=None;reason='no_approved_validation_fallback'
    return {'choice':choice,'reason':reason,'candidate_eligible':bool(candidate_eligible),'baseline_release_eligible':bool(baseline_release_eligible),'scores':scores,'comparison_atol':objective['comparison_atol'],'selection_partition':'validation','test_used':False,
            **({'tracking_comparison':gate} if objective.get('primary_metric')=='tracking_rmse' else {})}


def _release_comparison(baseline,candidate,objective,*,validation,expert=None):
    if objective.get('primary_metric')=='tracking_rmse':
        gate = tracking_gate(baseline.get('tracking'),candidate.get('tracking'),objective,validation=validation)
        if 'max_tracking_rmse_expert_ratio' in objective:
            gate['expert_rmse'] = ((expert or {}).get('tracking') or {}).get('tracking_rmse')
            gate['max_tracking_rmse_expert_ratio'] = objective['max_tracking_rmse_expert_ratio']
            gate['checks']['expert_tracking_limit'] = _expert_quality(candidate,expert,objective)
            gate['passed'] = all(gate['checks'].values())
        return gate
    return {'passed':candidate['feasible'] and (not baseline['feasible'] or
            _passes_performance_gate(baseline,candidate,objective,validation=validation))}


def final_acceptance(selection,scores,objective):
    """Binary gate for the already frozen version; no alternate epoch search."""
    chosen=selection['choice'];baseline,candidate=scores['imitation'],scores['candidate'];objective=evaluation_config(objective)
    validation_scores=selection['scores']
    baseline_approved=(selection.get('baseline_release_eligible',True) and baseline['feasible'] and validation_scores['imitation']['feasible']
                       and _expert_quality(baseline,scores.get('expert'),objective)
                       and _expert_quality(validation_scores['imitation'],validation_scores.get('expert'),objective))
    if chosen=='candidate':
        accepted=candidate['feasible'] and _release_comparison(baseline,candidate,objective,validation=False,expert=scores.get('expert'))['passed']
        if accepted:return {'selected_version':'candidate','candidate_accepted':True,'approved':True,'reason':'fixed_candidate_passed_original_test'}
        return {'selected_version':'imitation' if baseline_approved else None,'candidate_accepted':False,'approved':bool(baseline_approved),
            'reason':'fixed_candidate_rejected_existing_feasible_baseline_retained' if baseline_approved else 'fixed_candidate_rejected_no_approved_fallback'}
    if chosen=='imitation' and baseline_approved:return {'selected_version':'imitation','candidate_accepted':False,'approved':True,'reason':'fixed_validation_baseline_passed_original_test'}
    return {'selected_version':None,'candidate_accepted':False,'approved':False,'reason':'no_approved_fallback_no_test_driven_candidate_selection'}


def _candidate_eligible(selection):
    report=selection['candidate_report']
    # The trainer must explicitly attest its verified domain contract; absence
    # cannot turn an unchecked rollout into a deployment candidate.
    if report.get('rollout_domain_checks_passed') is not True:
        return False
    if not _baseline_release_eligible(selection):
        initial, selected = report.get('initial_weights_sha256'), report.get('selected_weights_sha256')
        return (report.get('optimizer_updates', 0) > 0 and isinstance(initial, str)
                and isinstance(selected, str) and selected != initial)
    return True


def _baseline_release_eligible(selection):
    return selection['training_seed']['release_eligible'] is True


def _validation_choice(selection, scores, objective):
    return validation_choice(scores, objective, candidate_eligible=_candidate_eligible(selection),
                             baseline_release_eligible=_baseline_release_eligible(selection))


def _verify_native_tracking(native, expected):
    if expected is None and (native is None or native == []):
        return
    def matches(left, right):
        return isinstance(left,dict) and all(type(left.get(k)) in (int,float) and
            math.isclose(left[k],right[k],abs_tol=0.,rel_tol=1e-12) for k in RMS_FIELDS)
    if expected is None or not matches(native,expected):
        raise ContractError('Native tracking metrics differ from independent physical-row recomputation')
    rows = native.get('per_scenario')
    if isinstance(rows,dict):  # MATLAB encodes a scalar struct array as one object.
        rows = [rows]
    if not isinstance(rows,list) or len(rows)!=len(expected['per_scenario']):
        raise ContractError('Incomplete native tracking metrics')
    for row,target in zip(rows,expected['per_scenario']):
        if not matches(row,target) or row.get('trajectory_id')!=target['trajectory_id']:
            raise ContractError('Native per-trajectory tracking metrics differ from recorded original rows')


def _save_results(stage,phase,results):
    hashes={}
    for name,result in results.items():
        path=stage.root/(phase+'-'+name+'-rollout.npz');np.savez_compressed(path,**result['arrays']);hashes[name]=file_hash(path)
        atomic_json(stage.root/(phase+'-'+name+'-diagnostics.json'),result['diagnostics'])
    return hashes


def _scores(selection,results,plan,objective):
    constraints=read_json(selection['dataset_root']/'action_constraints.json')
    return {name:quadratic_result({**result,'action_constraints':constraints},selection['physical'],plan,objective,
        selection['candidate_report']['domain'] if name=='candidate' else None) for name,result in results.items()}


def _publish(stage,selection,config,context,plan,objective,results,decision,selection_sha,acceptance,benchmark=None):
    phase_scores={part:_scores(selection,results[part],_subplan(plan,part),objective) for part in ['validation','test']}
    reports={part:{name:{'status':value['status'],'report':value['report'],'metrics':ep._metrics({**value,'rate_bounds':selection['expert'].get('input_rate_bounds')},selection['physical'],_subplan(plan,part),{}),
        'quadratic':phase_scores[part][name],'rollout_file':part+'-'+name+'-rollout.npz','feedback':'own states and actual previous applied action; no teacher forcing'} for name,value in results[part].items()} for part in results}
    for part,group in results.items():
        for name,value in group.items():
            reports[part][name]['plant_timing']=value.get('plant_timing',{'status':'not_separately_instrumented','included_in_controller_benchmark':False})
            reports[part][name]['coverage_guard']=value.get('coverage_guard',value['report'].get('coverage_guard'))
    selected=acceptance['selected_version'];source_root=selection['candidate_root'] if selected=='candidate' else selection['policy_root']
    if selected is not None:
        policy=load_external_policy(source_root)
        export_external_policy_state(stage.root/'bundle',policy.network.state_dict(),read_json(source_root/'bundle/network.json'),selection['policy_meta']['interface'],
            read_json(source_root/'bundle/scaler.json'),read_json(source_root/'bundle/action_constraints.json'),read_json(source_root/'bundle/physical_context.json'),
            provenance={'source_mapping':selection['data'].get('source_mapping',{}),'selected_version':selected,'candidate':selection['candidate_id'],'imitation_policy':selection['policy_id'],'training_seed':selection['training_seed'],
                'selection_sha256':selection_sha,'algorithm':'differentiable_physical_rollout_policy_gradient','learned_critic':False,
                'pgac_candidate_domain':selection['candidate_report']['domain'],'online_ood_fallback_implemented':False})
    descriptor={'schema_version':1,'representation':'external_optimized_policy','bundle':'bundle' if selected is not None else None,'selected_version':selected,
        'candidate':selection['candidate_id'],'imitation_policy':selection['policy_id'],'training_seed':selection['training_seed'],'external_expert_dataset':selection['dataset_id'],'expert':selection['expert_id'],'plant':selection['plant_id'],
        'rollout_model':selection['candidate_descriptor']['rollout_model'],'model_validation':selection['candidate_descriptor']['model_validation']}
    report={'schema_version':1,'status':'completed' if acceptance['approved'] else 'rejected','algorithm':'differentiable_physical_rollout_policy_gradient','learned_critic':False,
        **descriptor,'original_evaluation_config':selection['frozen_evaluation'],'plan':plan,'selection':decision,'selection_sha256':selection_sha,
        'final_acceptance':acceptance,'closed_loop':reports,'versions':{'expert':selection['expert_id'],'imitation':selection['policy_id'],'optimized_candidate':selection['candidate_id']},
        'comparison_roles':{'expert':'original_expert','imitation':selection['training_seed']['initialization']+'_initial_actor','candidate':'selected_pgac_actor'},
        'controller_benchmark':benchmark or {'status':'not_requested','scope':'No new latency claim; prior S10 timing remains separate'},
        'test_used_for_checkpoint_or_hyperparameter_selection':False,'final_test_rule':'Accept the validation-selected candidate on the frozen original test. Fallback requires a previously release-eligible imitation policy passing validation and test.',
        'original_plant':'exact immutable baseline external-expert-dataset ancestor','action_rate_semantics':'per control decision; hold action over all original Plant subticks',
        'physical_degradation_reported':True,'improvement_required_for_stage_completion':False,'stability_proof':False,'confirmation_sources':context.case_confirmation_sources}
    report['deployment_scope']={'candidate_domain':selection['candidate_report']['domain'],'original_domain_checks':'logged control-tick x/next_x/u/d',
        'original_physical_bounds':'checked at every Plant subtick','original_candidate_domain':'before x/u/d and after x at every actual Plant dt subtick',
        'online_ood_fallback':'not_implemented_by_standalone_MLP; an external domain guard is required for deployment','joint_coverage_or_global_stability_proved':False}
    if objective.get('primary_metric')=='tracking_rmse':
        target=selection['physical'].outputs[tracking_index(objective,selection['physical'])]
        report['engineering_objective']={'primary_metric':'tracking_rmse','output':target.name,'unit':target.unit,
            'aggregation':'per-trajectory physical tracking RMSE, equal weight across conditions',
            'action_metrics':'per-trajectory RMS of control or increment divided by each full action range, then equal condition mean',
            'gates':{part:_release_comparison(scores['imitation'],scores['candidate'],objective,validation=part=='validation',expert=scores['expert'])
                     for part,scores in phase_scores.items()},
            'candidate_vs_imitation':{part:paired_tracking_report(scores['imitation']['tracking'],scores['candidate']['tracking'])
                                      for part,scores in phase_scores.items()}}
    from .inspection import pgac_report_summary
    atomic_json(stage.root/'pgac-summary.json',pgac_report_summary(report))
    atomic_json(stage.root/'policy.json',descriptor);atomic_json(stage.root/'report.json',report)
    (stage.root/'README.md').write_text(
        'Original-Plant PGAC comparison\n\n'
        f"Initial Actor: {selection['training_seed']['initialization']}. "
        f"Eligible as a fallback: {decision['baseline_release_eligible']}. "
        f"Release decision: {acceptance['reason']}.\n\n"
        'See report.json for engineering metrics and selection.json for the decision frozen before test. '
        'Each controller used its own closed-loop trajectory and previous applied action. '
        'The action and state domain checks cover the recorded finite scenarios. '
        'Deployment requires an external guard for the domain declared in the report.\n',
        encoding='utf-8')
    return stage.publish({'status':'verified' if acceptance['approved'] else 'rejected','original_plant_test_accepted':acceptance['approved'],
        'candidate_accepted':acceptance['candidate_accepted'],'baseline_retained':selected=='imitation','stability_proof':False},
        source={'algorithm':report['algorithm'],**descriptor,'selection_sha256':selection_sha},activate=bool(acceptance['approved']))


def _python_evaluation(workspace,selection,config,context,plan,objective,settings):
    from .expert_adapter import load_external_expert
    from .model_adapters import load_python_adapter
    from .plants import _TorchAdapter
    expert=load_external_expert(selection['expert_root'],selection['expert'],expected_file_hashes=selection['expert_material']['files'])
    baseline=load_external_policy(selection['policy_root']);candidate=load_external_policy(selection['candidate_root'])
    controllers={'expert':expert,'imitation':ep._PolicyAdapter(baseline,selection['expert'],selection['columns']),'candidate':ep._PolicyAdapter(candidate,selection['expert'],selection['columns'])}
    parents=[selection[key] for key in ['candidate_id','policy_id','dataset_id','expert_id','plant_id']]
    old_threads=torch.get_num_threads();torch.set_num_threads(1);results={};benchmark=None
    try:
        with workspace.stage('external_optimized_policy',DataInterface.parse(selection['policy_meta']['interface']),parents,config,compatible_parents=False) as stage:
            try:
                with threadpoolctl.threadpool_limits(limits=1):
                    for phase in ['validation','test']:
                        subplan=_subplan(plan,phase);results[phase]={}
                        for name,controller in controllers.items():
                            context.check();original=load_python_adapter(selection['plant_root'],selection['plant_spec'],expected_file_hashes=selection['plant_material']['files']) if selection['plant_spec'] is not None else _TorchAdapter(workspace,selection['plant_id'])
                            plant=ep._TimedPlant(_CoveragePlant(original,selection['candidate_report']['domain']) if name=='candidate' else original)
                            try:
                                try:result=_collect_python(plant,controller,subplan,context)
                                except ExpertCollectionCancelled:raise
                                except ExpertCollectionStopped as error:result={'status':error.report['status'],'arrays':error.arrays,'report':error.report,'diagnostics':error.diagnostics}
                                result['plant_timing']=plant.describe()
                                if name=='candidate':result['coverage_guard']=copy.deepcopy(result['plant_timing']['coverage_guard'])
                                results[phase][name]=result
                            finally:plant.close()
                        hashes=_save_results(stage,phase,results[phase])
                        if phase=='validation':
                            decision=_validation_choice(selection,_scores(selection,results[phase],subplan,objective),objective)
                            snapshot={'schema_version':1,'phase':'frozen_before_any_test_rollout','candidate':selection['candidate_id'],'imitation_policy':selection['policy_id'],
                                'plan_hash':plan['plan_hash'],'evaluation':objective,'decision':decision,'validation_rollout_sha256':hashes,
                                'candidate_weight_sha256':file_hash(selection['candidate_root']/'bundle/model.pt'),'baseline_weight_sha256':file_hash(selection['policy_root']/'bundle/model.pt')}
                            atomic_json(stage.root/'selection.json',snapshot);selection_sha=file_hash(stage.root/'selection.json');context.progress('pgac_original_validation_selection_frozen',selection_sha256=selection_sha,choice=decision['choice'])
                    acceptance=final_acceptance(decision,_scores(selection,results['test'],_subplan(plan,'test'),objective),objective)
                    if settings:
                        left=ep._benchmark_python(expert,baseline,selection['columns'],results['test']['expert'],settings,context)
                        right=ep._benchmark_python(expert,candidate,selection['columns'],results['test']['expert'],settings,context)
                        median=right['imitation']['median']
                        benchmark={**left,'candidate':right['imitation'],'expert_repeated_for_candidate_pair':right['expert'],
                            'candidate_speedup_median':None if median<=0 else left['expert']['median']/median,
                            'scope':left['scope']+' Both neural versions use exactly the same recorded physical expert contexts. Expert was measured again for the candidate pair; both raw measurements are retained, displayed ratios use the displayed expert median.'}
                    return _publish(stage,selection,config,context,plan,objective,results,decision,selection_sha,acceptance,benchmark)
            except Exception as error:
                for part,value in results.items():_save_results(stage,part,value)
                atomic_json(stage.root/'report.json',{'status':'cancelled' if isinstance(error,Cancelled) else 'failed','failure':{'type':type(error).__name__,'message':str(error)},'candidate':selection['candidate_id'],'policy_replacement':'not_performed','test_selection':'not_performed'})
                raise
    finally:expert.close();torch.set_num_threads(old_threads)


def evaluate_external_pgac(workspace,candidate_id,config,context=None,request=None):
    context=context or OperationContext();context.check();selection=_selection(workspace,candidate_id);plan,objective,settings=_plan(selection,config)
    if selection['expert']['backend']=='matlab_function':return _matlab_evaluation(workspace,selection,config,context,plan,objective,settings)
    return _python_evaluation(workspace,selection,config,context,plan,objective,settings)


def _matlab_evaluation(workspace,selection,config,context,plan,objective,settings):
    from .matlab_expert import prepare_matlab_expert_manifest,load_matlab_expert_batch
    adapters={'expert':selection['expert']};roots={'expert':selection['expert_root'],'imitation':selection['policy_root'],'candidate':selection['candidate_root']}
    for name,meta in [('imitation',selection['policy_meta']),('candidate',selection['candidate_meta'])]:
        adapter,reason=ep._matlab_adapter({**selection,'policy_root':roots[name],'policy_meta':meta})
        if adapter is None:raise ContractError('Original MATLAB PGAC comparison is not applicable: '+str(reason))
        adapters[name]=adapter
    phase=os.environ.get('CONTROL_MATLAB_PHASE');raw=context._case_raw_request;digest=os.environ.get('CONTROL_MATLAB_REQUEST_SHA256','');nonce=os.environ.get('CONTROL_MATLAB_NONCE','')
    if not context._case_receipt_body or phase not in {'prepare','finalize'} or not raw or hashlib.sha256(raw.encode()).hexdigest()!=digest or not re.fullmatch(r'[a-f0-9-]{36}',nonce):
        raise ContractError('Original MATLAB PGAC evaluation requires one exact-request-bound native Host batch, not Engine or pointwise MCP')
    exchange=Path(os.environ.get('CONTROL_MATLAB_EXCHANGE_DIR','')).resolve()
    if exchange.parent!=(workspace.path/'.case-plans/matlab-exchanges').resolve() or exchange.name!=nonce:raise ContractError('PGAC exchange escaped the confirmed workspace')
    versions={name:ep._version(workspace,selection[key]) for name,key in [('policy_version','policy_meta'),('candidate_version','candidate_meta'),('dataset_version','dataset_meta'),
        ('expert_version','expert_meta'),('expert_material_version','expert_material'),('plant_version','plant_meta'),('plant_material_version','plant_material')]}
    eligibility={'candidate_eligible':_candidate_eligible(selection),'baseline_release_eligible':_baseline_release_eligible(selection)}
    spec_hash=canonical_hash({'controllers':adapters,'plant':selection['plant_spec'],'evaluation':objective,'benchmark':settings,**eligibility,'candidate_domain':selection['candidate_report']['domain'],**versions})
    expected={'schema_version':1,'nonce':nonce,'request_sha256':digest,'spec_hash':spec_hash,**versions}
    common={'request_sha256':digest,'nonce':nonce,'plant_version':versions['plant_version'],'plant_material_version':versions['plant_material_version']}
    child_versions={'expert':{'expert_version':versions['expert_version'],'expert_material_version':versions['expert_material_version']},
        'imitation':{'expert_version':versions['policy_version'],'expert_material_version':versions['policy_version']},
        'candidate':{'expert_version':versions['candidate_version'],'expert_material_version':versions['candidate_version']}}
    with workspace.lock('evaluate_external_pgac'):
        if phase=='prepare':
            exchange.mkdir(parents=True,exist_ok=False);children={}
            for part in ['validation','test']:
                children[part]={}
                for name in NAMES:
                    children[part][name]=prepare_matlab_expert_manifest(adapters[name],roots[name],selection['plant_spec'],selection['plant_root'],_subplan(plan,part,adapters[name]),
                        exchange_dir=exchange/part/name,**common,**child_versions[name],coverage_domain=selection['candidate_report']['domain'] if name=='candidate' else None)
            document={**expected,'kind':'control-matlab-pgac-evaluation-v1','plan':plan,'evaluation':objective,'benchmark':settings,**eligibility,'candidate_domain':selection['candidate_report']['domain'],
                'children':children,'selection_path':str(exchange/'selection.json'),'result_path':str(exchange/'result.json'),'batch_kind':'external_pgac_evaluation'}
            path=exchange/'manifest.json';atomic_json(path,document)
            return {'status':'verified','matlab_phase':'prepared','manifest_path':str(path),'manifest_sha256':file_hash(path),'exchange_dir':str(exchange),
                'result_path':document['result_path'],'request_sha256':digest,'nonce':nonce,'plan_hash':plan['plan_hash'],'batch_kind':'external_pgac_evaluation'}
        path=Path(os.environ.get('CONTROL_MATLAB_RESULT_PATH','')).resolve();digest_result=os.environ.get('CONTROL_MATLAB_RESULT_SHA256','')
        if path!=exchange/'result.json' or not re.fullmatch('[a-f0-9]{64}',digest_result) or path.stat().st_size>256*1024*1024 or file_hash(path)!=digest_result:raise ContractError('PGAC result differs from the native Host-observed bytes')
        document=read_json(exchange/'manifest.json');result=read_json(path)
        if (document.get('kind')!='control-matlab-pgac-evaluation-v1' or result.get('kind')!='control-matlab-pgac-evaluation-result-v1' or
            any(document.get(k)!=v or result.get(k)!=v for k,v in expected.items()) or document.get('plan')!=plan or document.get('evaluation')!=objective or document.get('benchmark')!=settings or
            any(document.get(key) is not value for key,value in eligibility.items()) or document.get('candidate_domain')!=selection['candidate_report']['domain'] or document.get('result_path')!=str(path) or result.get('plan_hash')!=plan['plan_hash']):
            raise ContractError('PGAC native source versions, objective, conditions or request identity changed')
        results={};selection_path=exchange/'selection.json'
        if not selection_path.is_file() or selection_path.stat().st_size>4*1024*1024:raise ContractError('PGAC native validation selection snapshot is missing or oversized')
        selection_sha=file_hash(selection_path)
        if result.get('selection_sha256')!=selection_sha or result.get('test_started_after_selection') is not True or result.get('test_selection_sha256')!={name:selection_sha for name in NAMES}:
            raise ContractError('PGAC test batches were not bound to the frozen pre-test selection bytes')
        frozen=read_json(selection_path)
        if frozen.get('phase')!='frozen_before_any_test_rollout' or frozen.get('evaluation')!=objective or frozen.get('plan_hash')!=plan['plan_hash'] or frozen.get('request_sha256')!=digest or frozen.get('nonce')!=nonce:
            raise ContractError('PGAC native validation selection snapshot has a different confirmed contract')
        for part in ['validation','test']:
            results[part]={}
            for name in NAMES:
                child_manifest=exchange/part/name/'manifest.json';prepared=document.get('children',{}).get(part,{}).get(name,{})
                if prepared.get('manifest_path')!=str(child_manifest) or prepared.get('manifest_sha256')!=file_hash(child_manifest):raise ContractError('PGAC child manifest changed')
                child=exchange/part/name/'result.json';child_sha=result.get('children',{}).get(part,{}).get(name)
                if not isinstance(child_sha,str) or file_hash(child)!=child_sha:raise ContractError('PGAC original-source child result hash changed')
                results[part][name]=load_matlab_expert_batch(adapters[name],selection['plant_spec'],_subplan(plan,part,adapters[name]),result_path=child,result_sha256=child_sha,**common,**child_versions[name],
                    coverage_domain=selection['candidate_report']['domain'] if name=='candidate' else None)
        scores=_scores(selection,results['validation'],_subplan(plan,'validation'),objective);decision=_validation_choice(selection,scores,objective)
        native_decision=frozen.get('decision',{});native_choice=native_decision.get('choice');native_choice=None if native_choice==[] else native_choice
        if native_choice!=decision['choice'] or native_decision.get('reason')!=decision['reason'] or any(native_decision.get(key) is not value for key,value in eligibility.items()):
            raise ContractError('Native original validation choice disagrees with independent Python recomputation')
        for name in NAMES:
            native=native_decision.get('scores',{}).get(name,{})
            if native.get('feasible')!=scores[name]['feasible']:raise ContractError('Native original validation hard feasibility differs')
            value=native.get('score');value=None if value==[] else value
            if scores[name]['score'] is None and value is not None or scores[name]['score'] is not None and (type(value) not in {int,float} or not math.isclose(value,scores[name]['score'],abs_tol=1e-12,rel_tol=1e-12)):
                raise ContractError('Native q/r/s objective differs from independent physical-row recomputation')
            if objective.get('primary_metric')=='tracking_rmse':
                _verify_native_tracking(native.get('tracking'),scores[name]['tracking'])
        acceptance=final_acceptance(decision,_scores(selection,results['test'],_subplan(plan,'test'),objective),objective)
        all_complete=all(child['status']=='completed' for group in results.values() for child in group.values())
        expected_status='completed' if all_complete else 'partial' if any(len(child['arrays']['time']) for group in results.values() for child in group.values()) else 'failed'
        if result.get('status')!=expected_status:raise ContractError('PGAC native terminal status contradicts its actual valid prefixes')
        benchmark=result.get('controller_benchmark',{'status':'not_requested'})
        if settings:
            if benchmark.get('status')!='completed' or benchmark.get('settings')!=settings or benchmark.get('matlab_max_computational_threads')!=1:raise ContractError('PGAC timing did not complete under the frozen settings')
            for name in NAMES:
                values=ep._stats(benchmark.get(name,{}).get('raw_seconds'))
                if values['samples']!=settings['repeats']:raise ContractError('PGAC timing repeat count differs')
                benchmark[name]=values
        parents=[selection[key] for key in ['candidate_id','policy_id','dataset_id','expert_id','plant_id']]
        with workspace.stage('external_optimized_policy',DataInterface.parse(selection['policy_meta']['interface']),parents,config,compatible_parents=False) as stage:
            for part,values in results.items():_save_results(stage,part,values)
            (stage.root/'selection.json').write_bytes(selection_path.read_bytes())
            return _publish(stage,selection,config,context,plan,objective,results,decision,selection_sha,acceptance,benchmark)
