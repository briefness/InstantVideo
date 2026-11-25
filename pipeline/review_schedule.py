"""动作的拍摄分配与完成结论需要的画面分别计算。"""
import re

from pipeline.assessment_scope import local_assessment
from pipeline.completion_intent import source_goals
from pipeline.goal_allocation import requirement_key, requirement_text


def shot_questions(catalog: dict) -> dict:
    view = local_assessment(catalog)
    for key, criterion in view['criteria'].items():
        original = catalog['criteria'][key]
        if original.get('local_units'):
            units = original['local_units']
        elif original.get('execution_scope') and catalog.get('execution_semantics') == 'intent-bounded-v1':
            scope = original['execution_scope']
            units = [{k:u[k] for k in ('shot_id','beat_index','actor','target')}
                     for u in scope['units'] if u['shot_id'] == scope['shot_id']]
        else:
            continue
        criterion.pop('goal_context', None)
        criterion.pop('execution_scope', None)
        criterion.pop('local_units', None)
        criterion.pop('review_scope', None)
        criterion.update(kind='completion', action='按列出的本镜工作观察谁做了什么、目标如何响应；保持状态的工作只核对状态延续。具体表演可等效替换。',
                         local_staging=units)
    return view


def scheduled_goals(storyboard: dict) -> list[dict]:
    goals = source_goals(storyboard, for_review=True)
    intent = (storyboard.get('production_plan') or {}).get('director_intent') or {}
    allocated = intent.get('authoring_protocol') == 'scene-units-v1'
    tasks = {}
    order = [s['shot_id'] for s in storyboard['shots']]
    last_beat = {s['shot_id']:len(s.get('action_beats', ())) - 1 for s in storyboard['shots']}
    owners = {}
    spans = {}
    cut_edges = {}
    positions = {sid:i for i,sid in enumerate(order)}
    for shot in storyboard['shots']:
        for beat in shot.get('action_beats', ()):
            for item in (beat.get('completion_intent') or {}).get('requirements', ()):
                ref = item['reference']
                if ref not in goals:
                    raise ValueError('缺少冻结目标：' + ref)
                owners.setdefault(ref, set()).add(shot['shot_id'])
                spans.setdefault(ref, set()).add((item['start'], item['end']))
                if goals[ref].get('review_scope') == 'cut':
                    members = ({u['shot_id'] for u in item['scope']} if 'scope' in item else {shot['shot_id']})
                    indexes = sorted(positions[sid] for sid in members)
                    if len(order) < 2:
                        raise ValueError('切镜目标至少需要两个镜头')
                    if indexes != list(range(indexes[0], indexes[-1]+1)):
                        raise ValueError('同一切镜证据不能选取非相邻镜头')
                    # 一项联合分配覆盖内部接缝；单项定位进入该镜的接缝，首镜定位切出。
                    edges = indexes[1:] if len(indexes)>1 else [max(1,indexes[0])]
                    span = (item['start'], item['end'])
                    cut_edges.setdefault(ref,{}).setdefault(span,set()).update(edges)
                if 'scope' in item and goals[ref].get('review_scope') not in ('cut', 'film'):
                    key = requirement_key(item)
                    if key in tasks:
                        continue
                    members = {u['shot_id'] for u in item['scope']}
                    if not members.issubset(order):
                        raise ValueError('跨镜证据引用了不存在的镜头')
                    units = {(u['shot_id'],u['beat_index']) for u in item['scope']}
                    # 原目录显式分配了相邻两镜末项和首项时，完成证据也须跨过这个接缝。
                    joins = [[a,b] for a,b in zip(order,order[1:])
                             if (a,last_beat[a]) in units and (b,0) in units]
                    tasks[key] = dict(scope='joint', goal=requirement_text(item, goals),
                                      shots=[i for i in order if i in members], evidence_joins=joins)
    for ref, goal in goals.items():
        extent = goal.get('review_scope')
        participants = owners.get(ref, set())
        if len(participants) > 1 and len(spans[ref]) > 1 and extent not in ('cut','film'):
            tasks[ref] = dict(scope='joint', goal=goal['goal'], shots=[sid for sid in order if sid in participants])
        if extent not in ('film', 'cut'):
            continue
        if extent == 'cut' and len(order) < 2:
            raise ValueError('切镜目标至少需要两个镜头')
        if not participants and (allocated or extent == 'cut'):
            raise ValueError('联合目标缺少执行分配：' + ref)
        if extent == 'film':
            tasks[ref] = dict(scope='film', goal=goal['goal'], shots=order)
            plan = storyboard.get('production_plan') or {}
            requirement = plan.get('interaction_duration_requirement')
            if requirement:
                tasks[ref]['duration_requirement'] = requirement
            elif plan.get('min_interaction_seconds') is not None and re.search(
                    r'(?:至少|不少于|不低于|at least|no less than)\s*(?:约|about)?\s*'
                    r'\d+(?:\.\d+)?\s*(?:秒|分(?:钟)?|s\b|seconds?\b|minutes?\b)',
                    goal['goal'], re.IGNORECASE):
                # A legacy minimum in prose has no typed measure. Preserve it;
                # never let isolated frames turn it into an approved duration.
                tasks[ref]['unbound_duration_minimum'] = True
        else:
            all_edges = set()
            for (start,end), edges in sorted(cut_edges[ref].items()):
                part = requirement_text(dict(reference=ref,start=start,end=end), goals)
                for i in sorted(edges):
                    tasks[f'{ref}@{start}:{end}/cut:{i}'] = dict(scope='cut', goal=part, shots=order[i-1:i+1])
                all_edges.update(edges)
            if len(cut_edges[ref]) > 1 and len(all_edges) > 1:
                joins = [order[i-1:i+1] for i in sorted(all_edges)]
                tasks[ref] = dict(scope='joint', goal=goal['goal'], evidence_joins=joins,
                                  shots=list(dict.fromkeys(sid for edge in joins for sid in edge)))
    return [dict(key=k, **v) for k, v in tasks.items()]
