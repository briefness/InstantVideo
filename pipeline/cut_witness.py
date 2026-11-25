"""Compare observed physical sites across a cut, independently of the overall review label."""
from copy import deepcopy


INSTRUCTION = (
    'cut_states逐主体对照上一镜最后一帧和本镜第一帧。sites写画面可辨认的物理位置或承托关系，最多两个，均不可辨时留空，'
    '两侧共用编号；同一位置沿用编号，未知用0。以环境或同伴为参照，摄影换角度、画幅变化和附带姿态'
    '不构成换位。passage为visible只在切点两侧的相邻画面显示连贯位移时使用；'
    '清楚换位但缺少衔接填gap，遮挡或无法辨认填unclear。level_references指定同一名参照主体，'
    '分别观察两端所处的物理高度层（above/level/below/unknown）；用场景关系判断，'
    '不能从屏幕纵坐标、人物身高或同一场景名称推出。不能用之后的动作倒推开头。'
)


def schema(subjects, peers):
    site = {'type':'integer','enum':[0,1,2]}
    fields = {'sites':{'type':'array','items':{'type':'string','minLength':1,'maxLength':32},
                       'minItems':0,'maxItems':2},'previous':site,'opening':site,
              'passage':{'type':'string','enum':['visible','gap','unclear']}}
    subject = {'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}
    properties = {s:deepcopy(subject) for s in subjects}
    for name in peers:
        for field in ('previous_level','opening_level'):
            properties[name]['properties'][field] = {'type':'string','enum':['above','level','below','unknown']}
            properties[name]['required'].append(field)
    return {'type':'object','properties':properties,
            'required':list(subjects),'additionalProperties':False}


def compare(states, references, manifest):
    exact = set()
    context = set()
    for source in manifest['sources']:
        scope = source['scope']
        side = 'previous' if scope in ('previous_tail','previous_clip') else 'current'
        frames = source['frames']
        endpoint = frames[-1 if side=='previous' else 0]
        if f"{scope}:{endpoint['index']}" in references:
            exact.add(side)
        if any(0<abs(frame['timestamp']-endpoint['timestamp'])<=.5 and
               f"{scope}:{frame['index']}" in references for frame in frames):
            context.add(side)
    unresolved = []
    for subject, state in states.items():
        before,after = state['previous'],state['opening']
        sites = [site.strip() for site in state['sites']]
        if not all(sites) or len(set(sites))!=len(sites) or max(before,after)>len(sites):
            raise ValueError('切点见证的位置编号与地点目录不符')
        levels = (state.get('previous_level'),state.get('opening_level'))
        changed_site = bool(before and after and before!=after)
        changed_level = 'unknown' not in levels and levels[0]!=levels[1]
        if len(exact)==2 and (changed_site or changed_level):
            if state['passage']=='gap':
                return 'unfulfilled',f"{subject}在切点两侧的场景位置或相对高度发生变化，缺少可见承接"
            if state['passage']!='visible' or len(context)!=2:
                unresolved.append(subject)
        if len(exact)!=2 or not before or not after or 'unknown' in levels:
            unresolved.append(subject)
    if unresolved:
        return 'unresolved','切点缺少可辨认的两侧位置或连续位移：'+'、'.join(dict.fromkeys(unresolved))
    return 'fulfilled',''
