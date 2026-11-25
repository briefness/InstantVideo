"""Lossless selections from one ordered frame catalogue. Runs denote sampled frames only."""
from itertools import groupby
from functools import lru_cache
import json


@lru_cache(maxsize=8)
def subset_members(size):
    """All valid spellings map to an ordered subset of this specific sample group."""
    if not 1 <= size <= 8:
        raise ValueError('采样组长度超出范围')
    indices = tuple(range(size))
    members = {'-': (), '*': indices}
    for mask in range(1, 1 << size):
        selected = tuple(i for i in indices if mask & (1 << i))
        letters = ''.join('ABCDEFGH'[i] for i in selected)
        members[letters] = selected
        members['!'+letters] = tuple(i for i in indices if i not in selected)
    return members


class FrameSelection:
    def __init__(self, addresses):
        self.addresses = addresses
        self.order = {ref:i for i,ref in enumerate(addresses)}
        self.tokens = {ref:[ref] for ref in addresses}
        self.groups = {}
        for _, group in groupby(addresses,key=lambda ref:ref.split(':')[0]):
            refs = list(group)
            # Aligned runs form a linear-size dictionary; any sparse selection
            # is still expressible without filling a gap or crossing a source.
            width = 2
            while width <= len(refs):
                for i in range(0,len(refs)-width+1,width):
                    run = refs[i:i+width]
                    self.tokens[run[0]+'..'+run[-1].split(':')[1]] = run
                width *= 2
            for i in range(0,len(refs),8):
                self.groups[f'g{len(self.groups)+1}'] = refs[i:i+8]

    @staticmethod
    def subset_codes(size):
        return list(subset_members(size))

    def schema(self, packed):
        if not packed:
            return {'type':'array','items':{'type':'string','enum':list(self.tokens)},
                    'minItems':1,'maxItems':len(self.addresses),'uniqueItems':True}
        # Each ASCII letter selects one known frame within its group. Required
        # keys and enumerated subsets keep even the densest legal output finite
        # using constraints the provider can actually enforce.
        fields = {}
        for key,refs in self.groups.items():
            fields[key] = {'$ref':f'#/$defs/subset{len(refs)}'}
        return {'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}

    def longest(self, packed):
        return ({k:max(self.subset_codes(len(v)),key=len) for k,v in self.groups.items()} if packed else self.addresses)

    def expand(self, selection):
        if isinstance(selection,dict):
            if selection.keys()!=self.groups.keys():
                raise ValueError('画面选择缺少或增加了采样组')
            refs = []
            for key,group in self.groups.items():
                code = selection[key]
                members = subset_members(len(group))
                if not isinstance(code,str) or code not in members:
                    raise ValueError('画面选择包含无效或重复的组内索引')
                refs.extend(group[i] for i in members[code])
        elif isinstance(selection,list) and len(selection)<=len(self.addresses):
            refs = []
            for token in selection:
                if not isinstance(token,str) or token not in self.tokens:
                    raise ValueError('画面引用不在本次原片采样目录中')
                run = self.tokens[token]
                if refs and self.order[run[0]]<=self.order[refs[-1]]:
                    raise ValueError('核对证据不能乱序、重叠或重复')
                refs.extend(run)
        else:
            raise ValueError('画面引用未构成采样目录的有限选择')
        if not any(r.startswith('current_clip:') for r in refs):
            raise ValueError('核对缺少当前原片画面')
        return refs

    def legend(self):
        return json.dumps({k:dict(zip('ABCDEFGH',refs)) for k,refs in self.groups.items()},
                          separators=(',',':'))
