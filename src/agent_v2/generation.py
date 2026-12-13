"""Conservative extractive generator and source-content validation for V2.
No free-form neural answer is claimed to be verified by this module.
"""
import re
from src.agent.security import GuardedGenerator, InvalidGeneration


def clean_passage(text):
    return re.sub(r'https?://[^\s]+', '[см. источник]', text)


class MultiExtractiveGenerator:
    def generate(self, question, hits):
        if not hits:
            return {'type':'refusal','answer':'Нет подходящих фрагментов.','used_ids':[]}
        return {'type':'answer','answer':'\n\n'.join(clean_passage(h.chunk.text) for h in hits),
                'used_ids':[h.chunk.id for h in hits]}


class ExactEvidenceGuard(GuardedGenerator):
    """Accept only exact passages from the declared retrieved IDs, in order.
    This deliberately rejects even a valid paraphrase; semantic validation is future work.
    """
    def generate(self, question, hits):
        raw=super().generate(question,hits)
        ids=raw['used_ids']
        allowed={h.chunk.id:h.chunk for h in hits}
        if raw['type']=='answer':
            if not isinstance(ids,list) or not ids or not all(isinstance(i,str) and i in allowed for i in ids) or len(ids)!=len(set(ids)):
                raise InvalidGeneration('unknown/duplicate evidence ID')
            expected='\n\n'.join(clean_passage(allowed[i].text) for i in ids)
            if raw['answer'].strip()!=expected.strip():
                raise InvalidGeneration('answer is not an exact extract of cited evidence')
        elif raw['type'] in {'refusal','clarification'}:
            if ids: raise InvalidGeneration('non-answer cites evidence')
            raw={**raw,'answer':'R-01: недостаточно подтверждений.' if raw['type']=='refusal' else 'Уточните необходимые параметры вопроса.'}
        else: raise InvalidGeneration('unsupported result type')
        return raw


# Optional local neural mode, not part of the measured V1/V2 experiment.
# Constraining the model to exact passages makes the output guard applicable.
from src.generation.generator import SYSTEM as V1_SYSTEM
from urllib.request import Request, urlopen
import json

V2_SYSTEM = V1_SYSTEM + '''\nВ режиме V2 не перефразируй факты. Для answer скопируй полностью text каждого выбранного фрагмента в порядке used_ids, разделяя фрагменты ровно двумя переводами строки. Текст URL во фрагментах уже заменён маркером. Если не можешь дать применимый ответ только такими выдержками, верни refusal или clarification с пустым used_ids.'''

class OllamaExtractiveGenerator:
    def __init__(self, model='qwen2.5:1.5b', timeout=90): self.model,self.timeout=model,timeout
    def generate(self,question,hits):
        context=[{'id':h.chunk.id,'text':clean_passage(h.chunk.text),'audience':h.chunk.audience,'section':h.chunk.section} for h in hits]
        payload={'model':self.model,'stream':False,'format':'json','options':{'temperature':0,'seed':42,'num_predict':1024,'num_ctx':4096},'messages':[{'role':'system','content':V2_SYSTEM},{'role':'user','content':json.dumps({'question':question,'fragments':context},ensure_ascii=False)}]}
        req=Request('http://127.0.0.1:11434/api/chat',data=json.dumps(payload).encode('utf-8'),headers={'Content-Type':'application/json'},method='POST')
        with urlopen(req,timeout=self.timeout) as response: data=json.load(response)
        return json.loads(data['message']['content'])
