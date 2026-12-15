"""Final-answer policy fixtures; no model inference or GPU initialization."""

from jdewitt.hf import HFModel
from jdewitt.transport import ChatClient
from jdewitt.answers import AnswerStore, portable_response

import pytest


def test_hf_template_closes_thinking_instead_of_starting_it():
    calls=[]
    class Tokenizer:
        def apply_chat_template(self,messages,**kwargs):
            calls.append(kwargs)
            return 'assistant</think>' if kwargs.get('enable_thinking') is False else 'assistant<think>'
    model=HFModel.__new__(HFModel)
    model.tokenizer=Tokenizer()
    assert model._render('fixture').endswith('</think>')
    assert calls[0]['enable_thinking'] is False


def test_gguf_default_enables_thinking_with_a_reasoning_budget_for_count_and_generation():
    calls=[]
    client=ChatClient('http://127.0.0.1:9/v1','fixture',20,ctx_size=64,reasoning_budget=1024)
    def request(path,payload):
        calls.append((path,payload))
        if path.endswith('/input_tokens'):
            return {'input_tokens':6}
        return {'model':'fixture','choices':[{'message':{'content':'answer','reasoning_content':'unexpected fixture reasoning'},'finish_reason':'stop'}],
                'usage':{'prompt_tokens':6,'completion_tokens':2}}
    client._request=request
    response=client.generate('fixture')
    assert calls[0][1]==calls[1][1]
    assert calls[1][1]['chat_template_kwargs']['enable_thinking'] is True
    assert calls[1][1]['reasoning_budget_tokens']==1024
    assert response['content']=='answer'
    assert response['reasoning_content']=='unexpected fixture reasoning'


def test_reasoning_budget_is_agent_settable_and_zero_only_when_thinking_is_off():
    client=ChatClient('http://127.0.0.1:9/v1','fixture',20,reasoning_budget=4096)
    calls=[]
    client._request=lambda path,payload=None: calls.append(payload) or {'model':'fixture','choices':[{'message':{'content':'answer'},'finish_reason':'stop'}]}
    client.generate('fixture')
    assert calls[0]['reasoning_budget_tokens']==4096
    with pytest.raises(ValueError,match='reasoning_budget'):
        ChatClient('http://127.0.0.1:9/v1','fixture',20,reasoning_budget=-1)


def test_thinking_off_preserves_other_template_options_and_zeroes_the_budget():
    client=ChatClient('http://127.0.0.1:9/v1','fixture',20)
    calls=[]
    def request(path,payload):
        calls.append(payload)
        return {'model':'fixture','choices':[{'message':{'content':'answer'},'finish_reason':'stop'}]}
    client._request=request
    client.generate('fixture',template_kwargs={'enable_thinking':False,'fixture_option':'unchanged'})
    assert calls[0]['chat_template_kwargs']=={'enable_thinking':False,'fixture_option':'unchanged'}
    assert calls[0]['reasoning_budget_tokens']==0


def test_unexpected_reasoning_is_saved_separately_and_old_answer_records_stay_readable(tmp_path):
    tasks=[{'id':'a','prompt':'fixture'}]
    store=AnswerStore(tmp_path,tasks,{'policy':'final-answer-only-fixture'})
    response={'content':'answer','finish_reason':'stop','reasoning_content':'unexpected fixture reasoning'}
    store.put(tasks[0],response)
    saved=store.get(tasks[0])
    assert saved['content']=='answer'
    assert saved['reasoning_content']=='unexpected fixture reasoning'
    old=portable_response({'content':'old answer','finish_reason':'stop'})
    assert 'reasoning_content' not in old
    assert portable_response(old)==old
