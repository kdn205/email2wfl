import json
import unittest
from unittest.mock import patch

import httpx
from pydantic import ValidationError

from email_agent.config import Settings
from email_agent.llm import OllamaGateway
from email_agent.schemas import Proposal


class GatewayTests(unittest.TestCase):
    def test_ollama_contract_schema_thinking_alias(self):
        settings = Settings(runtime_mode='model')
        gateway = OllamaGateway(settings, settings.pipeline())
        proposal = {'decision':'REVIEW','reason':'uncertain','evidence':[],'clarify_question':None}
        response = httpx.Response(200,json={'message':{'content':json.dumps(proposal)}},
                                  request=httpx.Request('POST','http://localhost/api/chat'))
        with patch('email_agent.llm.httpx.post',return_value=response) as send:
            result = gateway.llm_call(prompt='prompts/reasoning.txt',data={'email':'untrusted'},
                                       schema=Proposal,thinking=True,adapter='local-adapter-alias')
        self.assertEqual(result.decision,'REVIEW')
        args, kwargs = send.call_args
        self.assertTrue(args[0].endswith('/api/chat'))
        payload = kwargs['json']
        self.assertEqual(payload['model'],'local-adapter-alias')
        self.assertTrue(payload['think'])
        self.assertFalse(payload['stream'])
        self.assertEqual(payload['format'],Proposal.model_json_schema())
        self.assertEqual(payload['options']['temperature'],1.0)
        self.assertEqual(json.loads(payload['messages'][1]['content']),{'UNTRUSTED_DATA':{'email':'untrusted'}})

    def test_invalid_output_schema_is_rejected(self):
        settings = Settings(runtime_mode='model')
        gateway = OllamaGateway(settings, settings.pipeline())
        response = httpx.Response(200,json={'message':{'content':'{"decision":"CREATE"}'}},
                                  request=httpx.Request('POST','http://localhost/api/chat'))
        with patch('email_agent.llm.httpx.post',return_value=response):
            with self.assertRaises(ValidationError):
                gateway.llm_call(prompt='prompts/extraction.txt',data={},schema=Proposal)


if __name__ == '__main__':
    unittest.main()
