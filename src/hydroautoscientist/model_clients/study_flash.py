"""Pinned study inference contract with configurable primary and DeepSeek fallback routes."""
from __future__ import annotations
import asyncio
from contextlib import asynccontextmanager
import fcntl
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

from hydroautoscientist.model_clients.openai_compatible import OpenAICompatibleClient
from hydroautoscientist.experimentation.study_execution import StudyServicePaused


class StudyFlashClient(OpenAICompatibleClient):
    """Only route names change; thinking/max effort/output ceiling stay identical."""
    def __init__(self, *, event_log: Path, timeout: float = 1800, retry_waits=(5,15),
                 primary_key: str | None = None, fallback_key: str | None = None,
                 secondary_key: str | None = None,
                 primary_base_url: str | None = None,
                 fallback_base_url: str | None = None,
                 primary_model: str | None = None,
                 fallback_model: str | None = None,
                 transport: httpx.AsyncBaseTransport | None = None):
        primary_key=primary_key or os.environ.get('LLM_API_KEY')
        fallback_key=fallback_key or os.environ.get('DEEPSEEK_API_KEY')
        secondary_key=secondary_key or os.environ.get('LLM_BACKUP_API_KEY')
        if not primary_key or not fallback_key:
            raise ValueError('LLM_API_KEY and DEEPSEEK_API_KEY are required; never embed keys in a bundle')
        primary_base_url=primary_base_url or os.environ.get('LLM_BASE_URL') or 'https://api.deepseek.com'
        fallback_base_url=fallback_base_url or os.environ.get('DEEPSEEK_BASE_URL') or 'https://api.deepseek.com'
        primary_model=primary_model or os.environ.get('LLM_MODEL') or 'DeepSeek-V4.1-Flash-1017'
        fallback_model=fallback_model or os.environ.get('DEEPSEEK_MODEL') or 'DeepSeek-V4.1-Flash-1017'
        super().__init__(api_key=primary_key,base_url=primary_base_url,
            provider='primary',model=primary_model,timeout=timeout,failover={'enabled':False})
        self.routes=[('primary',primary_model,primary_base_url,primary_key),
                     ('deepseek',fallback_model,fallback_base_url,fallback_key)]
        if secondary_key:
            if secondary_key==primary_key:raise ValueError('Backup account must use a distinct credential')
            self.routes.insert(1,('primary_backup',primary_model,primary_base_url,secondary_key))
        self.event_log=Path(event_log);self.retry_waits=tuple(retry_waits)
        self.transport=transport
        self.calls=0
        self.request_slots=int(os.environ.get('HAS_FIRST_WAVE_LLM_SLOTS','32'))
        if not 1<=self.request_slots<=32:raise ValueError('Study inference slots must be between 1 and 32')

    def event(self, **value):
        self.event_log.parent.mkdir(parents=True,exist_ok=True)
        with self.event_log.open('a') as stream:stream.write(json.dumps(value,ensure_ascii=False)+'\n')

    def _apply_provider_request_options(self, body: dict) -> None:
        body.update(thinking={'type':'enabled'},reasoning_effort='max',max_tokens=131072)
        body.pop('temperature',None);body.pop('top_p',None)

    def _finalize_provider_request_options(self, body: dict) -> None:
        self._apply_provider_request_options(body)
        for field in ['frequency_penalty','presence_penalty']:body.pop(field,None)

    async def _post_completion(self, request_body: dict) -> httpx.Response:
        async with self._request_slot():
            return await self._post_with_routes(request_body)

    @asynccontextmanager
    async def _request_slot(self):
        raw=os.environ.get('HAS_FIRST_WAVE_LLM_LOCK_DIR')
        if not raw:
            yield
            return
        directory=Path(raw);directory.mkdir(parents=True,exist_ok=True)
        held=None;started=time.monotonic()
        while held is None:
            for index in range(self.request_slots):
                stream=(directory/f'slot_{index}.lock').open('a')
                try:
                    fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    held=stream;break
                except BlockingIOError:
                    stream.close()
            if held is None:await asyncio.sleep(.2)
        try:
            self.event(status='inference_slot_acquired',queue_wait_seconds=time.monotonic()-started)
            yield
        finally:
            fcntl.flock(held,fcntl.LOCK_UN);held.close()

    async def _post_with_routes(self, request_body: dict) -> httpx.Response:
        self.calls+=1
        # Every logical request starts at the primary; a previous fallback is not permanent.
        for provider,model,url,key in self.routes:
            body={**request_body,'model':model}
            self._finalize_provider_request_options(body)
            async with httpx.AsyncClient(timeout=self.timeout,transport=self.transport,
                    headers={'Authorization':f'Bearer {key}','Content-Type':'application/json'}) as client:
                for attempt in range(3):
                    started=time.monotonic()
                    try:
                        response=await client.post(url.rstrip('/')+'/chat/completions',json=body)
                        if self._quota_exhausted(response):
                            self.event(provider=provider,model=model,attempt=attempt+1,status='quota_exhausted')
                            break
                        if response.status_code==429 or response.status_code>=500:
                            raise httpx.HTTPStatusError('Transient inference failure',request=response.request,response=response)
                        if response.status_code==401:
                            # Retrying an unchanged rejected credential cannot fix
                            # authentication. Move to the independently credentialed
                            # route without changing the approved model contract.
                            self.event_log.parent.mkdir(parents=True,exist_ok=True)
                            path=self.event_log.parent/f'authentication_response_{time.time_ns()}_{self.calls:06d}_{provider}_{attempt+1}.json'
                            detail=response.text[:16384]
                            for _,_,_,secret in self.routes:
                                detail=detail.replace(secret,'[redacted]')
                            with path.open('x') as stream:
                                json.dump({'http_status':401,'response_body':detail},stream,ensure_ascii=False,indent=2)
                                stream.write('\n')
                            self.event(provider=provider,model=model,attempt=attempt+1,
                                       status='authentication_failure',http_status=401,
                                       response_path=str(path),route_action='try_next_provider',
                                       elapsed_seconds=time.monotonic()-started,unix=time.time())
                            break
                        if response.status_code>=400:
                            self.event(provider=provider,model=model,attempt=attempt+1,status='parameter_or_authentication_error',http_status=response.status_code)
                            raise StudyServicePaused(f'{provider} rejected the request ({response.status_code}); preserve task and fix settings')
                        try:
                            value=response.json()
                        except ValueError:
                            self.event(provider=provider,model=model,status='invalid_json_response',
                                       elapsed_seconds=time.monotonic()-started)
                            raise StudyServicePaused('Provider returned invalid JSON; preserve task')
                        choices=value.get('choices') or []
                        if not choices or choices[0].get('finish_reason') != 'stop':
                            self.event_log.parent.mkdir(parents=True,exist_ok=True)
                            (self.event_log.parent/f'incomplete_response_{self.calls:06d}_{provider}.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
                            self._record_usage(value.get('usage'))
                            self.event(provider=provider,model=model,attempt=attempt+1,status='truncated_or_incomplete_output',finish_reason=choices[0].get('finish_reason') if choices else None)
                            raise StudyServicePaused('Incomplete model output preserved; it must not reach model training')
                        message=choices[0].get('message')
                        content=message.get('content') if isinstance(message,dict) else None
                        if not isinstance(content,str) or not content.strip():
                            # A successful HTTP response can still contain no usable
                            # answer. Keep the evidence, then use the same bounded
                            # retries/fallback as a transient provider failure.
                            self.event_log.parent.mkdir(parents=True,exist_ok=True)
                            path=self.event_log.parent/f'empty_response_{time.time_ns()}_{self.calls:06d}_{provider}_{attempt+1}.json'
                            with path.open('x') as stream:
                                stream.write(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
                            self._record_usage(value.get('usage'))
                            self.event(provider=provider,model=model,attempt=attempt+1,
                                       status='empty_text_output',response_path=str(path),
                                       content_type=type(content).__name__,
                                       elapsed_seconds=time.monotonic()-started,unix=time.time())
                            if attempt<2:await asyncio.sleep(self.retry_waits[attempt])
                            continue
                        self.provider,self.model=provider,model
                        self.event(provider=provider,requested_model=model,returned_model=value.get('model'),
                                   attempt=attempt+1,status='success',thinking='enabled',reasoning_effort='max',max_tokens=131072,usage=value.get('usage'),elapsed_seconds=time.monotonic()-started)
                        return response
                    except (httpx.TransportError,httpx.HTTPStatusError) as exc:
                        self.event(provider=provider,model=model,attempt=attempt+1,status='transient_failure',error_type=type(exc).__name__,elapsed_seconds=time.monotonic()-started)
                        if attempt<2:await asyncio.sleep(self.retry_waits[attempt])
        raise StudyServicePaused('All configured inference routes unavailable after bounded attempts; resume the same task and budget later')
