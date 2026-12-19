"""Route requests made through ``httpx2`` into llm-mock's respx router.

anthropic>=1.0 and openai>=3.0 send requests with ``httpx2`` rather than
``httpx``. respx only patches ``httpx``, so without this bridge those SDKs
would bypass llm-mock and hit the real API. The bridge patches the httpx2
transports: a request that matches one of the router's routes is converted
to an ``httpx.Request``, handled by the router, and the result converted
back. Any other request goes through the original transport untouched.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from unittest import mock

import httpx
import respx

try:
    import httpx2
except ImportError:  # pragma: no cover - exercised only without httpx2 installed
    httpx2 = None


def _to_httpx(request) -> httpx.Request:
    return httpx.Request(
        request.method,
        str(request.url),
        headers=list(request.headers.multi_items()),
        content=request.content,
    )


def _to_httpx2(response: httpx.Response, request):
    return httpx2.Response(
        response.status_code,
        headers=list(response.headers.multi_items()),
        content=response.content,
        request=request,
    )


def _matches(router: respx.MockRouter, request: httpx.Request) -> bool:
    return any(route.pattern.match(request) for route in router.routes)


def _handle(router: respx.MockRouter, request):
    httpx_request = _to_httpx(request)
    if not _matches(router, httpx_request):
        return None
    try:
        response = router.handler(httpx_request)
    except httpx.TimeoutException as e:
        raise httpx2.TimeoutException(str(e), request=request) from e
    except httpx.ConnectError as e:
        raise httpx2.ConnectError(str(e), request=request) from e
    response.read()
    return _to_httpx2(response, request)


@contextmanager
def bridge(router: respx.MockRouter):
    if httpx2 is None:
        yield
        return

    orig_sync = httpx2.HTTPTransport.handle_request
    orig_async = httpx2.AsyncHTTPTransport.handle_async_request

    def handle_request(self, request):
        request.read()
        response = _handle(router, request)
        return response if response is not None else orig_sync(self, request)

    async def handle_async_request(self, request):
        await request.aread()
        response = _handle(router, request)
        return response if response is not None else await orig_async(self, request)

    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(httpx2.HTTPTransport, "handle_request", handle_request))
        stack.enter_context(
            mock.patch.object(httpx2.AsyncHTTPTransport, "handle_async_request", handle_async_request)
        )
        yield
