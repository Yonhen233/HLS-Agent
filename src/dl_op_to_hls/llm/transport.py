"""Credential-free observations of the existing urllib transport, not route selection."""
import http.client
import ssl
import urllib.error
import urllib.parse
import urllib.request


TRANSPORT_POLICY = {'version': 2, 'retries': 'existing bounded policy; distinct HTTP accounting',
                    'deadline': 'whole request including response opening',
                    'stream': 'incremental byte capture; strict final protocol',
                    'diagnostics': 'route/header/byte progress without credentials'}


def route_observation(url):
    target = urllib.parse.urlsplit(url)
    bypass = urllib.request.proxy_bypass(target.hostname or '')
    proxy = urllib.request.getproxies().get(target.scheme)
    return {'target_host': target.hostname, 'target_port': target.port or (443 if target.scheme == 'https' else 80),
            'effective_route': 'proxy' if proxy and not bypass else 'direct',
            'proxy_bypass': bool(bypass), 'source': 'urllib default environment/system proxy resolution'}


def response_observation(response):
    result = {'http_status': getattr(response, 'status', None),
              'http_version': getattr(response, 'version', None)}
    sock = getattr(getattr(getattr(response, 'fp', None), 'raw', None), '_sock', None)
    if sock is not None:
        try:
            peer = sock.getpeername()
            result.update(peer_ip=peer[0], peer_port=peer[1])
            if isinstance(sock, ssl.SSLSocket):
                result.update(tls_version=sock.version(), alpn=sock.selected_alpn_protocol())
        except (OSError, AttributeError):
            pass  # Closed peer is unavailable evidence, never invented.
    return result


def failure_kind(exc, phase):
    cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(exc, http.client.RemoteDisconnected):
        return 'response_headers_closed'
    if isinstance(exc, urllib.error.HTTPError):
        return 'http_status_error'
    if getattr(exc, 'failure_kind', None):
        return exc.failure_kind
    if 'handshake' in str(cause).lower() and 'timed out' in str(cause).lower():
        return 'tls_handshake_timeout'
    if isinstance(cause, TimeoutError):
        return 'stream_read_timeout' if phase == 'stream' else 'opening_timeout' if phase == 'opening_response' else 'body_read_timeout'
    if isinstance(cause, (ConnectionResetError, ConnectionAbortedError)):
        return 'connection_reset'
    if isinstance(exc, (EOFError, http.client.IncompleteRead)):
        return 'stream_eof_before_done' if phase == 'stream' else 'incomplete_http_body'
    if isinstance(cause, ssl.SSLError):
        return 'tls_error'
    return 'transport_error'
