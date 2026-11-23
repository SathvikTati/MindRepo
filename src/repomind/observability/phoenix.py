"""Optional Phoenix tracing; never breaks the CLI when unavailable."""

from __future__ import annotations

import logging
from typing import Optional

from opentelemetry import trace

from repomind.config.settings import Settings

_configured = False


def setup_tracing(settings: Optional[Settings] = None) -> None:
    """Point OpenTelemetry at Phoenix. Safe to call repeatedly."""
    global _configured
    if _configured:
        return

    settings = settings or Settings()
    if not settings.tracing_enabled:
        _configured = True
        return

    # Silence exporter retry spam when Phoenix is not running.
    for noisy in (
        "opentelemetry.exporter.otlp.proto.http.trace_exporter",
        "opentelemetry.sdk.trace.export",
    ):
        logging.getLogger(noisy).setLevel(logging.CRITICAL)

    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(resource=Resource.create({"service.name": "repomind"}))
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.phoenix_endpoint))
        )
        trace.set_tracer_provider(provider)
    except Exception:  # pragma: no cover
        pass

    _configured = True


def get_tracer(settings: Optional[Settings] = None):
    """Return the RepoMind tracer, configuring tracing on first use."""
    setup_tracing(settings)
    return trace.get_tracer("repomind")
