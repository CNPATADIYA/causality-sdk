"""Minimal OpenAI interceptor example for causality-sdk.

This example keeps scope intentionally small:
- installs public interceptor API
- makes one chat completion call under an active trace
- works with real OpenAI client when OPENAI_API_KEY is set

Run:
    OPENAI_API_KEY=... python examples/openai_agents_example.py
"""

from __future__ import annotations

import asyncio
import os

from causality_sdk import TracerConfig, configure, new_trace
from causality_sdk.interceptors.openai import ReplayOSOpenAIInterceptor


async def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY not set; skipping real OpenAI call.")
        print("This example demonstrates public interceptor wiring only.")
        return

    try:
        from openai import AsyncOpenAI
    except ImportError:
        print("openai package is not installed. Install with: pip install causality-sdk[openai]")
        return

    tracer = configure(
        TracerConfig(
            agent_id="openai-minimal",
            tenant_id="demo-tenant",
            source_framework="openai",
            # Optional: set if you have a running ingest API.
            # api_url="http://localhost:8000",
        )
    )

    interceptor = ReplayOSOpenAIInterceptor(tracer)
    interceptor.install()

    await tracer.start()
    try:
        client = AsyncOpenAI(api_key=api_key)

        with new_trace(agent_id="openai-minimal", tenant_id="demo-tenant"):
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "Reply with the word hello."}],
                max_tokens=8,
            )

        text = response.choices[0].message.content if response.choices else ""
        print(f"Model response: {text}")
        print(f"Events emitted: {tracer.total_emitted}")
        print("Minimal OpenAI tracing complete")
    finally:
        await tracer.stop()
        interceptor.uninstall()


if __name__ == "__main__":
    asyncio.run(main())
