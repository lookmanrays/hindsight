"""Metadata-only request history keeps usage and attribution without model payloads."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from hindsight_client import Hindsight
from hindsight_client_api.api.llm_traces_api import LLMTracesApi

from hindsight_system_tests import wait_until_settled
from hindsight_system_tests.payloads import consolidation, extracted, fact
from hindsight_system_tests.server import HindsightServer, start_hindsight_server

from .conftest import BANK_PREFIX

pytestmark = pytest.mark.asyncio


@pytest.fixture
def server(stub_server, tmp_path: Path) -> Iterator[HindsightServer]:
    # Give this server its own schema so its worker claims only this story's work.
    started = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=tmp_path / "server.log",
        extra_env={
            "HINDSIGHT_API_DATABASE_SCHEMA": "systest_metadata_only_traces",
            "HINDSIGHT_API_LLM_TRACE_DETAIL": "metadata",
            "HINDSIGHT_API_LLM_TRACE_DELETE_WITH_DOCUMENT": "true",
        },
    )
    yield started
    started.stop()


async def test_metadata_only_history_keeps_usage_and_operation_links(server: HindsightServer, llm):
    bank = f"{BANK_PREFIX}{uuid.uuid4().hex[:12]}"
    document = "greenhouse-inventory"
    text = "The greenhouse has a copper watering can."
    query = "What is in the greenhouse?"
    llm.on_step("extract_facts").returns(extracted(fact(text)))
    llm.on_step("consolidate").returns(consolidation())

    client = Hindsight(base_url=server.url)
    try:
        queued = await client.aretain(bank_id=bank, content=text, document_id=document, retain_async=True)
        assert queued.operation_id
        await wait_until_settled(client, bank)
        await client.arecall(bank_id=bank, query=query)

        traces = LLMTracesApi(client._api_client)
        # The recorder flushes batches asynchronously. Wait for both the worker's
        # extraction and a structured input from the API process.
        for _ in range(50):
            history = await traces.list_llm_requests(bank, limit=500)
            retained = next((r for r in history.items if r.scope == "retain_extract_facts"), None)
            recalled = next(
                (r for r in history.items if r.scope == "embedding_query" and r.operation == "recall"), None
            )
            if retained and recalled:
                break
            await asyncio.sleep(0.1)
        else:
            raise AssertionError("retain and recall left no request history")

        assert all(row.input is None and row.output is None for row in history.items)
        assert all("request" not in row.llm_info for row in history.items)
        assert recalled.model and recalled.status == "success"
        assert recalled.input_tokens == len(query.split())
        assert recalled.duration_ms is not None
        assert retained.metadata["document_id"] == document
        assert retained.metadata["operation_id"]
        operation = await traces.list_llm_requests(bank, operation_id=queued.operation_id)
        assert retained.id in {row.id for row in operation.items}

        await client.documents.delete_document(bank, document)
        assert (await traces.list_llm_requests(bank, document_id=document)).total == 0
        await client.banks.delete_bank(bank)
    finally:
        await client.aclose()
