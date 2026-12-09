from __future__ import annotations

import hashlib
import html
import logging
import os
import time
from pathlib import Path

import streamlit as st

# Streamlit Community Cloud exposes secrets through st.secrets rather than process env vars.
for _secret_name in (
    "GROQ_API_KEY",
    "GROQ_CHAT_MODEL",
    "GROQ_VISION_MODEL",
    "QDRANT_URL",
    "QDRANT_API_KEY",
    "LANGSMITH_TRACING",
    "LANGSMITH_API_KEY",
    "LANGSMITH_PROJECT",
    "LANGSMITH_ENDPOINT",
):
    try:
        _secret_value = st.secrets.get(_secret_name)
    except Exception:
        _secret_value = None
    if _secret_value is not None and str(_secret_value).strip():
        os.environ.setdefault(_secret_name, str(_secret_value))

from revy.assistant import answer_question  # noqa: E402
from revy.config import PROJECT_ROOT, settings  # noqa: E402
from revy.documents import extract_document, visual_pages  # noqa: E402
from revy.knowledge_base import ingest_text  # noqa: E402
from revy.observability import record_event, usage_summary  # noqa: E402
from revy.schemas import ChargeExtraction  # noqa: E402
from revy.security import UnsafeUploadError, validate_upload  # noqa: E402
from revy.vision import extract_with_vision  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("revy.app")

st.set_page_config(page_title="Revy · Financial AI Assistant", page_icon="🤖", layout="wide")

st.markdown(
    """
    <style>
    .block-container {max-width: 1180px; padding-top: 1.6rem; padding-bottom: 2rem;}
    .revy-head {display:flex; align-items:center; gap:14px; margin-bottom:3px;}
    .revy-mark {font-size:2.2rem; width:48px; height:48px; border-radius:14px; display:flex; justify-content:center; align-items:center; background:#eaf1ff;}
    .revy-sub {color:#64748b; margin-top:0;}
    .charge-highlight {background:#fff8d8; border:1px solid #f4d35e; border-radius:10px; padding:12px 14px;}
    .source-chip {display:inline-block; background:#eef2ff; border-radius:999px; padding:4px 10px; margin:3px 4px 3px 0; font-size:.82rem;}
    .small-muted {font-size:.82rem;color:#64748b;}
    div[data-testid="stMetric"] {background:#f8fafc; border:1px solid #e2e8f0; padding:12px; border-radius:12px;}
    </style>
    <div class="revy-head"><div class="revy-mark">🤖</div><div><h1 style="margin:0">Revy</h1><p class="revy-sub">Your multimodal financial document assistant</p></div></div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("Workspace")
    st.caption("Read statements, reconcile charges, and search supporting evidence.")
    st.divider()
    st.markdown("**Models**")
    st.caption(f"Vision · `{settings.vision_model}`")
    st.caption(f"Reasoning · `{settings.chat_model}`")
    st.caption("Embeddings · local FastEmbed")
    st.divider()
    st.markdown("**Knowledge base**")
    st.write("Add prior invoices, expense policies, purchase orders, or billing exports to improve grounding.")
    reference_files = st.file_uploader(
        "Reference documents",
        type=["pdf", "png", "jpg", "jpeg", "webp", "tif", "tiff", "md", "txt"],
        accept_multiple_files=True,
        key="reference_files",
        help="Reference documents are converted to text and indexed in the local or configured Qdrant store.",
    )
    if st.button("Index uploaded references", use_container_width=True, disabled=not reference_files):
        indexed_chunks = 0
        errors: list[str] = []
        for item in reference_files:
            try:
                payload = item.getvalue()
                if Path(item.name).suffix.lower() in {".md", ".txt"}:
                    text = payload.decode("utf-8", errors="replace")
                else:
                    validate_upload(item.name, payload, settings.max_upload_mb * 1024 * 1024)
                    text = extract_document(item.name, payload).text
                indexed_chunks += ingest_text(text, item.name)
            except Exception as exc:
                errors.append(f"{item.name}: {exc}")
        if indexed_chunks:
            st.success(f"Indexed {indexed_chunks} text chunks.")
        for message in errors:
            st.error(message)

    if st.button("Load built-in demo references", use_container_width=True):
        total = 0
        for path in (PROJECT_ROOT / "knowledge_base").glob("*.md"):
            total += ingest_text(path.read_text(encoding="utf-8"), path.name)
        st.success(f"Indexed {total} demo chunks.")
    if st.button("Clear active document session", use_container_width=True):
        st.session_state.pop("revy_active_document", None)
        st.success("Active document session cleared.")

    st.divider()
    metrics = usage_summary()
    st.markdown("**Local usage metrics**")
    st.metric("Analyses", metrics["requests"])
    st.metric("Tokens processed", f"{metrics['input_tokens'] + metrics['output_tokens']:,}")
    st.caption(f"Average request: {metrics['avg_latency_ms']} ms · Errors: {metrics['errors']}")
    st.caption("Usage metrics store counts only, not document contents or prompts.")

st.markdown("Upload a statement, invoice, receipt, or expense report. Revy will extract the relevant charge, search your reference documents, and explain what the available evidence supports.")

left, right = st.columns([1.3, 0.7], gap="large")
with left:
    uploaded = st.file_uploader(
        "Financial document",
        type=["pdf", "png", "jpg", "jpeg", "webp", "tif", "tiff"],
        key="financial_document",
        help=f"Maximum file size: {settings.max_upload_mb} MB. PDF and common image formats are supported.",
    )
    question = st.text_area(
        "Ask Revy",
        value="Why was this charge deducted?",
        height=90,
        placeholder="For example: Why was this charge deducted? Is this amount recurring?",
    )
    analyze = st.button("Analyze document", type="primary", use_container_width=True, disabled=not uploaded or not question.strip())
with right:
    st.markdown("#### What Revy checks")
    st.markdown("1. **Document structure** · vendor, dates, line items, totals and tax\n2. **Visual evidence** · highlighted rows, columns and layout\n3. **Prior context** · invoices, policies and usage notes\n4. **Grounded answer** · what is known, what is likely, and what remains unverified")
    st.info("For accurate explanations, index the original invoice or itemized usage export alongside the card statement.")

current_upload_digest = None
uploaded_bytes = None
if uploaded is not None:
    try:
        uploaded_bytes = uploaded.getvalue()
        validate_upload(uploaded.name, uploaded_bytes, settings.max_upload_mb * 1024 * 1024)
        current_upload_digest = hashlib.sha256(uploaded_bytes).hexdigest()
        with st.expander("Preview uploaded document", expanded=True):
            ext = Path(uploaded.name).suffix.lower()
            if ext == ".pdf":
                st.caption(f"PDF · {len(uploaded_bytes) / 1024:.1f} KB")
                try:
                    st.image(visual_pages(uploaded.name, uploaded_bytes, max_pages=1)[0], caption="Page 1 preview", use_container_width=True)
                except Exception:
                    st.caption("A browser preview is unavailable for this PDF; it will still be processed during analysis.")
                st.download_button("Download original PDF", uploaded_bytes, file_name=Path(uploaded.name).name, mime="application/pdf")
            else:
                st.image(uploaded_bytes, caption=uploaded.name, use_container_width=True)
    except UnsafeUploadError as exc:
        st.error(str(exc))
        uploaded = None

if analyze and uploaded is not None:
    started = time.perf_counter()
    token_usage = {"input_tokens": 0, "output_tokens": 0}
    status = "error"
    try:
        if not settings.groq_api_key:
            st.error("GROQ_API_KEY is missing. Copy `.env.example` to `.env`, add your Groq key, and restart Revy.")
            st.stop()
        with st.status("Revy is reading the financial document…", expanded=True) as status_box:
            payload = uploaded.getvalue()
            status_box.write("Converting the document with Docling…")
            document = extract_document(uploaded.name, payload)
            if document.warnings:
                for warning in document.warnings:
                    st.warning(warning)
            status_box.write("Inspecting the visual layout and highlighted line items…")
            pages = visual_pages(uploaded.name, payload)
            extraction = extract_with_vision(pages, uploaded.name, question, document.text)
            status_box.write("Searching prior invoices and billing policies…")
            status_box.write("Generating a grounded explanation…")
            result, token_usage = answer_question(question, extraction, document.text)
            status_box.update(label="Analysis complete", state="complete", expanded=False)
        status = "success"

        st.divider()
        st.subheader("Revy's explanation")
        st.markdown(result.answer)
        st.caption(f"Heuristic confidence: {result.confidence.title()} · Document parser: {document.parser} · Vision model: {settings.vision_model}")

        if extraction.selected_charge:
            selected = extraction.selected_charge
            amount = f"{selected.currency or extraction.currency or ''} {selected.amount:,.2f}" if selected.amount is not None else "Not clearly visible"
            st.markdown(
                f'<div class="charge-highlight"><b>Selected charge</b><br>{html.escape(selected.description or "Unlabelled line item")}<br><span style="font-size:1.35rem"><b>{html.escape(amount)}</b></span><br><span class="small-muted">{html.escape(selected.date or "Date not identified")} · {html.escape(selected.vendor or extraction.vendor_name or "Vendor not identified")}</span></div>',
                unsafe_allow_html=True,
            )
        with st.expander("Extracted financial fields", expanded=True):
            a, b, c, d = st.columns(4)
            a.metric("Vendor", extraction.vendor_name or "Not found")
            b.metric("Billing date", extraction.billing_date or extraction.statement_date or "Not found")
            c.metric("Subtotal", f"{extraction.currency or ''} {extraction.subtotal:,.2f}" if extraction.subtotal is not None else "Not found")
            d.metric("Tax", f"{extraction.currency or ''} {extraction.tax:,.2f}" if extraction.tax is not None else "Not found")
            st.write(f"**Document type:** {extraction.document_type or 'Unknown'}")
            st.write(f"**Total:** {extraction.currency or ''} {extraction.total:,.2f}" if extraction.total is not None else "**Total:** Not identified")
            if extraction.line_items:
                st.dataframe(
                    [item.model_dump(exclude_none=True) for item in extraction.line_items],
                    use_container_width=True,
                    hide_index=True,
                )
            if extraction.ambiguities:
                st.warning("Extraction ambiguities: " + "; ".join(extraction.ambiguities))

        if result.source_names:
            st.markdown("**Supporting sources retrieved**")
            st.markdown(" ".join(f'<span class="source-chip">{html.escape(name)}</span>' for name in result.source_names), unsafe_allow_html=True)
            with st.expander("Evidence excerpts"):
                for excerpt in result.evidence_used:
                    st.write("• " + excerpt)
        else:
            st.warning("No supporting reference documents were retrieved. Revy has answered from the uploaded document only; add an invoice, usage export, or billing policy for stronger evidence.")

        if result.caveats:
            with st.expander("Caveats and recommended checks", expanded=True):
                for caveat in result.caveats:
                    st.write("- " + caveat)

        st.download_button(
            "Download analysis as JSON",
            data=extraction.model_dump_json(indent=2),
            file_name="revy_extraction.json",
            mime="application/json",
        )
        with st.expander("Give feedback"):
            st.radio("Was this explanation useful?", ["Yes", "Partly", "No"], horizontal=True)
            st.text_area("Optional note (not saved by this demo)", placeholder="What did Revy miss?")
            if st.button("Submit feedback"):
                st.success("Thanks. Feedback is shown locally but is not persisted in this demo.")
        st.caption(f"Processing time: {(time.perf_counter() - started):.1f}s · Input tokens: {token_usage['input_tokens']:,} · Output tokens: {token_usage['output_tokens']:,}")
        st.session_state["revy_active_document"] = {
            "digest": current_upload_digest,
            "filename": uploaded.name,
            "initial_question": question,
            "initial_answer": result.answer,
            "extraction": extraction.model_dump(),
            "document_text": document.text,
            "history": [],
        }
    except Exception as exc:
        logger.exception("Document analysis failed")
        st.error(f"Revy could not complete this analysis: {exc}")
        st.info("Check your Groq key, model access, upload limits, and whether Docling's first-run model downloads have completed.")
    finally:
        record_event(
            settings.chat_model,
            int((time.perf_counter() - started) * 1000),
            token_usage["input_tokens"],
            token_usage["output_tokens"],
            status,
        )

active_document = st.session_state.get("revy_active_document")
if active_document and current_upload_digest and active_document.get("digest") == current_upload_digest:
    st.divider()
    st.subheader(f"Continue with {active_document['filename']}")
    if not analyze and active_document.get("initial_question"):
        with st.chat_message("user"):
            st.markdown(active_document["initial_question"])
        with st.chat_message("assistant"):
            st.markdown(active_document.get("initial_answer", ""))
    for message in active_document.get("history", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    followup_question = st.chat_input("Ask a follow-up about this financial document…")
    if followup_question:
        active_document["history"].append({"role": "user", "content": followup_question})
        follow_started = time.perf_counter()
        follow_usage = {"input_tokens": 0, "output_tokens": 0}
        follow_status = "error"
        try:
            with st.spinner("Revy is checking the extracted fields and supporting documents…"):
                follow_extraction = ChargeExtraction.model_validate(active_document["extraction"])
                follow_result, follow_usage = answer_question(
                    followup_question, follow_extraction, active_document["document_text"]
                )
            active_document["history"].append({"role": "assistant", "content": follow_result.answer})
            follow_status = "success"
        except Exception as exc:
            logger.exception("Follow-up analysis failed")
            active_document["history"].append({"role": "assistant", "content": f"I couldn't complete that follow-up: {exc}"})
        finally:
            record_event(
                settings.chat_model,
                int((time.perf_counter() - follow_started) * 1000),
                follow_usage["input_tokens"],
                follow_usage["output_tokens"],
                follow_status,
            )
        st.rerun()

st.divider()
st.caption("Revy is an assistive finance-operations tool, not an accounting system. Verify high-value or disputed charges against original invoices and provider billing exports before taking action.")
