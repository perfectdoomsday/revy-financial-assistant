# Revy — Multimodal Financial Document Assistant

Revy is a Streamlit-based financial operations assistant. Upload a credit-card statement, invoice, receipt, or expense report (PDF or image), ask a question such as **“Why was this charge deducted?”**, and get a structured extraction plus an evidence-grounded explanation.

The project combines **Docling + a vision-capable Groq model + LangChain + Qdrant**. It is designed as a practical portfolio project: it includes an application, persistent retrieval, tests, security checks, Docker packaging, cloud deployment guidance, Ragas evaluation, and LangSmith tracing hooks.

> **Important:** Revy is an assistive review tool, not an accounting system or a payment authority. It does not prove the exact cause of a charge from a merchant label alone. Verify material, unusual, or disputed charges against the original invoice and itemized provider usage records.

## 1. Features

- Upload PDF, PNG, JPG/JPEG, WEBP, TIF, or TIFF financial documents.
- Visual interpretation of statement layout, selected/highlighted transactions, tables, amounts, and dates.
- PDF/image text and table extraction through Docling, including OCR/layout processing where supported.
- Structured extraction: vendor, document type, billing/statement date, billing period, currency, subtotal, tax, total, amount due, line items, and selected charge.
- Ask natural-language questions about the selected charge, then continue with follow-up questions without re-running visual extraction.
- Retrieval-augmented generation (RAG) over prior invoices, billing policies, usage notes, purchase orders, and other reference documents.
- Qdrant vector store with local persistence by default; Qdrant Cloud is supported through environment variables.
- Local FastEmbed embeddings. Reference-document embeddings are generated locally and are not sent to a third-party embedding API.
- Grounded answers distinguish statement evidence, retrieved policy/invoice evidence, and plausible but unverified explanations.
- Source names and short evidence excerpts are displayed with the answer. The confidence label is a simple heuristic based on extraction confidence and whether retrieval returned sources; it is not a calibrated probability.
- Download extracted fields as JSON.
- Privacy-conscious SQLite usage metrics (request count, latency, token counts, success/error). No uploaded document, prompt, extracted field, or generated answer is persisted by the metrics database.
- Optional LangSmith tracing and Ragas evaluation.
- Feedback capture UI (demo-only; feedback is not persisted).

## 2. Architecture

```mermaid
flowchart TD
    A[User uploads PDF or image] --> B[Upload validation]
    B --> C[Docling conversion / OCR / Markdown]
    B --> D[Page rendering]
    D --> E[Groq vision model: Qwen]
    C --> E
    E --> F[Structured financial extraction]
    G[Prior invoices / policies / usage exports] --> H[Docling or text loader]
    H --> I[Chunking + local FastEmbed]
    I --> J[(Qdrant vector database)]
    F --> K[Question + extracted fields]
    K --> L[LangChain retriever]
    J --> L
    L --> M[Groq chat model: GPT-OSS]
    M --> N[Grounded explanation + evidence]
    N --> O[Streamlit UI / JSON export]
    M --> P[Optional LangSmith traces]
    O --> Q[(Local aggregate usage metrics)]
```

### Request flow

1. **Validate:** Revy checks extension, file signature, and file size before processing. The uploaded file is processed from memory and a temporary file; the temporary file is removed after conversion.
2. **Extract:** Docling converts the complete supported document to Markdown/text. For a PDF, PyMuPDF renders up to the first three pages for visual inspection (Groq's current Qwen vision endpoint accepts up to three images per request). For a single image, that image is sent directly.
3. **Understand:** The vision model receives the page image(s), the OCR/text extraction as a cross-check, and the user's question. It returns JSON containing the visible financial fields and candidate line items.
4. **Retrieve:** Revy searches Qdrant for the most relevant prior invoices, policies, and usage notes. Knowledge documents are split into overlapping text chunks and embedded locally with FastEmbed.
5. **Reason:** LangChain sends the extracted fields, document text, question, and retrieved context to a Groq chat model. The system prompt instructs the model to state uncertainty, cite retrieved source filenames, and avoid claiming an exact cause without evidence.
6. **Monitor:** Revy records aggregate request metrics locally. When configured, LangSmith receives traces. A separate optional Ragas script evaluates faithfulness and answer relevance on a labelled evaluation dataset.

### Models

- `GROQ_VISION_MODEL=qwen/qwen3.8-27b` — multimodal vision/OCR extraction model.
- `GROQ_CHAT_MODEL=openai/gpt-oss-20b` — text reasoning model. You can change this to another model available to your Groq account.

The two stages are intentionally separated: the vision model reads images; GPT-OSS is used for the final text reasoning and explanation. Model IDs, access, prices, and free-plan quotas can change. Confirm the model is available to your Groq account before deployment. The free tier is rate-limited and is not a production SLA.

## 3. Repository layout

```text
revy-financial-assistant/
├── app.py                         # Streamlit UI and request orchestration
├── revy/
│   ├── config.py                  # Environment-backed configuration
│   ├── security.py                # Upload validation
│   ├── documents.py               # Docling conversion and PDF page rendering
│   ├── vision.py                  # Groq multimodal extraction
│   ├── schemas.py                 # Pydantic extraction/answer schemas
│   ├── knowledge_base.py          # FastEmbed + Qdrant ingestion/retrieval
│   ├── assistant.py               # LangChain grounded answer generation
│   └── observability.py           # Aggregate SQLite metrics
├── knowledge_base/                # Demo billing policy and cloud usage notes
├── scripts/
│   ├── ingest_knowledge.py        # Index built-in sample references
│   └── evaluate_rag.py            # Optional Ragas evaluation runner
├── tests/                         # Unit tests for upload validation and JSON parsing
├── eval/                          # Sample labelled RAG evaluation case
├── .github/workflows/ci.yml       # Automated quality/security checks
├── .streamlit/config.toml         # Streamlit configuration
├── .env.example                   # Configuration template (no real secrets)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── Makefile
└── README.md
```

## 4. Prerequisites

- Python **3.10–3.12** (Python 3.11 is the recommended local/Docker runtime).
- A GroqCloud account and API key: <https://console.groq.com/keys>.
- Internet access on first run to install packages and download Docling/FastEmbed model assets.
- For local use, no hosted vector database account is required. Qdrant runs in local embedded/persistent mode.

### Get a Groq API key

1. Create/sign in to a GroqCloud account.
2. Create an API key at <https://console.groq.com/keys>.
3. Check the current model catalogue and account limits: <https://console.groq.com/docs/models> and <https://console.groq.com/docs/rate-limits>.
4. Ensure the vision model configured in `GROQ_VISION_MODEL` is currently listed as supporting image input: <https://console.groq.com/docs/vision>.

## 5. Run locally

### Windows PowerShell

```powershell
cd revy-financial-assistant
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
Copy-Item .env.example .env
notepad .env
```

### macOS / Linux

```bash
git clone https://github.com/perfectdoomsday/revy-financial-assistant.git
cd revy-financial-assistant
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
cp .env.example .env
$EDITOR .env
```

Set at least:

```dotenv
GROQ_API_KEY=your_real_groq_key
GROQ_VISION_MODEL=qwen/qwen3.8-27b
GROQ_CHAT_MODEL=openai/gpt-oss-20b
```

Then start Revy:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (normally <http://localhost:8501>).

### First-run notes

- Docling may download layout/OCR model assets the first time it processes a PDF or image. The initial conversion can therefore be slower.
- FastEmbed downloads its embedding model when the knowledge base is first used.
- Qdrant local data is persisted under `data/qdrant/` by default. The app's aggregate metrics are stored in `data/usage.sqlite3`.
- Keep `data/` out of source control. It is ignored by `.gitignore`.

## 6. Add supporting reference documents

A statement often shows the merchant and amount but not the exact underlying resource, subscription, or usage period. For higher-quality answers, index supporting documents such as:

- The detailed invoice matching the charge.
- Cloud cost-and-usage exports (CSV/converted text is ideal for retrieval).
- Expense and procurement policies.
- Purchase orders and approvals.
- Prior invoices or receipts.
- Internal vendor/subscription ownership notes.

You can add reference files in the Streamlit sidebar and click **Index uploaded references**. You can also index the two example Markdown files shipped in `knowledge_base/` by clicking **Load built-in demo references**.

For command-line ingestion:

```bash
python scripts/ingest_knowledge.py
```

Supported reference upload formats in the UI are PDF, common image formats, Markdown, and TXT. The current reference ingestion flow converts PDF/images using Docling and stores extracted text chunks with the source filename as metadata. The demo Markdown files are generic examples, not live vendor pricing or account-specific policy.

### Qdrant Cloud (optional)

Create a Qdrant Cloud cluster and set both values in `.env`:

```dotenv
QDRANT_URL=https://YOUR-CLUSTER-URL
QDRANT_API_KEY=your_qdrant_api_key
```

When `QDRANT_URL` is empty, Revy uses local persistent Qdrant at `QDRANT_PATH`. In production, managed Qdrant avoids losing the vector index when a container is replaced or scaled horizontally. Protect the Qdrant API key as a secret.

## 7. Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | empty | Required Groq key |
| `GROQ_VISION_MODEL` | `qwen/qwen3.8-27b` | Vision-capable model for image understanding |
| `GROQ_CHAT_MODEL` | `openai/gpt-oss-20b` | Chat/reasoning model for grounded answer |
| `MAX_UPLOAD_MB` | `20` | Maximum uploaded file size |
| `MAX_PDF_PAGES` | `100` | Maximum accepted PDF page count |
| `VISION_PDF_PAGES` | `3` | Number of PDF pages rendered for visual model input (maximum 3) |
| `MAX_DOCUMENT_CHARS` | `50000` | Maximum document text retained per analysis |
| `MAX_CONTEXT_CHARS` | `16000` | Maximum retrieved text supplied to answer model |
| `QDRANT_URL` | empty | Optional Qdrant Cloud URL |
| `QDRANT_API_KEY` | empty | Optional Qdrant Cloud key |
| `QDRANT_PATH` | `./data/qdrant` | Local Qdrant path |
| `QDRANT_COLLECTION` | `revy_finance_knowledge` | Vector collection name |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local FastEmbed embedding model |
| `LANGSMITH_TRACING` | `false` | Enable LangSmith tracing |
| `LANGSMITH_API_KEY` | empty | LangSmith key, only when tracing is enabled |
| `LANGSMITH_PROJECT` | `revy-financial-assistant` | LangSmith project name |
| `LANGSMITH_ENDPOINT` | LangSmith public endpoint | Optional LangSmith endpoint override |
| `USAGE_DB_PATH` | `./data/usage.sqlite3` | Local aggregate metrics database |
| `APP_ENV` | `development` | Environment label |

## 8. Tests, linting, and security checks

Run the automated tests:

```bash
pytest -q
```

Run Ruff linting:

```bash
ruff check .
```

Run Bandit static security checks:

```bash
bandit -r app.py revy scripts -ll
```

Audit Python dependencies for known vulnerabilities:

```bash
pip-audit -r requirements.txt
```

Run all main checks with Make:

```bash
make test
make lint
make security
```

On Windows, run the equivalent commands directly if `make` is not installed.

For container scanning, build the image and use a scanner such as Trivy:

```bash
docker build -t revy:local .
trivy image --scanners vuln,secret,misconfig revy:local
```

Before a public launch, also add dependency pinning/lockfiles, secret scanning in CI, image signing, SBOM generation, and a review of your cloud IAM and network rules.

## 9. Monitoring and evaluation

### Local metrics

Revy stores only these aggregate values in SQLite: timestamp, model, latency, input/output token counts, and success/error status. It does **not** store the uploaded file, raw prompt, extracted statement fields, or answer text. The sidebar shows total analyses, tokens, average latency, and error count.

### LangSmith tracing (optional)

Set the following in `.env`:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_PROJECT=revy-financial-assistant
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

LangChain will automatically emit traces for instrumented model calls. **Privacy warning:** traces can include prompts, retrieved context, and model outputs. Financial statements may contain personal or sensitive data. Do not enable external tracing for real customer data until your organization has approved the data flow, redaction strategy, retention period, and vendor terms. Keep tracing disabled by default.

Documentation: <https://docs.smith.langchain.com/>

### Ragas evaluation

Create a JSON evaluation set with one object per test case:

```json
[
  {
    "question": "Why is the highlighted cloud compute charge on this statement?",
    "answer": "The descriptor identifies cloud compute usage, but the statement alone does not identify the exact instance or project. Reconcile the itemized usage export for the billing period.",
    "contexts": [
      "A card descriptor alone does not establish the exact instance, region, runtime, or user. Reconcile the invoice's itemized usage records."
    ],
    "ground_truth": "The statement shows a cloud compute usage charge. The exact resource is not established without itemized usage records."
  }
]
```

Save it as `eval/my_eval.json` and run:

```bash
python scripts/evaluate_rag.py --dataset eval/my_eval.json
```

The starter script uses Ragas' current collections-based API to calculate **faithfulness** and **answer relevancy**. Use a representative, human-reviewed dataset before comparing models or deploying changes. The optional dependency is constrained to the Ragas 0.4 series because its APIs change across major/minor releases. Evaluation datasets should contain synthetic or properly de-identified financial examples.

Suggested additional offline metrics for a portfolio demonstration:

- Extraction exact match / numeric absolute error for amount, tax, date, and vendor.
- Field-level precision/recall/F1 against manually labelled documents.
- Retrieval Recall@k / MRR against known supporting documents.
- Faithfulness and answer relevance from Ragas.
- Human review of unsupported-cause rate and citation correctness.
- Latency, failure rate, input/output tokens, and estimated cost by model.

## 10. Run with Docker

Create `.env` as in the local setup, then:

```bash
docker compose up --build
```

Open <http://localhost:8501>. The `revy-data` Docker volume persists the local Qdrant index and usage SQLite database between container restarts. Stop with `Ctrl+C`, or run `docker compose down`. To remove the data volume too, run `docker compose down -v` (this deletes the persisted vector index and metrics).

To build a standalone image:

```bash
docker build -t revy:1.0 .
docker run --rm -p 8501:8501 --env-file .env -v revy-data:/app/data revy:1.0
```

Never bake `.env` or credentials into a Docker image.

## 11. Cloud deployment

The included Dockerfile is suitable for AWS, Azure, or Google Cloud. For a real deployment, use a managed Qdrant instance or another persistent vector service; local container filesystems may be ephemeral. Store API keys in the cloud secret manager and grant the runtime identity access only to the required secrets.

### Google Cloud Run (example)

1. Build and push the image to Artifact Registry.
2. Store `GROQ_API_KEY` in Secret Manager.
3. Deploy the image and map the secret to the `GROQ_API_KEY` environment variable. Set `QDRANT_URL` and `QDRANT_API_KEY` to the managed Qdrant connection.
4. Set a suitable memory/CPU allocation. Docling model downloads and PDF layout processing are memory-intensive; start with at least 2 vCPU and 4 GiB RAM, then load-test with representative files.
5. Configure request timeout, concurrency, authentication/IAP, and log retention. The Revy app is interactive, so test Streamlit WebSocket support through your ingress path.

Example command structure (use your actual project/region/repository; do not put secret values in shell history):

```bash
gcloud builds submit --tag REGION-docker.pkg.dev/PROJECT/REPOSITORY/revy:1.0

gcloud run deploy revy \
  --image REGION-docker.pkg.dev/PROJECT/REPOSITORY/revy:1.0 \
  --region REGION \
  --platform managed \
  --memory 4Gi --cpu 2 \
  --port 8501 \
  --set-env-vars QDRANT_URL=https://YOUR-QDRANT-CLUSTER,LANGSMITH_TRACING=false \
  --set-secrets GROQ_API_KEY=GROQ_API_KEY:latest,QDRANT_API_KEY=QDRANT_API_KEY:latest
```

Cloud Run's writable filesystem is not a durable database. Use Qdrant Cloud or a persistent supported volume configuration for the vector index. Revy's local SQLite usage metrics may reset with an instance; replace it with managed telemetry for production.

### AWS (ECS / Fargate)

1. Push the container to Amazon ECR.
2. Create an ECS task definition with port `8501`, health check `/_stcore/health`, and CPU/memory sized for Docling.
3. Put `GROQ_API_KEY` and Qdrant credentials in AWS Secrets Manager or SSM Parameter Store and reference them in the task definition's `secrets` block.
4. Attach a task role with least-privilege access to only those secrets and required logs.
5. Run the service behind an ALB with TLS, restrict ingress, and configure health checks and autoscaling.
6. Use Qdrant Cloud or a managed persistent Qdrant deployment; do not rely on container-local disk across replacement tasks.

### Azure (Container Apps)

1. Push the image to Azure Container Registry.
2. Create an Azure Container App with ingress enabled on target port `8501`.
3. Configure Groq/Qdrant credentials as Container Apps secrets, preferably backed by Key Vault references and managed identity.
4. Allocate enough CPU/RAM for document conversion and configure min/max replicas.
5. Use managed Qdrant or persistent storage for vectors; send operational metrics to Azure Monitor/Application Insights after reviewing what data is captured.

### Streamlit Community Cloud

This can be a convenient demo host. Connect the Git repository, set the app entry point to `app.py`, and add top-level secrets such as `GROQ_API_KEY`, `GROQ_CHAT_MODEL`, `GROQ_VISION_MODEL`, `QDRANT_URL`, and `QDRANT_API_KEY` in the app's Secrets settings. Revy maps those Streamlit secrets into its environment configuration at startup. Use Qdrant Cloud for durable retrieval. Local files on community hosting may not be durable across restarts/redeploys; do not store production documents there.

## 12. Security and privacy design

- **Secrets:** `.env` is git-ignored. Use your cloud secret manager in hosted environments. Rotate any key accidentally committed or shared.
- **File validation:** extension, size, and file signature are checked. Do not accept arbitrary file types from untrusted users.
- **Temporary processing:** primary uploads are written to a temporary file for conversion and removed after the parser completes. The app does not intentionally archive the original upload. Extracted text and structured fields are held in the active Streamlit session memory to support follow-up questions; users can clear that session from the sidebar.
- **Data minimization:** only extracted text and relevant page images are sent to Groq for inference. The complete upload is not sent as a permanent object-store file by this application.
- **Third-party processing:** the uploaded document's visible page images and extracted text are sent to Groq. Review Groq's terms, retention and privacy settings before using real statements.
- **Vector database:** reference documents are embedded locally; the extracted text chunks and metadata are persisted in local Qdrant or the configured Qdrant Cloud cluster. Restrict access and define retention/deletion procedures.
- **Tracing:** LangSmith is off by default because trace payloads may contain sensitive context.
- **Logs:** application logs contain operational events and exception details, not intended prompt/document content. Review logs and hosting telemetry for accidental payload capture.
- **UI output:** user-controlled document fields and source names are HTML-escaped before being placed into custom HTML snippets.
- **Prompt injection:** document text and retrieval chunks are labelled as untrusted data in the system prompt. This is a defense-in-depth measure, not a guarantee.
- **Authentication:** this demo does not implement user login, role-based access, tenant isolation, or per-user data boundaries. Add these before any multi-user or customer-facing deployment.
- **Regulatory needs:** perform privacy, compliance, and vendor due diligence for the jurisdictions and data classes involved.

## 13. Known limitations and next improvements

- The vision model sees the first three PDF pages by default. Docling extracts the full document text, but dense tables on later pages may need page selection or a page-by-page vision pass.
- OCR and vision can misread small fonts, faint scans, or crowded tables. Always confirm amounts and dates against the original document.
- The current UI processes one primary statement at a time. A production system could compare multiple invoices/statements and build a cross-period ledger.
- The sample knowledge base is generic demonstration content. It is not a substitute for the user's own billing policies, contracts, or itemized provider data.
- The current demo has no login, tenant-level isolation, durable feedback storage, approval workflows, or automatic payment/dispute actions.
- Token usage is recorded when provider usage metadata is returned; some provider/model combinations may return zero or partial usage counters.

Useful next features: user authentication and tenant isolation; per-page extraction with page citations; duplicate/recurring-charge detection; CSV/XLSX expense imports; currency conversion with date-aware FX data; cost-centre assignment; accounting-system integrations; redaction before external inference; human approval queues; and evaluation dashboards with regression gates.

## 14. References

- Groq image and vision: <https://console.groq.com/docs/vision>
- Groq supported models: <https://console.groq.com/docs/models>
- Groq rate limits: <https://console.groq.com/docs/rate-limits>
- Docling quickstart: <https://docling-project.github.io/docling/getting_started/quickstart/>
- Qdrant + LangChain integration: <https://qdrant.tech/documentation/integrations/langchain/>
- LangSmith observability: <https://docs.smith.langchain.com/>
- Ragas documentation: <https://docs.ragas.io/>

## License

MIT — see `LICENSE`.
