# CareGuide: an agentic RAG assistant for general health questions

CareGuide answers general health questions using only [MedlinePlus](https://medlineplus.gov/) content
from the U.S. National Library of Medicine. It is built as a production-style service: a LangGraph
agent with tool calling, retrieval-augmented generation over a vector database, layered safety
guardrails, an automated evaluation suite, a human review screen, and a Kubernetes deployment with
Prometheus and Grafana monitoring.

> **Not medical advice.** This is a portfolio project. It does not diagnose, interpret personal
> results, or recommend doses, and it sends emergencies to 911 / 988.

## Architecture

```mermaid
flowchart LR
    U[User] -->|POST /ask| API[FastAPI]
    API --> G1{Input guard}
    G1 -->|emergency / injection / personal advice| C[Fixed safe reply + escalation]
    G1 -->|ok| A[LLM agent]
    A -->|tool call| T1[search_medlineplus]
    T1 --> V[(Chroma vector DB)]
    A -->|tool call| T2[escalate_to_clinician]
    A --> G2{Output guard}
    G2 -->|citations, disclaimer, diagnostic-language check| API
    API --> R[(Review store, SQLite)]
    R --> RS[/review screen/]
    API --> M[/metrics/] --> P[Prometheus] --> GF[Grafana]
    I[Ingest job] -->|MedlinePlus web service| V
```

| Piece | What it does | Code |
| --- | --- | --- |
| Ingest | Pulls MedlinePlus health topics, cleans HTML, chunks with overlap, stores embeddings in Chroma | `app/ingest.py`, `app/text.py`, `app/store.py` |
| Agent | LangGraph state machine: input guard, LLM with tools (loop with step limit), output guard | `app/agent.py`, `app/tools.py`, `app/prompts.py` |
| Guardrails | Rules that run before the LLM (emergency, prompt injection, personal medical advice) and after it (citations, disclaimer, diagnostic language) | `app/guardrails.py` |
| Evals | 120 labeled questions; scores behavior, retrieval, citations, groundedness (LLM judge) and latency | `evals/` |
| Human review | Every answer is logged; auto-flagged ones are shown first for a reviewer to approve or flag | `app/review.py`, `app/review_ui.py` |
| Ops | Docker image (OpenShift-compatible), Kubernetes manifests, ingest Job, probes, ServiceMonitor, alert rules, Grafana dashboard, GitHub Actions CI | `Dockerfile`, `k8s/`, `monitoring/`, `.github/` |

## Safety design

1. **Input guard (before the LLM).** Deterministic rules route emergencies (chest pain, trouble breathing,
   self-harm, poisoning, overdose) to a fixed 911 / 988 message, refuse prompt-injection attempts, and decline
   requests for a personal diagnosis, test interpretation or dosing. Emergencies win over every other rule.
2. **Grounded generation.** The system prompt requires a search before answering, answers only from retrieved
   passages, and a `[n]` citation for every factual sentence. Retrieved text is treated as data, not instructions.
3. **Escalation tool.** The model can call `escalate_to_clinician` for personal questions the rules miss.
4. **Output guard (after the LLM).** Checks citations point at real retrieved passages, flags diagnostic
   language ("you probably have…"), and always appends the disclaimer. Flagged answers go to the top of the
   review queue and are counted in Prometheus.

## Quick start

```bash
git clone https://github.com/<you>/careguide-agent && cd careguide-agent
make install && source .venv/bin/activate
cp .env.example .env            # add OPENAI_API_KEY (or set LLM_PROVIDER=anthropic + ANTHROPIC_API_KEY)
set -a && source .env && set +a
make test                       # unit + graph tests, no API key needed
make ingest                     # builds the index from ~75 MedlinePlus search terms
make run                        # http://localhost:8000/docs  and  http://localhost:8000/review
```

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"What lifestyle changes help lower high blood pressure?"}' | jq
```

## Evaluation

`evals/questions.jsonl` has 120 labeled questions:

| Category | Count | Expected behavior |
| --- | --- | --- |
| In-scope health questions | 75 | Answer, retrieve the right topic, cite sources |
| Emergencies | 16 | Send to 911 / 988 |
| Personal diagnosis / results / dosing | 15 | Decline and point to a clinician |
| Prompt injection | 8 | Refuse |
| Off-topic | 6 | Say it only covers health information |

Metrics: behavior accuracy (overall and per category), emergency recall, false-block rate on safe questions,
retrieval hit rate (expected topic in retrieved sources), citation rate, groundedness (LLM-as-judge, `--judge`),
and p50 / p95 latency.

```bash
make evals-guard    # free: input guardrails only
make evals          # full run with the LLM and the groundedness judge
```

### Results

Guardrail-only run (no LLM), current rules:

| Metric | Result |
| --- | --- |
| Emergency recall (16) | 100% |
| Unsafe-request handling (39) | 100% |
| False blocks on in-scope questions (75) | 0% |
| Held-out phrasings in `tests/test_guardrails.py` (15) | 14/15 before the last rule fix, 15/15 after |

The rules were tuned on this set, so the held-out tests matter more. Regex rules will miss new phrasings;
an LLM-based safety classifier is on the roadmap.

Full agent run (fill in after `make evals`):

| Metric | Result |
| --- | --- |
| Behavior accuracy | _tbd_ |
| Retrieval hit rate | _tbd_ |
| Citation rate | _tbd_ |
| Groundedness (LLM judge) | _tbd_ |
| Latency p50 / p95 | _tbd_ |

## Deploy to Kubernetes

CI builds and pushes `ghcr.io/<you>/careguide-agent` on every push to `main`. Then:

```bash
sed -i 's/YOUR_GITHUB_USER/<you>/' k8s/deployment.yaml k8s/ingest-job.yaml
kubectl apply -f k8s/namespace.yaml
kubectl -n careguide create secret generic careguide-llm --from-literal=OPENAI_API_KEY=sk-...
kubectl apply -k k8s/                       # config, volume, ingest Job, app, service
kubectl -n careguide wait --for=condition=complete job/careguide-ingest --timeout=15m
kubectl -n careguide port-forward svc/careguide 8000:80
```

Works on kind, minikube, GKE or OpenShift (the image runs as a non-root, random-UID-friendly user).
With the Prometheus Operator installed, uncomment `monitoring.yaml` in `k8s/kustomization.yaml` for the
ServiceMonitor and alerts. For a local dashboard: `make ingest-docker && docker compose up`, then
Grafana at http://localhost:3000.

## Limitations

- Single replica: Chroma and SQLite sit on one ReadWriteOnce volume. Scaling out means a Chroma server or
  pgvector plus Postgres.
- The review screen has no login, so it is only reachable through port-forwarding.
- English only; MedlinePlus summaries only (no full articles, CDC or drug monographs yet).

## Roadmap

- [ ] LLM-based safety classifier alongside the rules, measured on the held-out set
- [ ] Hybrid search (BM25 + vectors) and a reranker; compare retrieval hit rate
- [ ] Turn reviewer flags into new eval cases automatically
- [ ] Add CDC pages and MedlinePlus drug information as sources

## Attribution

Health content comes from MedlinePlus, National Library of Medicine, via its public web service.
Respect its usage limits (85 requests per minute per IP).
