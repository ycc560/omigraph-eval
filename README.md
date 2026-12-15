# OmiGraph-Eval

OmiGraph-Eval is a text-only mini benchmark for evaluating whether language models can distinguish misleading semantic risk, ordinary context, and cases where the supplied text is insufficient. It is a new, independent project; the existing course project has not been modified.

The first version uses a 100-item synthetic Chinese benchmark, three prompt strategies, and adapters for a local Ollama model plus optional hosted Qwen/GLM APIs. The benchmark is a methodology prototype, not a representative estimate of production performance. Its labels are draft annotations and should receive independent human review before external claims.

## What is included

- 100 text items: 20 development items and 80 fixed test items.
- Five abilities: explicit risk, implicit risk, ordinary context, boundary/complex context, and insufficient evidence.
- Batch inference, strict JSON parsing, deterministic scoring, per-class and per-ability metrics, latency and request reliability.
- Bad-case exports and a fixed development-set regression comparison.
- Three prompt variants: `baseline`, `evidence_first` (V1), and `evidence_first_v2` (V2).

No video, model training or web UI is included. Results below are from recorded local runs.

## Setup

Python 3.10+ is recommended. The evaluator itself uses only the Python standard library.

### Local, no per-request API charge

The recommended default is Ollama with `qwen3.5:4b`. It runs on your computer, so it does not use a Bailian API key or incur per-request API charges. The Ollama model weights are about 3.3–4.0 GB; the existing 4 GB RTX 3050 may offload some work to system RAM. If memory is tight, `qwen3.5:2b` is smaller (about 2.7–3.1 GB) but may be less capable.

The installed Ollama runtime may be too old for Qwen3.5. If so, install the pinned portable Windows runtime (about 1.77 GB) into the project directory; this does not update the system-wide installation:

```powershell
.\install_ollama_portable.ps1
```

Start a dedicated Ollama server in one PowerShell window. This server uses a separate port and stores all model files under `OmiGraph-Eval\models\ollama`; it does not change or stop an existing Ollama service:

```powershell
.\start_ollama_d_drive.ps1
```

In a second PowerShell window, download the model to that server:

```powershell
.\pull_ollama_model.ps1
```

For evaluation, point the client at the dedicated server:

```powershell
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11435"
python run_eval.py --split dev --models ollama --prompts baseline,evidence_first
```

See the [Ollama Qwen3.5 model page](https://ollama.com/library/qwen3.5) for variants and sizes.

If you prefer the smaller model:

```powershell
$env:OLLAMA_HOST = "127.0.0.1:11435"
ollama pull qwen3.5:2b
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11435"
$env:OLLAMA_MODEL = "qwen3.5:2b"
```

### Optional hosted APIs

To compare against hosted Qwen or GLM, set credentials in the current PowerShell session; never put real keys in source files:

```powershell
$env:DASHSCOPE_API_KEY = "..."
$env:ZHIPUAI_API_KEY = "..."
```

Hosted Qwen defaults to `qwen3.8-flash`, which the [official model page](https://help.aliyun.com/zh/model-studio/qwen3-8-flash) lists as token-billed, not guaranteed free. Hosted model access and any trial quota depend on your account. Override IDs with `QWEN_MODEL` or `GLM_MODEL` only when you confirm the model is enabled in your account.

## Validate without calling a model

```powershell
python -m unittest discover -s tests -v
python run_eval.py --validate-data
python run_eval.py --estimate
```

## Run a live evaluation

Local Ollama runs do not require confirmation. Hosted API calls require explicit confirmation.

```powershell
python run_eval.py --split dev --models ollama --prompts baseline,evidence_first
```

Use the development split to inspect errors and revise the prompt. The recorded V2 regression used:

```powershell
python run_eval.py --split dev --models ollama --prompts evidence_first_v2
```

Then run the fixed test set for the final comparison:

```powershell
python run_eval.py --split test --models ollama --prompts baseline,evidence_first_v2
```

Hosted API calls require `--confirm-api-calls` and may incur charges. For example, when both keys and model access are ready:

```powershell
python run_eval.py --split dev --models ollama,qwen,glm --prompts baseline,evidence_first --confirm-api-calls
```

Each run writes raw responses, metrics, and bad cases to a timestamped folder under `results/`. Failed requests are recorded explicitly; they are never converted into successful-looking default predictions. HTTP 429 stops the run immediately to avoid repeating a quota failure. Keep model IDs, prompt versions, and run folders unchanged when comparing regression results.

## Project layout

```text
OmiGraph-Eval/
├── .gitignore
├── data/
│   └── text_benchmark.tsv
├── docs/
│   ├── annotation_guideline.md
│   ├── benchmark_design.md
│   └── evaluation_report.md
├── src/
│   ├── adapters.py
│   ├── bad_case.py
│   ├── benchmark.py
│   ├── evaluator.py
│   ├── metrics.py
│   ├── prompts.py
│   └── reporting.py
├── start_ollama_d_drive.ps1
├── pull_ollama_model.ps1
├── install_ollama_portable.ps1
├── models/ollama/             # Local Qwen weights; not tracked
├── tools/ollama/              # Portable runtime; not tracked
├── tests/
├── requirements.txt
└── run_eval.py
```

## Recorded results

Local Ollama `qwen3.5:4b`, 220 formal requests, all successfully parsed. Accuracy and Macro-F1 are classification metrics against draft labels.

| Split | Prompt | Correct | Accuracy | Macro-F1 | Reference match |
|---|---|---:|---:|---:|---:|
| dev | baseline | 16/20 | 80% | 0.5833 | 62.5% |
| dev | evidence_first | 17/20 | 85% | 0.7333 | 87.5% |
| dev | evidence_first_v2 | 20/20 | 100% | 1.0000 | 62.5% |
| test | baseline | 59/80 | 73.75% | 0.5252 | 45.59% |
| test | evidence_first_v2 | 67/80 | 83.75% | 0.8232 | 47.06% |

V2 adds an information-sufficiency check before assigning `no_risk`. On the fixed test set it fixes 14 errors and introduces 6, for a net gain of 8 correct predictions. Insufficient-evidence dimension accuracy rises from 0% to 100%, while complex-context accuracy drops from 93.75% to 68.75%; implicit-risk accuracy stays at 65%.

Run directories: `results/20261215_000019_dev/`, `results/20261215_003042_dev/`, `results/20261215_003654_test/`. See [evaluation report](docs/evaluation_report.md) for metric definitions and limitations. The built-in regression CSV compares baseline and V1 within one dev run; V2 comparisons here were computed offline by sample ID.

## Limitations and historical runs

- Synthetic draft labels have not been independently double-annotated or adjudicated. Results do not represent production performance.
- Only one local model was successfully evaluated. The earlier hosted Qwen run (`20261213_225754_dev`, qwen-turbo) recorded 40 HTTP 429 failures and no valid quality scores; GLM was not called. Current code stops on HTTP 429.
- Evidence grounding accepts empty strings; reference matching is strict substring containment, not semantic explanation quality.
- JSON compliance means successful parsing and field validation, including parser recovery.
- V2 is frozen after test evaluation. Further tuning on these test cases would require a new held-out set.
