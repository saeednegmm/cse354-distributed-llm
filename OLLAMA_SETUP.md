# Ollama Setup (Local and Thunder Compute)

The project supports three LLM backends:

| Backend        | Where it runs                                |
|----------------|----------------------------------------------|
| `stub`         | In-process; configurable simulated delay     |
| `transformers` | Local CPU; `distilgpt2` via HuggingFace      |
| `ollama`       | Local Ollama or remote GPU VMs (Thunder, etc)|

The Ollama backend is implemented in `llm/ollama_engine.py`. One
`OllamaEngine` is constructed per base URL and assigned to a single
`GPUWorker`, so the scheduler can fan out across multiple real GPU
back ends.

Two runners are provided:

- `run_ollama_test.py` — single Ollama backend (local or one VM).
- `run_thunder_ollama_test.py` — N Ollama VMs, one worker per VM,
  intended for the 1000-user load test.

---

## A. Local Ollama

1. Install Ollama from <https://ollama.com/download>.
2. Pull a small model:
   ```
   ollama pull llama3.2:1b
   ```
3. Run the test:
   ```
   python run_ollama_test.py
   ```
   Defaults: `http://127.0.0.1:11434`, `llama3.2:1b`, 12 users, 4 workers.

To target a remote VM:
```
python run_ollama_test.py --base-url http://VM_IP:11434 --model llama3.2:1b
```

Metrics are saved to `results/ollama.json`.

---

## B. Thunder Compute (1000-user GPU run)

This is the recipe used to produce the 1000/1000 result documented
in section 5.7 of the project report.

### B.1. Provision the VMs

1. Sign up at <https://thundercompute.com>.
2. Console -> Templates -> Ollama -> Create Instance. Defaults
   (RTX A6000, 4 vCPUs, 32 GB RAM, 100 GB storage) are fine. Click
   Launch Instance twice for two instances and wait until both
   show `RUNNING`.
3. Authentication -> Generate Token. Copy the token.

### B.2. Install and authenticate the Thunder CLI

```powershell
Invoke-WebRequest -Uri https://storage.googleapis.com/thunder-cli/tnr/releases/latest/windows/tnr_windows_amd64.msi -OutFile $env:TEMP\tnr.msi
Start-Process msiexec.exe -ArgumentList "/i `"$env:TEMP\tnr.msi`" /passive /norestart" -Verb RunAs -Wait

$env:Path += ";C:\Program Files (x86)\tnr"
[Environment]::SetEnvironmentVariable("TNR_API_TOKEN", "<paste-token>", "User")
# Open a fresh PowerShell so the env var is picked up:
tnr status
```

### B.3. Forward port 11434 and start Ollama on each VM

The Ollama template installs the `ollama` binary but does not start
the service automatically. Start it manually.

```powershell
tnr ports forward 0 --add 11434
tnr ports forward 1 --add 11434

# One-shot connect to seed ~/.ssh/config with tnr-0 and tnr-1 aliases
tnr connect 0 echo seeded
tnr connect 1 echo seeded
```

```bash
cat > /tmp/start_ollama.sh <<'EOF'
#!/bin/bash
pkill -9 ollama 2>/dev/null; sleep 1
nohup env OLLAMA_HOST=0.0.0.0:11434 OLLAMA_NUM_PARALLEL=8 OLLAMA_MAX_LOADED_MODELS=1 \
    /usr/local/bin/ollama serve > /tmp/ollama.log 2>&1 &
sleep 2
pgrep -f 'ollama serve'
ss -tlnp | grep 11434
EOF
ssh -o BatchMode=yes tnr-0 'bash -s' < /tmp/start_ollama.sh
ssh -o BatchMode=yes tnr-1 'bash -s' < /tmp/start_ollama.sh

ssh -o BatchMode=yes tnr-0 'ollama pull llama3.2:1b' &
ssh -o BatchMode=yes tnr-1 'ollama pull llama3.2:1b' &
wait
```

`OLLAMA_NUM_PARALLEL=8` enables concurrent batching at the server
side. Without it, requests serialize.

### B.4. Run the load test

```powershell
python run_thunder_ollama_test.py `
    --vm-urls "https://<UUID_0>-11434.thundercompute.net,https://<UUID_1>-11434.thundercompute.net" `
    --model llama3.2:1b `
    --users 1000 `
    --max-tokens 32 `
    --worker-capacity 64 `
    --timeout-s 600
```

`--worker-capacity 64` -> queue_limit = 8 * 64 = 512 per worker. With
two workers the cluster admits the entire 1000-user burst into the
queue without `WorkerOverloaded` retries.

### B.5. Deprovision

```powershell
tnr delete 0 --yes
tnr delete 1 --yes
tnr status
```

---

## C. Troubleshooting

| Symptom                                          | Likely cause                                                         |
|--------------------------------------------------|----------------------------------------------------------------------|
| `Connection refused`                             | Ollama bound to 127.0.0.1; restart with `OLLAMA_HOST=0.0.0.0:11434`  |
| `timed out`                                      | Firewall closed or VM down                                            |
| `model not pulled`                               | Run `ollama pull <model>` on that VM                                  |
| Throughput far below GPU capacity                | `OLLAMA_NUM_PARALLEL` not set                                         |
| `model requires more system memory than available` | Lower `--max-tokens` or pass smaller `num_ctx` in the engine          |
| Many `no healthy workers` errors                 | Heartbeat timeout too tight; the runner already uses 120 s            |
