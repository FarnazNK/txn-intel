# Transaction sequence transformer

This optional research experiment uses a small randomly initialized Hugging Face BERT encoder over numeric transaction sequences. It is trained locally on synthetic data; it does not download pretrained weights, require tokens, execute remote model code, or use paid APIs. This is training from scratch, not pretrained model fine-tuning.

Use a separate Python 3.11 virtual environment to avoid changing the existing TensorFlow/PyTorch runtime. Install a reviewed, security-supported CPU PyTorch build from its official index, then install requirements-transformer.txt. Dependency ranges are compatibility bounds, not a hash-locked supply chain.

```bash
python -m venv .venv-transformer
source .venv-transformer/bin/activate
python -m pip install 'torch>=2.8,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-transformer.txt
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest tests/test_transaction_transformer.py -q
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m scripts.train_transaction_transformer
```

Generate the small synthetic dataset with the existing generator first, using the core environment. The experiment refuses datasets above its configured row limit. It uses strictly earlier same-customer transactions, keeps timestamp ties together, fits the scaler on training data only, selects epochs on validation AP, and compares with gradient boosting on the same test partition. The baseline sees current-transaction features only, so this comparison does not isolate the effect of architecture from additional history. A matched history-feature baseline is future work.

Artifacts are Safetensors weights and JSON metadata, not pickle. Results are not automatically registered, promoted, or served. Output directories must be new. No measured performance claims are made until a run completes. Pretrained support-ticket fine-tuning, model registry integration, calibration and production inference remain separate work. Never train on real financial or customer records without authorization and privacy controls.

The isolated research environment requires Transformers 5.10 or newer within major version 5 and patched filelock/setuptools versions. CI audits installed packages and separately checks the public version of the CPU PyTorch wheel. Unresolved advisories remain release blockers.
