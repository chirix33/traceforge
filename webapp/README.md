# TraceForge demo app

Uses the frozen TraceForge 1.0.0 wheel in `vendor/`. It will not start if the code stamp differs.

```
cd frontend && npm ci && npm run build
cd ../backend && python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt ../vendor/traceforge-1.0.0-py3-none-any.whl
.venv/Scripts/python -m uvicorn tfapp.main:app --port 8100
```

Copy `.env.example` to `.env` for live models. Without keys, prepared datasets replay. Tests: `pip install pytest httpx`, then `python -m pytest` in `backend`.

Deploy the Dockerfile as one instance with a disk at `/data`. Serverless hosts do not fit: jobs run for minutes and runs are files. Set `TF_TRUST_PROXY=1` only behind a proxy that sets `X-Forwarded-For`.

On Railway: attach a volume at `/data`, set `RAILWAY_RUN_UID=0` (volumes mount as root), enter the `.env` values under Variables, and keep one replica. `.env` is not copied into the image.

## License

The code is MIT (see `LICENSE` at the repository root). The datasets in `samples/` are not: each keeps its own license, listed in `samples/samples.json`.
