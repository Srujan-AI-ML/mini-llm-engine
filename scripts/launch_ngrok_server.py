# On-demand HTTPS launch script for pyngrok 9.x / ngrok v3 Endpoints
import argparse
import os
import subprocess
import sys
import time

import httpx


def _get_secret(name: str, default: str = "") -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name).strip()
    except Exception:
        return default


def main() -> None:
    parser = argparse.ArgumentParser(description="Start mini-engine behind an HTTPS ngrok tunnel")
    parser.add_argument("--config", type=str, default="settings.toml")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--eviction-policy", type=str, choices=["lru", "lfu"], default=None)
    args = parser.parse_args()

    ngrok_token = _get_secret("NGROK_AUTHTOKEN")
    api_key = _get_secret("MINI_ENGINE_API_KEY")
    static_domain = _get_secret("NGROK_DOMAIN")

    if not ngrok_token:
        raise RuntimeError(
            "Missing NGROK_AUTHTOKEN. Add it in Kaggle Add-ons -> Secrets (or export NGROK_AUTHTOKEN)."
        )

    try:
        from pyngrok import conf, ngrok
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyngrok"], check=True)
        from pyngrok import conf, ngrok

    env = {**os.environ}
    if api_key:
        env["MINI_ENGINE_API_KEY"] = api_key

    cmd = [
        "mini-engine", "serve",
        "--config", args.config,
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ]
    if args.model:
        cmd.extend(["--model", args.model])
    if args.eviction_policy:
        cmd.extend(["--eviction-policy", args.eviction_policy])

    print(f"Launching server: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, env=env)

    tunnel = None
    try:
        health_url = f"http://127.0.0.1:{args.port}/health"
        ready = False
        for _ in range(180):
            if proc.poll() is not None:
                raise RuntimeError(f"mini-engine exited prematurely with code {proc.returncode}")
            try:
                if httpx.get(health_url, timeout=1.0).status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)

        if not ready:
            raise TimeoutError("Timed out waiting for mini-engine /health endpoint.")

        conf.get_default().auth_token = ngrok_token
        connect_kwargs = {"addr": str(args.port)}
        if static_domain:
            clean_domain = (
                static_domain.replace("https://", "")
                .replace("http://", "")
                .strip("/")
            )
            connect_kwargs["url"] = f"https://{clean_domain}"

        tunnel = ngrok.connect(**connect_kwargs)
        public_url = tunnel.public_url

        print("\n" + "=" * 68, flush=True)
        print("mini-engine GPU backend is LIVE over HTTPS!", flush=True)
        print(f"  Public Base URL : {public_url}", flush=True)
        print(f"  Health Endpoint : {public_url}/health", flush=True)
        print(f"  OpenAI Chat API : {public_url}/v1/chat/completions", flush=True)
        print(f"  Built-in Chat   : {public_url}/chat", flush=True)
        print(f"  Live Dashboard  : {public_url}/dashboard", flush=True)
        print(f"  Bearer Auth     : {'ENABLED (MINI_ENGINE_API_KEY)' if api_key else 'DISABLED'}", flush=True)
        print("=" * 68, flush=True)
        print("Press Stop (interrupt cell) when you want to shut down the server.\n", flush=True)

        proc.wait()
    except KeyboardInterrupt:
        print("\nShutting down mini-engine and ngrok tunnel...", flush=True)
    finally:
        if tunnel is not None:
            try:
                ngrok.disconnect(tunnel.public_url)
            except Exception:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        print("Shutdown complete.", flush=True)


if __name__ == "__main__":
    main()
