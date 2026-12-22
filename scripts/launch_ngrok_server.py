# Cell 5: On-demand HTTPS launch script for Kaggle/Colab -> Antigravity frontend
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
    static_domain = _get_secret("NGROK_DOMAIN")  # Optional free ngrok static domain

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

    cmd = ["mini-engine", "serve", "--config", args.config, "--host", "127.0.0.1", "--port", str(args.port)]
    if args.model:
        cmd.extend(["--model", args.model])
    if args.eviction_policy:
        cmd.extend(["--eviction-policy", args.eviction_policy])

    print(f"Launching server: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, env=env)

    tunnel = None
    try:
        # Wait up to 90s for model weights to load and /health to respond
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
        connect_kwargs = {"addr": args.port, "proto": "http", "bind_tls": True}
        if static_domain:
            connect_kwargs["hostname"] = static_domain
        tunnel = ngrok.connect(**connect_kwargs)
        public_url = tunnel.public_url

        print("\n" + "=" * 68)
        print("mini-engine GPU backend is LIVE over HTTPS!")
        print(f"  Public Base URL : {public_url}")
        print(f"  Health Endpoint : {public_url}/health")
        print(f"  OpenAI Chat API : {public_url}/v1/chat/completions")
        print(f"  Built-in Chat   : {public_url}/chat")
        print(f"  Live Dashboard  : {public_url}/dashboard")
        print(f"  Bearer Auth     : {'ENABLED (MINI_ENGINE_API_KEY)' if api_key else 'DISABLED'}")
        print("=" * 68)
        print("Press Stop (interrupt cell) when you want to shut down the server.\n")

        proc.wait()
    except KeyboardInterrupt:
        print("\nShutting down mini-engine and ngrok tunnel...")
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
        print("Shutdown complete.")


if __name__ == "__main__":
    main()
