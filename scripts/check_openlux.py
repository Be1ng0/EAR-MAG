"""Validate OpenLux configuration without sending prompts or research data."""

import argparse

import httpx

from backends import openlux
from config import ROOT, Config


def check(online=False):
    cfg = Config.load(ROOT / "configs/openlux.yaml")
    if cfg.provider != "openlux" or cfg.mock_llm or cfg.mock_media:
        raise RuntimeError("请检查 configs/openlux.yaml 的服务与模拟开关")
    auth = openlux.headers()
    models = {
        "文本": cfg.llm_model,
        "图文审核": cfg.vlm_critic_model,
        "文生图": cfg.t2i_model,
        "图生视频" if cfg.enable_video else "图生视频（关闭）": cfg.i2v_model,
    }
    if cfg.embedding_model:
        models["向量检索"] = cfg.embedding_model
    print("本地配置与凭据已读取。")
    available = None
    if online:
        with openlux.client(20) as http:
            response = http.get(openlux.BASE + "/v1/models", headers=auth)
            response.raise_for_status()
            available = {entry["id"] for entry in response.json()["data"]}
    for role, model in models.items():
        status = "未联网" if available is None else "已列出" if model in available else "未列出"
        print(f"{role}  {model}  {status}")
    if available is not None and not set(models.values()) <= available:
        raise SystemExit("请检查未列出的模型或令牌权限。")
    print("未请求生成或上传样本。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true", help="只向 OpenLux 请求模型列表")
    args = parser.parse_args()
    try:
        check(args.online)
    except httpx.HTTPStatusError as exc:
        raise SystemExit(f"OpenLux 返回 HTTP {exc.response.status_code}") from None
    except (OSError, RuntimeError, httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"检查未通过（{type(exc).__name__}），请核对网络、密钥和配置。") from None


if __name__ == "__main__":
    main()
