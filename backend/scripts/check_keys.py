#!/usr/bin/env python3
"""Verifica las claves del .env con llamadas mínimas, sin mostrarlas.

Uso, desde la carpeta backend:  uv run python scripts/check_keys.py
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from openai import OpenAI
from zep_cloud.client import Zep

from app.config import Config, project_root_env
from app.utils.openai_chat_compat import (
    create_chat_completion,
    extract_chat_completion_text,
)

TOOL = {
    "type": "function",
    "function": {
        "name": "create_post",
        "description": "Publica un mensaje",
        "parameters": {
            "type": "object",
            "properties": {"content": {"type": "string"}},
            "required": ["content"],
        },
    },
}


def require(name, value):
    if not value or value.startswith("your_"):
        raise ValueError(f"falta completar {name} en el .env")
    return value


def llm_client():
    key = require("LLM_API_KEY", Config.LLM_API_KEY)
    return OpenAI(api_key=key, base_url=Config.LLM_BASE_URL, timeout=60, max_retries=0)


def check_json():
    response = create_chat_completion(
        llm_client(),
        model=Config.LLM_MODEL_NAME,
        messages=[{"role": "user", "content": 'Responde solo este JSON: {"ok": true}'}],
        temperature=0.3,
        response_format={"type": "json_object"},
    )
    json.loads(extract_chat_completion_text(response))


def check_tools():
    response = llm_client().chat.completions.create(
        model=Config.LLM_MODEL_NAME,
        messages=[{"role": "user", "content": "Publica 'hola' con la herramienta."}],
        tools=[TOOL],
    )
    if not response.choices[0].message.tool_calls:
        raise ValueError("el modelo no usó la herramienta; prueba con otro modelo")


def check_zep():
    key = require("ZEP_API_KEY", Config.ZEP_API_KEY)
    Zep(api_key=key, timeout=30).graph.list_all(page_size=1)


def check_boost():
    if require("LLM_BOOST_API_KEY", os.environ.get("LLM_BOOST_API_KEY")):
        require("LLM_BOOST_BASE_URL", os.environ.get("LLM_BOOST_BASE_URL"))
        require("LLM_BOOST_MODEL_NAME", os.environ.get("LLM_BOOST_MODEL_NAME"))


def describe(error):
    """Resume el error sin su texto original, que puede incluir parte de la clave."""
    if isinstance(error, json.JSONDecodeError):
        return "el modelo no respondió con JSON válido; prueba con otro modelo"
    if isinstance(error, ValueError):
        return str(error)
    status = getattr(error, "status_code", None)
    hints = {
        400: "el modelo o la URL no aceptan esta solicitud; revisa LLM_MODEL_NAME",
        401: "clave rechazada; cópiala de nuevo, sin espacios",
        403: "la clave no tiene permiso para esto",
        404: "no se encontró el modelo o la URL; revisa LLM_MODEL_NAME y LLM_BASE_URL",
        429: "sin saldo o límite alcanzado; revisa la facturación de tu cuenta",
    }
    detail = f"{type(error).__name__}, código {status}" if status else type(error).__name__
    return f"{hints.get(status, 'no se pudo conectar o el servicio falló')} ({detail})"


def main():
    if not os.path.exists(project_root_env):
        print("✗ No existe el archivo .env en la carpeta principal de MiroFish")
        return 1

    print(f"Modelo: {Config.LLM_MODEL_NAME} en {Config.LLM_BASE_URL}")
    checks = [
        ("Modelo: respuesta JSON", check_json),
        ("Modelo: uso de herramientas", check_tools),
        ("Zep Cloud", check_zep),
    ]
    if os.environ.get("LLM_BOOST_API_KEY"):
        checks.append(("Segundo modelo: valores completos", check_boost))

    failed = False
    for label, check in checks:
        try:
            check()
            print(f"✓ {label}")
        except Exception as error:
            failed = True
            print(f"✗ {label}: {describe(error)}")
    print("Hay algo por corregir." if failed else "Todo listo para iniciar MiroFish.")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
