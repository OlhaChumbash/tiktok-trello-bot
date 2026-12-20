import asyncio
import json
import logging
import os
import re
import tempfile
import time
from pathlib import Path

import requests
import yt_dlp
from aiogram import Bot, Dispatcher, F
from aiogram.types import Message
from aiohttp import web
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"].strip()
TRELLO_API_KEY = os.environ["TRELLO_API_KEY"].strip()
TRELLO_TOKEN = os.environ["TRELLO_TOKEN"].strip()
TRELLO_BOARD_ID = os.environ["TRELLO_BOARD_ID"].strip()
TRELLO_FALLBACK_LIST_ID = os.environ.get("TRELLO_FALLBACK_LIST_ID", "").strip()
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()
GEMINI_MODEL = (
    os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    .strip()
    .strip("\"'")
    .removeprefix("models/")
)
TIKTOK_URL_RE = re.compile(r"https?://(?:www\.|vm\.|vt\.|m\.)?tiktok\.com/\S+")

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
dp = Dispatcher()


def get_trello_lists() -> list[dict]:
    """Повертає відкриті колонки дошки Trello."""
    resp = requests.get(
        f"https://api.trello.com/1/boards/{TRELLO_BOARD_ID}/lists",
        params={
            "key": TRELLO_API_KEY,
            "token": TRELLO_TOKEN,
            "filter": "open",
        },
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()


def download_tiktok_media(url: str, workdir: Path) -> tuple[str, Path | None]:
    """Завантажує відео та повертає (метадані, шлях до відеофайлу)."""
    out_template = str(workdir / "video.%(ext)s")
    ydl_opts = {
        "outtmpl": out_template,
        "format": "mp4/best",
        "quiet": True,
        "no_warnings": True,
    }
    info_text_parts = []
    video_path: Path | None = None

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info:
            for field in ("title", "description", "uploader"):
                val = info.get(field)
                if val:
                    info_text_parts.append(f"{field}: {val}")
            prepared = Path(ydl.prepare_filename(info))
            if prepared.exists():
                video_path = prepared
            else:
                matches = list(workdir.glob("video.*"))
                if matches:
                    video_path = matches[0]

    return "\n".join(info_text_parts), video_path


def extract_recipe_with_gemini(
    url: str,
    meta_text: str,
    video_path: Path | None,
    lists: list[dict],
) -> dict:
    """Витягує рецепт і обирає відповідну колонку Trello."""
    lists_formatted = "\n".join(
        f'- id: "{lst["id"]}", name: "{lst["name"]}"' for lst in lists
    )

    prompt = (
        "Ти — кулінарний асистент. Витягни рецепт із матеріалів відео TikTok "
        "та обери найбільш підхожу колонку Trello зі списку.\n"
        "Поверни ЛИШЕ валідний JSON без markdown-обгорток за схемою:\n"
        '{"is_recipe": true, "title": "string", "ingredients": ["string"], '
        '"steps": ["string"], "tags": ["string"], "list_id": "string|null"}\n'
        'Якщо це не рецепт, поверни {"is_recipe": false}.\n\n'
        f"Доступні колонки Trello:\n{lists_formatted}\n\n"
        f"Посилання: {url}\n"
        f"Метадані:\n{meta_text}"
    )

    contents: list = [prompt]
    uploaded_file = None

    try:
        if video_path and video_path.exists():
            uploaded_file = gemini_client.files.upload(file=str(video_path))
            while uploaded_file.state.name == "PROCESSING":
                time.sleep(2)
                uploaded_file = gemini_client.files.get(name=uploaded_file.name)
            if uploaded_file.state.name == "ACTIVE":
                contents.append(uploaded_file)

        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )
        raw = (response.text or "").strip()
        return json.loads(raw)
    finally:
        if uploaded_file:
            try:
                gemini_client.files.delete(name=uploaded_file.name)
            except Exception:
                pass


def create_trello_recipe_card(
    recipe: dict,
    source_url: str,
    lists: list[dict],
) -> tuple[str, str]:
    """Створює картку в потрібній колонці Trello та чекліст інгредієнтів."""
    valid_lists = {lst["id"]: lst["name"] for lst in lists}
    chosen_list_id = recipe.get("list_id")
    if chosen_list_id not in valid_lists:
        if TRELLO_FALLBACK_LIST_ID in valid_lists:
            chosen_list_id = TRELLO_FALLBACK_LIST_ID
        elif lists:
            chosen_list_id = lists[0]["id"]
        else:
            raise RuntimeError("На дошці Trello не знайдено жодної відкритої колонки.")

    tags = recipe.get("tags") or []
    steps = recipe.get("steps") or []
    ingredients = recipe.get("ingredients") or []

    desc_lines = []
    if tags:
        desc_lines.append("Теги: " + ", ".join(f"#{t.lstrip('#')}" for t in tags))
        desc_lines.append("")
    desc_lines.append("### Приготування")
    for i, step in enumerate(steps, start=1):
        desc_lines.append(f"{i}. {step}")
    desc_lines.append("")
    desc_lines.append(f"Джерело: {source_url}")

    card_resp = requests.post(
        "https://api.trello.com/1/cards",
        params={
            "key": TRELLO_API_KEY,
            "token": TRELLO_TOKEN,
            "idList": chosen_list_id,
            "name": recipe.get("title") or "Рецепт з TikTok",
            "desc": "\n".join(desc_lines),
        },
        timeout=20,
    )
    card_resp.raise_for_status()
    card = card_resp.json()
    card_id = card["id"]

    if ingredients:
        cl_resp = requests.post(
            f"https://api.trello.com/1/cards/{card_id}/checklists",
            params={
                "key": TRELLO_API_KEY,
                "token": TRELLO_TOKEN,
                "name": "Інгредієнти",
            },
            timeout=20,
        )
        cl_resp.raise_for_status()
        checklist_id = cl_resp.json()["id"]

        for item in ingredients:
            requests.post(
                f"https://api.trello.com/1/checklists/{checklist_id}/checkItems",
                params={
                    "key": TRELLO_API_KEY,
                    "token": TRELLO_TOKEN,
                    "name": str(item)[:200],
                },
                timeout=20,
            ).raise_for_status()

    return card["url"], valid_lists[chosen_list_id]


@dp.message(F.text)
async def handle_message(message: Message) -> None:
    match = TIKTOK_URL_RE.search(message.text or "")
    if not match:
        await message.answer("Надішліть посилання на відео в TikTok з рецептом.")
        return

    url = match.group(0)
    status = await message.answer("Завантажую відео та розбираю рецепт...")

    try:
        lists = await asyncio.to_thread(get_trello_lists)
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            meta_text, video_path = await asyncio.to_thread(
                download_tiktok_media, url, workdir
            )
            recipe = await asyncio.to_thread(
                extract_recipe_with_gemini, url, meta_text, video_path, lists
            )

        if not recipe.get("is_recipe"):
            await status.edit_text("Схоже, це відео не містить рецепта.")
            return

        card_url, list_name = await asyncio.to_thread(
            create_trello_recipe_card, recipe, url, lists
        )
        await status.edit_text(
            f"Готово! Картку додано до колонки «{list_name}»: {card_url}"
        )
    except Exception as exc:
        await status.edit_text(f"Не вдалося обробити відео: {exc}")


async def start_health_server() -> web.AppRunner:
    """Легкий HTTP-сервер для health-check на Render."""
    app = web.Application()
    app.router.add_get("/", lambda request: web.Response(text="ok"))
    app.router.add_get("/health", lambda request: web.Response(text="ok"))

    runner = web.AppRunner(app)
    await runner.setup()
    port = int(os.getenv("PORT", "10000"))
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    return runner


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    runner = await start_health_server()
    bot = Bot(token=TELEGRAM_BOT_TOKEN)
    try:
        await dp.start_polling(bot)
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())