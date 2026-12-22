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
    screenshot_path: Path | None = None,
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

        if screenshot_path and screenshot_path.exists():
            contents.append(
                types.Part.from_bytes(
                    data=screenshot_path.read_bytes(),
                    mime_type="image/jpeg",
                )
            )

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


def set_trello_card_cover(card_id: str, image_path: Path) -> None:
    """Завантажує зображення в картку Trello та робить його обкладинкою."""
    with image_path.open("rb") as f:
        att_resp = requests.post(
            f"https://api.trello.com/1/cards/{card_id}/attachments",
            params={
                "key": TRELLO_API_KEY,
                "token": TRELLO_TOKEN,
            },
            files={"file": (image_path.name, f)},
            timeout=30,
        )
    att_resp.raise_for_status()
    attachment_id = att_resp.json()["id"]

    cover_resp = requests.put(
        f"https://api.trello.com/1/cards/{card_id}",
        params={
            "key": TRELLO_API_KEY,
            "token": TRELLO_TOKEN,
            "idAttachmentCover": attachment_id,
        },
        timeout=20,
    )
    cover_resp.raise_for_status()


def create_trello_recipe_card(
    recipe: dict,
    source_url: str,
    lists: list[dict],
) -> tuple[str, str, str]:
    """Створює картку в потрібній колонці Trello з інгредієнтами в описі."""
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

    if ingredients:
        desc_lines.append("### Інгредієнти")
        desc_lines.append("```text")
        for item in ingredients:
            desc_lines.append(f"- {item}")
        desc_lines.append("```")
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

    return card["url"], valid_lists[chosen_list_id], card["id"]


async def _process_recipe(
    status: Message,
    url: str,
    cover_path: Path | None = None,
) -> None:
    """Спільний пайплайн обробки TikTok-посилання та створення картки Trello."""
    lists = await asyncio.to_thread(get_trello_lists)
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        meta_text, video_path = await asyncio.to_thread(
            download_tiktok_media, url, workdir
        )
        recipe = await asyncio.to_thread(
            extract_recipe_with_gemini,
            url,
            meta_text,
            video_path,
            lists,
            cover_path,
        )

        if not recipe.get("is_recipe"):
            await status.edit_text("Схоже, це відео не містить рецепта.")
            return

        card_url, list_name, card_id = await asyncio.to_thread(
            create_trello_recipe_card, recipe, url, lists
        )
        if cover_path and cover_path.exists():
            await asyncio.to_thread(set_trello_card_cover, card_id, cover_path)

    await status.edit_text(
        f"Готово! Картку додано до колонки «{list_name}»: {card_url}"
    )


@dp.message(F.photo)
async def handle_photo_recipe(message: Message, bot: Bot) -> None:
    """Обробляє скріншот із посиланням на TikTok у підписі."""
    caption = message.caption or ""
    match = TIKTOK_URL_RE.search(caption)
    if not match:
        await message.answer("Додайте посилання на TikTok у підписі до скріншота.")
        return

    url = match.group(0)
    status = await message.answer("Завантажую скріншот і розбираю рецепт...")

    try:
        with tempfile.TemporaryDirectory() as tmp:
            cover_path = Path(tmp) / "cover.jpg"
            await bot.download(message.photo[-1], destination=cover_path)
            await _process_recipe(status, url, cover_path=cover_path)
    except Exception as exc:
        await status.edit_text(f"Не вдалося обробити запит: {exc}")


@dp.message(F.text)
async def handle_text_recipe(message: Message) -> None:
    """Обробляє текстове повідомлення з посиланням на TikTok."""
    match = TIKTOK_URL_RE.search(message.text or "")
    if not match:
        await message.answer("Надішліть посилання на відео в TikTok з рецептом.")
        return

    url = match.group(0)
    status = await message.answer("Завантажую відео та розбираю рецепт...")

    try:
        await _process_recipe(status, url, cover_path=None)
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