import requests
import time
import json
from pathlib import Path

API_URL = "https://ja.stardewvalleywiki.com/mediawiki/api.php"

def list_all_pages():
    session = requests.Session()
    params = {
        "action": "query",
        "list": "allpages",
        "aplimit": "max",   # 1回で最大件数
        "format": "json",
    }

    while True:
        resp = session.get(API_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        for page in data["query"]["allpages"]:
            yield page["title"]

        if "continue" not in data:
            break

        # 続きがある場合は apcontinue を付けて再リクエスト
        params["apcontinue"] = data["continue"]["apcontinue"]

        # サーバに優しく：少し待つ
        time.sleep(1.0)

def fetch_page_wikitext(title: str) -> str | None:
    params = {
        "action": "query",
        "prop": "revisions",
        "rvprop": "content",
        "rvslots": "main",
        "titles": title,
        "format": "json",
    }
    resp = requests.get(API_URL, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    pages = data.get("query", {}).get("pages", {})
    for pageid, page in pages.items():
        revs = page.get("revisions")
        if not revs:
            return None
        # MediaWiki 1.32+ は slots を使う
        slots = revs[0].get("slots", {})
        main = slots.get("main", {})
        return main.get("*")

    return None

def dump_all_pages(out_dir: str = "stardew_dump"):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for i, title in enumerate(list_all_pages(), start=1):
        wikitext = fetch_page_wikitext(title)
        if not wikitext:
            continue

        doc = {
            "title": title,
            "wikitext": wikitext,
        }

        # ファイル名に使えない文字を簡易置換
        safe_name = title.replace("/", "_").replace(" ", "_")
        (out_path / f"{i:05d}_{safe_name}.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print(f"[{i}] saved:", title)
        time.sleep(0.5)  # さらに優しく

if __name__ == "__main__":
    dump_all_pages()
