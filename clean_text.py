#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import Set

import mwparserfromhell


# --------- ここが前に書いた clean_wikitext() 本体 ---------

def clean_wikitext(wikitext: str) -> str:
    """
    MediaWiki の wikitext から、RAG 用のプレーンテキストを生成する。
    - 不要なテンプレート（Infobox, ナビボックスなど）を削除
    - Wiki記法を strip_code() で除去
    - 空行を整形
    """
    code = mwparserfromhell.parse(wikitext)

    # 落としたいテンプレート名（必要に応じて増やす）
    drop_templates: Set[str] = {
        "Infobox",
        "GiftsByItem",
        "Recipes",
        "History",
        "NavboxAnimals",
    }

    # 不要テンプレートを削除
    for template in list(code.filter_templates()):
        # テンプレ名をプレーンテキスト化して比較
        name = template.name.strip_code().strip()
        if name in drop_templates:
            code.remove(template)

    # Wiki 記法をざっくりプレーンテキストに変換
    text = code.strip_code().strip()

    # 空行・前後のスペースを整える
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]  # 完全な空行を削除
    return "\n".join(lines)


# --------- JSON群 → テキスト群 変換ロジック ---------

def convert_json_dir_to_text(
    input_dir: Path,
    output_dir: Path,
    add_title_heading: bool = True,
) -> None:
    """
    input_dir 配下の *.json を走査し、
    各ファイルの {"title","wikitext"} をきれいなテキストに変換して
    output_dir に *.txt として保存する。
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(input_dir.rglob("*.json"))
    if not json_files:
        print(f"[WARN] JSON ファイルが見つかりませんでした: {input_dir}")
        return

    print(f"[INFO] 対象 JSON ファイル数: {len(json_files)}")

    for idx, json_path in enumerate(json_files, start=1):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[ERROR] JSON 読み込み失敗: {json_path} -> {e}")
            continue

        title = data.get("title")
        wikitext = data.get("wikitext")

        if not wikitext:
            print(f"[WARN] wikitext がありません: {json_path}")
            continue

        # プレーンテキスト化
        body = clean_wikitext(wikitext)

        # タイトルを先頭に付与するかどうか
        if add_title_heading and title:
            text = f"{title}\n{'=' * len(title)}\n\n{body}"
        else:
            text = body

        # 出力ファイル名:
        # 元のファイル名をベースに .txt に変換
        # 例: 00001_おおきなミルク.json -> 00001_おおきなミルク.txt
        out_name = json_path.stem + ".txt"
        out_path = output_dir / out_name

        try:
            out_path.write_text(text, encoding="utf-8")
        except Exception as e:
            print(f"[ERROR] テキスト書き込み失敗: {out_path} -> {e}")
            continue

        print(f"[OK] {idx}/{len(json_files)} -> {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Stardew Valley Wiki の JSON (title + wikitext) をプレーンテキストに変換するスクリプト"
    )
    parser.add_argument(
        "input_dir",
        type=str,
        help="JSON ファイル群が入っているディレクトリ",
    )
    parser.add_argument(
        "output_dir",
        type=str,
        help="テキストファイルを出力するディレクトリ",
    )
    parser.add_argument(
        "--no-title",
        action="store_true",
        help="先頭にタイトル見出しを付けない場合に指定",
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        raise SystemExit(f"[ERROR] input_dir が存在しません: {input_dir}")

    convert_json_dir_to_text(
        input_dir=input_dir,
        output_dir=output_dir,
        add_title_heading=not args.no_title,
    )


if __name__ == "__main__":
    main()
