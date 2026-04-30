# LocusMind

LocusMind は、社内資料・仕様書・議事録・設計メモなどのローカルテキストを読み込み、その内容に基づいて回答するローカルRAGアプリです。OllamaでローカルLLMを動かすため、基本的には手元のPC内で処理できます。

対象ファイルは現在 `.txt` と `.md` です。

## まず最初にやること

### 1. Pythonをインストールする

Python 3.11 以上をインストールしてください。

インストール時は、Windowsの画面で `Add python.exe to PATH` にチェックを入れてください。

確認:

```powershell
python --version
```

### 2. Ollamaをインストールする

Ollamaをインストールして起動します。

インストール後、PowerShellで以下を実行してください。

```powershell
ollama pull llama3.1
ollama pull nomic-embed-text
ollama list
```

`llama3.1` は回答生成用、`nomic-embed-text` は文書検索用です。

### 3. GitHubからLocusMindを取得する

任意の作業フォルダで以下を実行します。

```powershell
git clone https://github.com/airesearchagl-art/LocusMind.git
cd LocusMind
```

ZIPでダウンロードした場合は、展開した `LocusMind` フォルダをPowerShellで開いてください。

### 4. 初回だけPython環境を作る

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

ここまで終われば、次回以降は基本的に `run.bat` で起動できます。

## アプリの起動

PowerShellまたはエクスプローラーから以下を実行します。

```powershell
.\run.bat
```

起動するとブラウザに LocusMind が表示されます。

手動で起動する場合:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run .\app.py
```

## 文書を読み込ませる手順

1. LocusMindを起動します。
2. 左側サイドバーの `フォルダパス` に、読み込ませたい資料フォルダを入力します。
3. `インデックス構築開始` を押します。
4. 進捗表示が完了するまで待ちます。
5. 画面下の入力欄から質問します。

フォルダパスは、エクスプローラーのアドレスバーからコピーできます。日本語や全角文字を含むフォルダ名でも、内部では `pathlib.Path` で扱います。

## 画面でできること

- `Ollamaモデル`: Ollamaに入っているモデルを切り替えます。
- `Chroma DB 総チャンク数`: 現在読み込まれている文書断片の数です。
- `temperature`: 低いほど安定、高いほど表現に揺らぎが出ます。
- `top_p`: 回答候補の広がりを調整します。
- `検索チャンク数`: 回答時に参照する文書断片の数です。
- `Reset DB`: 読み込んだ文書DBを完全に初期化します。

`Reset DB` は確認ダイアログ付きです。ファイルロック等で削除に失敗した場合は、次回起動時に削除を再試行します。

## 設定を変えたい場合

通常は設定不要です。必要な場合は `.env.example` を参考に、OSの環境変数で以下を設定できます。

| 変数名 | 用途 | 既定値 |
| --- | --- | --- |
| `LOCUSMIND_OLLAMA_BASE_URL` | Ollama APIのURL | `http://localhost:11434` |
| `LOCUSMIND_CHAT_MODEL` | 回答生成モデル | `llama3.1` |
| `LOCUSMIND_EMBEDDING_MODEL` | 検索用Embeddingモデル | `nomic-embed-text` |
| `LOCUSMIND_COLLECTION_NAME` | Chromaのコレクション名 | `locusmind_docs` |
| `LOCUSMIND_DB_DIR` | Chroma DB保存先 | `db/chroma_storage` |
| `LOCUSMIND_STATE_DIR` | LocusMindの状態保存先 | `.locusmind` |

`.env` を使う場合は、各自のPCだけに置いてください。`.gitignore` により `.env`、`db/`、`.venv/` はGitHubへ送られません。

## 建築実務での注意

LocusMindは、読み込んだ文書に書かれている範囲で回答します。法規番号、条文番号、寸法、面積、高さ、単位、図面番号、部材符号などは、必ず根拠スニペットを開いて原文を確認してください。

特に次の情報は、最終判断前に一次資料や正式図書で確認してください。

- 建築基準法、条例、告示、審査機関の指摘事項
- mm、m、inch、ft、㎡、坪などの単位
- BIM/Revit/IFC/CADのバージョン差
- 座標系、内部単位、通り芯、階、部材符号

## run.batを作り直す場合

通常は不要ですが、`run.bat` を再生成したい場合は以下を実行します。

```powershell
python .\scripts\create_run_bat.py
```

## コマンドで直接インデックスを作る場合

アプリ画面ではなくPowerShellから作る場合:

```powershell
python .\scripts\build_index.py "<資料フォルダのパス>"
```

DBは `.\db\chroma_storage` に保存されます。既に登録済みのチャンクはスキップし、未登録分だけ追加します。
