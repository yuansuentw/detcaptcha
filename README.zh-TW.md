# detcaptcha

[English](README.md) | 繁體中文

輕量、跨平台、具決定性的合成文字驗證碼產生器，以純 Python、NumPy 與 Pillow 撰寫。

`detcaptcha` 可作為經典 ASP.NET（WebForms）圖形驗證碼產生流程（逐字透視變形、橢圓背景雜點與 Cardinal Spline 干擾線）的跨平台替代方案，可直接於 Linux、macOS 與 Windows 上執行，無需依賴 Windows 限定的 GDI+ 或 `System.Drawing`。

## 範例

以下範例圖以開源字型 Liberation Sans Bold（SIL OFL 1.1）產生：

| 範例圖 | 風格 | 指令 |
|---|---|---|
| ![default](docs/examples/default.jpg) | 預設（深灰底白字、1 條線） | `detcaptcha --out default.jpg --text A7K3P --seed 2026` |
| ![light_bg](docs/examples/light_bg.jpg) | 淺底深字 | `detcaptcha --out light_bg.jpg --text H4N9E --seed 2027 --bg 248 --fg 30 --noise-calls 300` |
| ![heavy_noise](docs/examples/heavy_noise.jpg) | 較強變形與 2 條干擾線 | `detcaptcha --out heavy_noise.jpg --text Q8R2X --seed 2028 --warp-x 4.5 --warp-y 4.5 --noise-calls 600 --line-count 2` |
| ![clean](docs/examples/clean.png) | 無雜點／無干擾線 PNG | `detcaptcha --out clean.png --text C6T4V --seed 2029 --noise-calls 0 --line-count 0` |

## 特色

- **結果具決定性**：相同種子在不同執行次與不同程序數（`--workers`）下，產生逐位元一致的圖片與標註。
- **自備字型（BYOF）**：套件本身不包含任何字型檔，可直接指定本機任意 `.ttf`／`.otf` 字型，或使用預先解析的 JSON 形狀暫存檔。
- **即用訓練輸出**：支援輸出單張圖片（`.jpg`／`.png`），或完整資料集（含 COCO JSON、YOLO `.txt` 標註、逐字 PNG 遮罩與 SHA-256 清單）。

## 安裝

```bash
pip install -e .            # 基本執行環境（numpy、Pillow）
pip install -e '.[fonts]'   # 額外安裝 fonttools，可直接讀取 .ttf／.otf 字型檔
```

## 快速開始

### 1. 命令列使用（`detcaptcha`）

未指定 `--source` 時，程式會自動搜尋**目前工作目錄**：優先找尋現成的形狀暫存檔（`font-bank.json` 或其他合法的 `*.json` 暫存檔），找不到再自動讀取目錄中的 `*.ttf`／`.otf` 字型檔。

> **推薦字型**：一般網站常使用 **Microsoft Sans Serif**。其他推薦字型包含：Arial、Arial Black、Comic Sans MS、Courier New、Estrangelo Edessa、Franklin Gothic Medium、Georgia、Lucida Console、Lucida Sans Unicode、Mangal、Palatino Linotype、Sylfaen、Tahoma、Times New Roman、Trebuchet MS、Verdana。

```bash
# 產生單張範例圖（自動搜尋工作目錄中的字型或 font-bank.json）
detcaptcha --out sample.jpg --text ABC27

# 直接批次產生 100 張圖片（預設流水號：000001.jpg .. 000100.jpg）
detcaptcha --out ./batch --count 100

# 批次產生並指定檔名前後綴（cap_000001_v1.jpg ..）
detcaptcha --out ./batch --count 50 --prefix cap_ --suffix _v1

# 指定字型檔、儲存形狀暫存檔，並產生完整 COCO／YOLO 資料集
detcaptcha --source /path/to/YourFont.ttf --save-bank font-bank.json \
  --out ./dataset --dataset --count 1000 --seed 2026 --workers 4
```

亦可使用 `python -m detcaptcha ...` 執行，或單獨將字型解析匯出成暫存檔：

```bash
detcaptcha-build-font /path/to/YourFont.ttf --out font-bank.json
```

### 2. 常用參數說明

| 參數 | 預設值 | 說明 |
|---|---|---|
| `-s`, `--source`（別名 `--font`, `--bank`） | 自動搜尋工作目錄 | 指定 `.ttf`／`.otf` 字型檔或 `.json` 形狀暫存檔 |
| `--save-bank` | 無 | 來源為 `.ttf`／`.otf` 時，同步儲存解析後的 JSON 形狀暫存檔 |
| `-o`, `--out` | `./generated` | 輸出路徑：給目錄為批次圖片（加 `--dataset` 則輸出完整資料集），給 `.jpg`／`.png` 為單張圖 |
| `-n`, `--count` | `16` | 批次／資料集模式產生的張數 |
| `--prefix` / `--suffix` | `""` / `""` | 批次模式檔名前綴與後綴（格式：`{prefix}{000001}{suffix}.{ext}`） |
| `--dataset` | 關閉 | 改輸出完整 COCO／YOLO／遮罩資料集結構 |
| `--seed` | 隨機 | 決定性亂數種子（不指定時每次執行隨機生成） |
| `--workers` | `1` | 資料集模式的工作程序數（`1..4`） |
| `--text` | 隨機 | 強制指定文字內容（僅單張圖模式有效） |
| `--width` / `--height` | `200` / `60` | 圖片寬度與高度（像素） |
| `--text-length` | `5` | 每張圖片的字元數 |
| `--bg` / `--fg` | `76` / `255` | 背景與前景灰階值（`0..255`） |
| `--warp-x` / `--warp-y` | `6.0` / `6.0` | 水平與垂直透視變形除數（數值越大變形越小） |
| `--noise-calls` / `--noise-size-max` | `400` / `5` | 雜點繪製次數與最大尺寸上限 |
| `--line-count` / `--line-points` | `1` / `4` | 干擾曲線條數與每條線的控制點數 |
| `--line-tension` / `--line-width` | `1.75` / `1.92` | 干擾曲線張力與線寬（像素） |
| `--jpeg-quality` | `75` | JPEG 壓縮品質（設為 `0` 則停用 JPEG 改存 PNG） |
| `--no-masks` | 關閉 | 資料集模式略過逐字 PNG 遮罩 |
| `--config` | 無 | 以 JSON 字串或檔案批次覆寫參數 |

### 3. Python API

```python
from detcaptcha import build_dataset, generate, generate_batch, generate_text, load_font_bank

# 使用預設 27 字元集隨機產生驗證碼文字
text = generate_text()  # 例如 "K7P2E"

# 產生單張圖片
bank, bank_sha = load_font_bank("font-bank.json")
gray, chars, params = generate(bank, index=0, seed=2026, forced_text=text)

# 批次產生流水號圖片（支援前後綴）
generate_batch("./batch", bank, count=50, prefix="cap_", suffix="_v1")

# 產生含 COCO／YOLO 標註的資料集
build_dataset("./dataset", "font-bank.json", count=100, seed=2026, workers=4)
```

## 授權

採 MIT License，詳見 [LICENSE](LICENSE)。
使用本工具時，請自行確認所提供字型檔的合法使用授權。
