# Company PC var app kasa chalvaycha (Ubuntu + VS Code)

Demo video: [docs/demo.mp4](docs/demo.mp4) (banavtya sample images var)

## 1. Ekdach karaycha

1. Company PC var software takaychi permission ghe.
2. Python bagh. **3.11 kiwa 3.12** lagel:

   ```bash
   python3 --version
   ```

3. Repo download kar ani VS Code madhe ughad. Kuldip8975 cha GitHub login lagel:

   ```bash
   cd ~
   git clone https://github.com/Kuldip8975/ocr_signs.git RoadSign-OCR
   code RoadSign-OCR
   ```

   `git` nasel tar GitHub var **Code > Download ZIP** kar, extract kar, ani VS Code
   madhe **File > Open Folder** ne ughad.

## 2. Terminal 1: Backend

VS Code madhe **Terminal > New Terminal**:

```bash
bash scripts/start_app.sh
```

- Pahilya veles internet lagel ani install la vel lagel.
- `sorted` folder dusrikade asel tar path de:

  ```bash
  bash scripts/start_app.sh "/path/to/sorted"
  ```

- Browser ughadla ki app chalu jhala: http://127.0.0.1:8000/#/signs

## 3. Terminal 2: Frontend (optional)

Frontend cha code badlaycha asel tarach lagto. Node.js 22.22.2+ kiwa 24.15+ lagel.
**+** dabun dusra terminal ughad:

```bash
cd frontend
npm install
npm run dev
```

Mag ughad: http://localhost:5173/#/signs

Node.js nasel tar hi step sod. Terminal 1 cha link purn app dakhavto.

## 4. Ek ek folder check kar

1. **Sign classes** page var 42 classes ani images cha total barobar ahe ka bagh.
2. Class var click kar. Tya folder chya saglya images distil. Upload karaychi garaj nahi.
3. **Read this class now** dab. To folder aadhi vachla jail.
4. **Show > Text found** nivad. Image var click kelyavar text bhovti boxes distil.
5. Images baghun **Final decision** madhe OCR kiwa No OCR nivad.
6. **Back to classes** dabun pudhcha folder ghe.

Saglya images vachaychya asel tar main page var **Read all images** dab.

## 5. Manager la final list

**OCR classes** button dakhav, mag **Class list (CSV)** download kar.

## 6. Band kar ani parat chalu kar

App madhe **Stop** dab, mag terminal madhe `Ctrl+C`. Parat chalu karayla Terminal 1 chi
command chalav ani **Continue reading** dab. Aadhiche results rahtat.

## Adchan aali tar

| Message | Kay karaycha |
| --- | --- |
| `Dataset folder not found` | Barobar path de: `bash scripts/start_app.sh "/path/to/sorted"` |
| `Python 3.11 or 3.12 is needed` | IT la Python 3.11 kiwa 3.12 install karayla sang |
| `Install the python3...-venv package` | IT la te package install karayla sang |
| `address already in use` | `PORT=8050 bash scripts/start_app.sh` |

## Mahatvacha

- Company chya images, results, kiwa CSV **GitHub var upload karu nakos**.
- Suggestions chuku shaktat. Blurry images swatah bagh.
