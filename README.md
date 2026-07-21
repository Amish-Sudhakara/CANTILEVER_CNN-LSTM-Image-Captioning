---
title: CNN LSTM Image Captioning
emoji: 🖼️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# CNN–LSTM Image Captioning

A complete internship project that trains, evaluates, and deploys a classic neural image-captioning pipeline on Flickr8k. A frozen InceptionV3 encoder extracts visual features; an LSTM decoder generates a caption from the exact saved 5,000-token vocabulary. The Flask interface exposes raw greedy, constrained greedy, and beam-search decoding without retraining or downloading weights at runtime.

> **Live demo:** add the deployed Hugging Face Space URL here.

This is a learning-focused benchmark implementation, not a claim of state-of-the-art captioning or general visual intelligence.

## Architecture

```mermaid
flowchart LR
    A["JPEG, PNG, or WEBP"] --> B["Secure Pillow validation"]
    B --> C["RGB resize to 299 × 299"]
    C --> D["Frozen InceptionV3"]
    D --> E["2,048-D image feature"]
    E --> F["Embedding + 256-unit LSTM"]
    G["Saved 5,000-token vocabulary"] --> F
    F --> H{"Decoder"}
    H --> I["Raw greedy"]
    H --> J["Constrained greedy"]
    H --> K["Beam search · width 3"]
    K --> L["Displayed caption"]
```

The saved encoder accepts float RGB pixels in `[0, 255]`. Its own `Rescaling(1/127.5, offset=-1)` layer performs the InceptionV3 preprocessing, so the application intentionally does not preprocess the values a second time.

## Internship task

The work covers the full image-captioning lifecycle in four reproducible Kaggle notebooks:

1. clean captions, verify images, build image-level splits, and save the vocabulary;
2. construct a frozen ImageNet InceptionV3 encoder and extract features;
3. train baseline and horizontal-flip-augmented LSTM decoders;
4. select the model on validation data, compare decoding methods on test data, and export immutable deployment artifacts.

The local software phase adds integrity verification, production inference, secure upload handling, a responsive Flask interface, automated tests, and a one-worker Docker deployment.

## Dataset and preprocessing

[Flickr8k](https://forms.illinois.edu/sec/1713398) contains roughly 8,000 photographs with five human captions per image. The notebooks normalize caption text, add `startseq` and `endseq`, cap the vocabulary at 5,000 entries, and pad sequences to a maximum length of 39.

The fallback split is deterministic (`seed=42`) and performed by unique image: 80% training, 10% validation, and 10% test. For the 8,091 usable images this produces 6,472 training, 809 validation, and 810 test images. Splitting by image prevents captions for one photograph from appearing in more than one partition.

Images are decoded as RGB and resized to 299 × 299. The selected training experiment adds horizontally flipped features only where direction-sensitive caption language does not make a flip semantically unsafe.

## Model

### InceptionV3 encoder

- ImageNet weights, `include_top=False`, global average pooling
- frozen during decoder training
- output dimension: 2,048
- preprocessing embedded inside the exported `.keras` model

### LSTM caption decoder

- token embedding: 256 dimensions
- LSTM hidden units: 256
- sequence input length: 38; maximum full caption length: 39
- image projection dropout: 0.2
- embedding dropout: 0.2
- decoder dropout: 0.3
- Adam initial learning rate: 0.001
- global batch size: 64
- maximum epochs: 30, early-stopping patience: 5
- gradient clipping norm: 1.0

Training uses teacher forcing: the decoder receives the known prefix while learning to predict the next token. Padding positions carry zero sample weight, giving a masked cross-entropy loss and masked token accuracy. The selected checkpoint is the horizontal-flip-augmented experiment, chosen by validation BLEU-4.

## Evaluation

BLEU is computed at corpus level against all available reference captions. Model selection uses validation BLEU-4; decoding selection then compares full-test BLEU scores, with repetition as a later tie-breaker. The final test set contains **810 images**.

| Decoder | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | Immediate repeats | Repeated trigrams |
|---|---:|---:|---:|---:|---:|---:|
| Raw greedy | 0.5477 | 0.3672 | 0.2360 | 0.1518 | 0.0037 | 0.0519 |
| Constrained greedy | 0.5540 | 0.3719 | 0.2397 | 0.1546 | 0 | 0 |
| **Beam search (width 3)** | **0.5767** | **0.3958** | **0.2653** | **0.1780** | **0** | **0** |

Beam search uses a candidate pool of 12, width 3, minimum output length of three words, and the saved length penalty `((5 + length) / 6)^0.7`. Constrained methods block padding, unknown and repeated-start IDs, premature `endseq`, immediate duplicates, and repeated trigrams.

![Decoding BLEU comparison](static/images/test_decoding_bleu_comparison.png)

### Sample predictions

| Image | Raw greedy | Beam search |
|---|---|---|
| `1745110280_0cbff5e273.jpg` | a brown dog is running through a grassy field | a brown dog is running in a field |
| `1799271536_6e69c8f1dc.jpg` | a dog is jumping into the water | a brown and white dog is jumping into the water |
| `1835511273_790eaae6e6.jpg` | a man in a black hat and a black hat is standing in front of a crowd of people | a man and a woman are standing in front of a crowd |

More examples and the raw comparison tables are in [`reports/`](reports/).

## Flask interface and safety

The application offers drag-and-drop upload, a standard file picker, client preview, three decoding choices, progress feedback, result metadata, and non-JavaScript form submission. `/about` documents the model and `/health` reports artifact availability and load state.

Uploads are kept in memory and never permanently saved. Server-side validation checks the decoded format rather than trusting the extension, verifies and reopens the image, fully decodes it, rejects corrupt or empty inputs, limits requests to 8 MB and decoded images to 20 million pixels, detects Pillow decompression-bomb conditions, and converts valid inputs to RGB. User-facing failures do not expose stack traces.

## Local installation

The artifacts were produced with Python 3.12.13, TensorFlow 2.20.0, and NumPy 2.0.2. Python 3.12 is recommended for the closest match.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open `http://localhost:7860`. Supported environment variables are:

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `7860` | local listen port |
| `MAX_CONTENT_LENGTH` | `8388608` | maximum request bytes |
| `MAX_IMAGE_PIXELS` | `20000000` | decoded pixel limit |
| `FLASK_DEBUG` | `false` | local debugging only |
| `ARTIFACT_DIR` | `./artifacts` | configuration/vocabulary directory |
| `ENCODER_MODEL_PATH` | artifact default | optional encoder override |
| `DECODER_MODEL_PATH` | artifact default | optional decoder override |
| `VERIFY_ARTIFACTS` | `true` | verify SHA-256 before model loading |

Production Linux should use one Gunicorn worker so both TensorFlow models exist only once, with a small thread pool:

```bash
gunicorn --bind 0.0.0.0:7860 --workers 1 --threads 2 --timeout 180 app:app
```

## Docker and Hugging Face Spaces

The image uses Python 3.12 slim, installs `tensorflow-cpu==2.20.0` on Linux, runs as an unprivileged user, and starts one Gunicorn worker.

```bash
docker build -t cnn-lstm-captioning .
docker run --rm -p 7860:7860 cnn-lstm-captioning
```

For a Hugging Face Docker Space, create a Space, select Docker, and push this repository with Git LFS available. The YAML metadata at the top of this README sets port 7860. The model files are loaded from the repository; no network model download occurs at runtime.

## Repository structure

```text
.
├── app.py                       # Flask factory and routes
├── artifacts/                   # hashed deployment bundle and untouched models
├── notebooks/                   # four completed Kaggle notebooks
├── reports/                     # metrics, plots, and qualitative output
├── scripts/                     # integrity and genuine-model smoke checks
├── src/                         # validation, preprocessing, decoding, service
├── static/                      # CSS, JavaScript, and report images
├── templates/                   # accessible Jinja pages
├── tests/                       # unit, route, safety, and integration tests
├── Dockerfile
├── requirements.txt
└── requirements-dev.txt
```

The original 128 MB notebook-output ZIP and temporary extraction directory are intentionally ignored. The `.keras` files are configured for Git LFS and are not modified, re-saved, quantized, or duplicated.

## Testing

```bash
python scripts/verify_artifacts.py
python -m compileall app.py src scripts tests
pytest
python scripts/model_smoke.py --inference
```

The suite covers configuration, exact vocabulary IDs, artifact existence and hashes, JPEG/PNG/WEBP validation, fake and corrupt files, byte and pixel limits, RGB conversion, decoder shape, all decoding methods, special-token cleanup, trigram blocking, Flask routes, prediction behavior, and request-size handling. The integration test launches a fresh Python process, loads both genuine models, checks decoder probabilities, and runs real inference on a generated valid image.

## Limitations

- Flickr8k is small and its captions contain noise, outdated language, and social bias.
- BLEU measures n-gram overlap; it does not fully represent semantic correctness or caption usefulness.
- The fixed vocabulary cannot express unseen words and often prefers common Flickr8k phrasing.
- The CNN–LSTM architecture may miss relationships, counts, fine details, text, and unusual objects.
- CPU beam search is intentionally more expensive than greedy decoding.
- Uploaded images are not retained, so the service provides inference rather than a history or gallery.

## Future improvements

Useful next experiments include attention over spatial features, stronger semantic metrics such as CIDEr and SPICE, bias and error analysis by scene category, vocabulary/subword alternatives, model distillation, and comparison with a modern vision-language transformer. Any successor should retain image-level splits, immutable evaluation artifacts, and the same secure upload boundary.
