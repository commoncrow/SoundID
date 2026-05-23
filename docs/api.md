# BirdID API Reference — v0.2.0

**Base URL (local):** `http://localhost:8000`  
**Swagger UI:** `http://localhost:8000/docs`

---

## GET /health

```json
{
  "status": "ok",
  "model_loaded": true,
  "species_count": 80,
  "species_in_db": 80,
  "version": "0.2.0"
}
```

---

## POST /identify

Upload an audio clip; receive top-k species predictions.

| | |
|---|---|
| Content-Type | `multipart/form-data` |
| Field | `file` — audio file (mp3/wav/flac/ogg/m4a, max 50 MB) |

**Query parameters**

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `enrich` | bool | `false` | Return rich response with eBird, Macaulay, behaviour data |
| `lat` | float | — | Decimal latitude for location-aware eBird scoring |
| `lng` | float | — | Decimal longitude |

### Basic response (`enrich=false`)

```json
{
  "predictions": [
    { "species": "Copsychus saularis", "common_name": "Oriental Magpie-Robin",
      "confidence": 0.87, "rank": 1 },
    { "species": "Pycnonotus cafer", "common_name": "Red-vented Bulbul",
      "confidence": 0.06, "rank": 2 }
  ],
  "duration_s": 12.4,
  "segments_processed": 7,
  "inference_ms": 43.2
}
```

### Rich response (`enrich=true&lat=12.97&lng=77.59`)

```json
{
  "predictions": [
    {
      "species": "Copsychus saularis",
      "common_name": "Oriental Magpie-Robin",
      "confidence": 0.87,
      "rank": 1,
      "behaviour": {
        "habitat": ["gardens", "forest_edge", "scrub", "urban"],
        "perch": "mid",
        "diet": "Insects, small invertebrates; forages on ground",
        "breeding_months": [2, 3, 4, 5],
        "iucn_status": "LC",
        "population_trend": "stable",
        "notes": "One of Karnataka's finest songsters..."
      },
      "media": {
        "photo_url": "https://cdn.download.ams.birds.cornell.edu/api/v1/asset/12345/900",
        "photo_credit": "Photographer Name",
        "audio_url": "https://cdn.download.ams.birds.cornell.edu/api/v1/asset/67890",
        "video_url": "https://macaulaylibrary.org/asset/11111",
        "catalog_url": "https://macaulaylibrary.org/species/ormaro1"
      },
      "location": {
        "frequency": 0.82,
        "recent_observations": 47
      }
    }
  ],
  "duration_s": 12.4,
  "segments_processed": 7,
  "inference_ms": 43.2,
  "enrichment_ms": 312.5,
  "location_used": [12.97, 77.59]
}
```

**curl examples**

```bash
# Basic
curl -X POST http://localhost:8000/identify \
  -F "file=@recording.mp3" | jq .

# With enrichment + Bengaluru location
curl -X POST "http://localhost:8000/identify?enrich=true&lat=12.97&lng=77.59" \
  -F "file=@recording.mp3" | jq .
```

---

## WebSocket /stream

Real-time identification from continuous microphone audio.

**Connect:** `ws://localhost:8000/stream`

### Client → Server

| Frame | Content |
|-------|---------|
| **binary** | Raw float32 PCM samples at 48 kHz mono |
| **text** `"ping"` | Keepalive; server replies `"pong"` |
| **text** `"close"` | Graceful shutdown |

The server buffers a 3-second sliding window and runs inference every 1.5 seconds of new audio.

### Server → Client (JSON text frames)

```json
{
  "predictions": [
    { "species": "Pycnonotus cafer", "common_name": "Red-vented Bulbul",
      "confidence": 0.72, "rank": 1 }
  ],
  "timestamp_s": 4.5,
  "buffer_fill_s": 3.0,
  "segments_processed": 2,
  "inference_ms": 38.1
}
```

### JavaScript example

```js
const ws = new WebSocket("ws://localhost:8000/stream");
const ctx = new AudioContext({ sampleRate: 48000 });

ws.onmessage = (e) => {
  const { predictions } = JSON.parse(e.data);
  if (predictions.length) console.log(predictions[0]);
};

navigator.mediaDevices.getUserMedia({ audio: true }).then((stream) => {
  const src = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  proc.onaudioprocess = (ev) => {
    ws.send(ev.inputBuffer.getChannelData(0).buffer);
  };
  src.connect(proc);
  proc.connect(ctx.destination);
});
```

---

## Environment variables (`BIRDID_*`)

| Variable | Default | Description |
|----------|---------|-------------|
| `BIRDID_ONNX_MODEL_PATH` | `models/exported/birdid.onnx` | ONNX model path |
| `BIRDID_SPECIES_LIST_PATH` | `ml/configs/target_species.txt` | Species list |
| `BIRDID_AUDIO_CONFIG_PATH` | `ml/configs/audio.yaml` | Audio config |
| `BIRDID_TOP_K` | `5` | Predictions returned |
| `BIRDID_NOISE_GATE_RMS_DB` | `-50.0` | Silence threshold (dB) |
| `BIRDID_VAD_AGGRESSIVENESS` | `2` | webrtcvad aggressiveness 0–3 |
| `BIRDID_WS_BUFFER_DURATION_S` | `3.0` | Stream ring-buffer size |
| `BIRDID_WS_HOP_DURATION_S` | `1.5` | New audio needed to trigger inference |
| `BIRDID_EBIRD_API_KEY` | *(none)* | eBird API key — enables location scoring |
| `BIRDID_SPECIES_DB_PATH` | `:memory:` | SQLite DB path (`:memory:` = in-process) |
| `BIRDID_ENRICH_TIMEOUT_S` | `3.0` | Max wall-time for enrichment pass |
| `BIRDID_CORS_ORIGINS` | `["*"]` | Allowed CORS origins |

Get a free eBird API key at: https://ebird.org/api/keygen
