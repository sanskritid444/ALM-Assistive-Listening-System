# /ws/session event contract (v1)

One JSON message per frame. Browsers connect from an allowed origin (`ALM_ALLOWED_ORIGINS`); other origins are closed with code 1008.

## Client -> server
| type | fields | reply |
|---|---|---|
| `hello` | `client`, `version` | `hello_ack` |
| `ping` | none | `pong` |
Audio chunks and camera frames are added in Phase 7. Anything else gets an `error` event and the socket stays open.

## Server -> client
| type | fields |
|---|---|
| `ready` | `session_id`, `server_time` (ISO), `capabilities` {sign_predict, text_to_sign, audio, sound, tts}: **true only when it really works** |
| `pong`, `hello_ack` | `server_time` (pong) |
| `transcript` | `id`, `time`, `speaker`, `text`, `confidence` 0-1 |
| `sound` | `id`, `time`, `category`, `severity` info/warning/critical, `confidence` 0-1 |
| `sign` | `model`, `label`, `confidence` 0-1, `timestamp`, `uncertain` (true when label is "uncertain", below 60%) |
| `error` | `code`, `message` (codes so far: `bad_json`, `unknown_type`) |

`transcript`, `sound` and `sign` match what the frontend's mock services already emit, so switching from mock to real changes no UI code.
Rules: never present an `uncertain` sign or a low-confidence sound as confirmed; `confidence` is passed through unrounded by the UI logic.
