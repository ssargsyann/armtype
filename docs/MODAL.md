# Run ArmType on Modal

Install the CLI with `uv tool install modal==1.6.4` and run `modal setup`. Copy `.env.example` to `.env` in the source root. Load it with `uv run --no-project --env-file .env` before a Modal command. The Windows launcher in `scripts/modal.ps1` loads it automatically when it exists. Shell variables take precedence over values in the file.

| Variable | Use |
| --- | --- |
| `MODAL_PROFILE` | Optional name of a configured Modal profile. The active profile is used by default. |
| `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | Optional noninteractive credentials. Omit the entries when using a signed-in profile. |
| `ARMTYPE_MODAL_APP` | App name. Defaults to `armtype`. An existing deployment should keep its current name. |
| `ARMTYPE_MODAL_VOLUME` | Volume mounted at `/workspace`. Defaults to `armtype-storage`. Set it to the existing Volume when reusing an installation. |
| `ARMTYPE_ASR_BACKEND` | `fastconformer` (default) or `faster-whisper` (GPU). |
| `ARMTYPE_EPHEMERAL_DB` | Set to `1` for a preview with disposable test accounts and corrections. |
| `ARMTYPE_ENABLE_ADMIN`, `ARMTYPE_ADMIN_SECRET_NAME` | To expose the owner-only database summary, set the first variable to `1` and the second to a Modal Secret's name. That Secret supplies `ARMTYPE_ADMIN_USER_ID`, the owner's existing numeric account ID. |

Modal authentication can stay in the CLI profile. For unattended use, keep tokens in a private `.env` or a CI secret store. Set the owner ID using [Modal Secrets](https://modal.com/docs/guide/secrets). The regular editor works without an admin account.

## Checkpoint layout

Point the launcher at a Volume containing a compatible fine-tuned ByT5 checkpoint. Place the Hugging Face tokenizer and model artifacts, including `model.safetensors` and `armtype_config.json`, in a single named subdirectory under `/workspace/models/armtype-byt5/`. The ArmType config supplies the training prefix (for example `{"prefix":"armtype: "}`).

Place `latest.json` under `/workspace/models/armtype-byt5/` with the following structure, using your checkpoint directory name.

```json
{"checkpoint":"/workspace/models/armtype-byt5/my-checkpoint"}
```

Authorized operators can create or populate their own Volume through the [Modal Volume CLI](https://modal.com/docs/guide/volumes). `PublishPilot -Checkpoint <name>` sets the pointer for an existing training run with a saved evaluation report. Project-specific training configurations may reference earlier checkpoints or existing dataset splits, as described in [training notes](TRAINING.md).

## Preview and deploy

Use `ARMTYPE_EPHEMERAL_DB=1` and leave admin access disabled for preview tests. With ephemeral storage, a container restart clears its test accounts and corrections.

```sh
uv run --no-project --env-file .env modal serve infra/modal_app.py::app
```

For a persistent deployment, clear the ephemeral flag and use the intended app and Volume names. Recreate the deployment so that a single web container writes the SQLite snapshot at `/workspace/web/armtype.sqlite3`.

```sh
uv run --no-project --env-file .env modal deploy --strategy recreate infra/modal_app.py::app
```

Users' passwords are stored as salted scrypt hashes. Sessions and personal corrections live in the same Volume as the database. Audio is processed in memory and the editor returns the transcript. Guest conversion does not require an account.
