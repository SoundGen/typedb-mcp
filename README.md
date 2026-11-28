[![TypeDB MCP on mcprush](https://mcprush.com/badge/typedb-mcp/score.svg)](https://mcprush.com/to/typedb-mcp?ref=badge)

# TypeDB MCP Server

An MCP (Model Context Protocol) server that enables AI assistants to interact with [TypeDB](https://typedb.com) databases. This allows LLMs to execute TypeQL queries, manage databases, and manage users through natural language.

Available on Docker Hub: https://hub.docker.com/repository/docker/typedb/typedb-mcp

## Features

- **Query Execution**: Run TypeQL read, write, and schema queries
- **Database Management**: List, create, and delete databases
- **User Management**: List, create, and delete users

## Running the Server

```bash
docker run -p 8001:8001 typedb/typedb-mcp:<version> \
  --typedb-address <address> \
  --typedb-username <username> \
  --typedb-password <password>
```

If you're running TypeDB server on `localhost`:
- replace `<address>` with `http://host.docker.internal:8000` instead of `http://localhost:8000`
- on Linux, add `--add-host=host.docker.internal:host-gateway`

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--typedb-address` | required | TypeDB HTTP address, e.g. `http://localhost:8000` |
| `--typedb-username` | `admin` | TypeDB user |
| `--typedb-password` | env `TYPEDB_PASSWORD`, else `password` | TypeDB password; prefer the environment variable so the password stays out of the process list |
| `--host` | `127.0.0.1` | Interface to bind. The Docker image passes `--host 0.0.0.0` (needed inside a container), so container use is unchanged; publish the port on the host loopback, see below |
| `--port` | `8001` | MCP server port |
| `--read-only` | off | Register only `query`, `database_list` and `database_schema`; `query` accepts only `transaction_type` `read`. Write, schema and user tools are not available |
| `--no-token-reuse` | off | Sign in on every request instead of reusing one token |
| search options | off | See [Semantic search](#semantic-search) |

The server reuses one TypeDB token. TypeDB invalidates tokens when it restarts, so on an HTTP 401 the server signs in once more and retries the request once. Use `--no-token-reuse` to sign in per request instead.

Read-only server on the loopback interface of the Docker host:

```bash
docker run -p 127.0.0.1:8001:8001 -e TYPEDB_PASSWORD=<password> typedb/typedb-mcp:<version> \
  --typedb-address http://host.docker.internal:8000 \
  --read-only
```

The MCP routes are not protected by authentication, so keep the published port on `127.0.0.1` unless something else guards it.

## Semantic search

With `--embedding-provider` the server adds a read-only search: the `semantic_search` MCP tool and `POST /v1/retrieve`. The caller sends free text; the server embeds it, binds the vector to `$q` in a query template and returns the template's result documents. Caller text is never put into a query.

| Option | Meaning |
| --- | --- |
| `--queries-dir` | Directory with the query templates (see below) |
| `--database` | Database that search may use; repeat for several |
| `--embedding-provider` | `openai`; the key comes from the environment variable `OPENAI_API_KEY` |
| `--embedding-model` | Model name; must equal the marker in every database |
| `--embedding-dimensions` | Vector length (1-65535); must equal the marker and the schema |
| `--client-cosine` | Fallback: rank in the server instead of TypeDB's vector index, see below |

### Queries directory

- `<name>.tql`: one search template per file; `<name>` matches `[a-z0-9][a-z0-9_-]{0,63}`. It declares `given $q: vector(<dimension>, "float32");` exactly once, uses a threshold written as a literal below 1.0 in `cosine_similarity_search(<attribute>, $q, <threshold>)`, sorts `$s desc` and then by an id ascending, uses `limit @K@;` and ends with `fetch`. `@K@` is the only placeholder and is replaced by the checked integer `k`.
- `embedding_info.tql`: returns exactly one `{model, dimension}` row, read from a marker entity. Example schema:

```tql
define
  attribute embedding-model, value string;
  attribute embedding-dimension, value integer;
  entity embedding-config, owns embedding-model @card(1..1), owns embedding-dimension @card(1..1);
```

```tql
match $c isa embedding-config, has embedding-model $m, has embedding-dimension $d;
fetch { "model": $m, "dimension": $d };
```

- `<name>.candidates.tql`: only read with `--client-cosine`, see below.

The server refuses to start (exit 1) when `OPENAI_API_KEY` is missing, a database has no marker row or not exactly one, the marker model or dimension differs from the options, the database's type schema declares no `vector(<dimension>, "float32")`, or a template does not declare that vector length.

### HTTP contract

`POST /v1/retrieve` with `{"database": "...", "template": "...", "text": "...", "k": 5}`; `k` is optional (default 5, integer 1-50), `text` is 1-8000 characters. Unknown keys are rejected. Answer 200:

```json
{"template": "nearest", "model": "example-model", "dimension": 16, "results": [{"id": "ITEM-0007", "label": "item 7", "score": 0.93}]}
```

Invalid input answers 400 `{"error": "..."}`; failures of the embedding provider or TypeDB answer 502 `{"error": "..."}`; any other failure answers 500 `{"error": "internal error"}`. Error texts never contain the input or secrets. `GET /health` answers 200 `{"status": "ok"}` without touching TypeDB. The tool returns the same object as the route.

Custom routes are not authenticated. Publish the port on `127.0.0.1` only. To keep web pages out, `POST /v1/retrieve` requires `Content-Type: application/json` (else 415, so browsers must send a preflight, which is never answered) and a `Host` header naming `127.0.0.1`, `localhost`, `::1` or the `--host` value (else 403, which blocks DNS rebinding). A client that reaches the server under another name, for example a compose service name, needs `--host` set to that name.

### Client mode (`--client-cosine`)

TypeDB's vector search is an alpha feature. With `--client-cosine` the server computes the cosine in pure Python itself; tool, route, request and answer stay the same. For every `<name>.tql` there must be a `<name>.candidates.tql` that returns all items to rank: match the same filters as the main template plus the embedding attribute, `sort` by id ascending and `fetch` the reserved keys `id` (string; sort and tie-break), `vector` (removed from the result) and any more keys to return. The key `score` is reserved; the server adds it. A candidates template must not contain `@K@` or `$q`. The threshold is read from the main template (it must appear exactly once); the server keeps results with `score >= threshold`, sorts by score descending then id ascending and cuts at `k`.

Candidates are loaded on first use per database and template and kept until the process restarts: **restart the server after the data changed.** A truncated candidate answer fails the request. Start is refused (exit 1) when a candidates template is missing, the threshold cannot be read exactly once, or a candidates template contains `@K@` or `$q`.

## Tests

```bash
uv run pytest                 # unit tests, no TypeDB needed
TYPEDB_IT_URL=http://localhost:8000 TYPEDB_PASSWORD=<password> uv run pytest -m integration
```

Integration tests need a running TypeDB and create throwaway databases.

## Using with Cursor IDE

1. Start the MCP server (see above)

2. Open Cursor Settings → MCP

3. Add the server configuration. Create or edit `.cursor/mcp.json` in your project:

```json
{
  "mcpServers": {
    "typedb": {
      "url": "http://localhost:8001/mcp"
    }
  }
}
```

4. Restart Cursor or refresh MCP connections

5. Start chatting! You can now ask Cursor to:
   - "List all databases"
   - "Create a database called 'mydb'"
   - "Define an entity 'person' with attribute 'name' in database 'mydb'"
   - "Insert a person with name 'Alice'"
   - "Query all persons in the database"

## Building from Source

Use `podman` or `Docker` to create a Docker image and push it to DockerHub:

```bash
podman login docker.io

VERSION=<desired version number>
podman build -t typedb/typedb-mcp:$VERSION .
podman push typedb/typedb-mcp:$VERSION
```
