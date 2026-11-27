import json

import pytest
import requests

import common
import config
import retrieve
import server

DIM = 4
KEY = "sk-test-secret-key"
INFO = 'match $c isa embedding-config, has embedding-model $m, has embedding-dimension $d;\nfetch { "model": $m, "dimension": $d };\n'
SEARCH = 'given $q: vector(4, "float32");\nmatch let $e, $s in cosine_similarity_search(embedding-4, $q, 0.1);\nsort $s desc;\nlimit @K@;\nfetch { "id": $s };\n'
SCHEMA = 'attribute embedding-4, sub embedding, value vector(4, "float32") @index(hnsw:cosine);'


class Fake:
    """Stands in for Session.request; every URL it does not know fails the test."""

    def __init__(self):
        self.rows = [{"model": "m1", "dimension": DIM}]
        self.schema = SCHEMA
        self.list_status = 200
        self.connect_errors = 0  # connection errors left before /v1/databases answers
        self.always_down = False
        self.list_calls = 0

    def __call__(self, session, method, url, **kwargs):
        if self.always_down:
            raise requests.ConnectionError("down")
        r = requests.Response()
        r.status_code = 200
        path = url.removeprefix("http://typedb.test")
        if path == "/v1/signin":
            body = {"token": "t"}
        elif path == "/v1/databases":
            self.list_calls += 1
            if self.connect_errors:
                self.connect_errors -= 1
                raise requests.ConnectionError("down")
            r.status_code = self.list_status
            body = {"databases": []}
        elif path == "/v1/query":
            assert kwargs["json"]["transactionType"] == "read"
            body = {"answerType": "conceptDocuments", "answers": self.rows, "warning": None}
        elif path == "/v1/databases/db1/type-schema":
            r._content = self.schema.encode()
            return r
        else:
            pytest.fail(f"unexpected request {method} {path}")
        r._content = json.dumps(body).encode()
        return r


@pytest.fixture
def env(monkeypatch, tmp_path):
    fake = Fake()
    monkeypatch.setattr(requests.sessions.Session, "request", lambda s, method, url, **kw: fake(s, method, url, **kw))
    monkeypatch.setattr(retrieve.time, "sleep", lambda s: None)
    monkeypatch.setattr(common, "_token", None)
    for attr, value in (("TYPEDB_URL", "http://typedb.test"), ("TOKEN_REUSE", True), ("QUERIES_DIR", str(tmp_path)),
                        ("DATABASES", ("db1",)), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_MODEL", "m1"),
                        ("EMBEDDING_DIMENSIONS", DIM)):
        monkeypatch.setattr(config, attr, value)
    monkeypatch.setattr(retrieve, "TEMPLATES", {})
    monkeypatch.setattr(retrieve, "INFO_TEMPLATE", "")
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    (tmp_path / "embedding_info.tql").write_text(INFO)
    (tmp_path / "search.tql").write_text(SEARCH)
    fake.dir = tmp_path
    return fake


def refused(capsys, fn, *needles):
    with pytest.raises(SystemExit) as e:
        fn()
    assert e.value.code == 1
    err = capsys.readouterr().err
    assert KEY not in err
    for n in needles:
        assert n in err, err


def start():
    retrieve.load_templates()
    retrieve.startup_check()


def test_matching_setup_passes_silently(env, capsys):
    start()
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""
    assert list(retrieve.TEMPLATES) == ["search"]


def test_missing_info_template(env, capsys):
    (env.dir / "embedding_info.tql").unlink()
    refused(capsys, start, "embedding_info.tql is missing")


@pytest.mark.parametrize("rows", [[], [{"model": "m1", "dimension": DIM}] * 2])
def test_marker_row_count(env, capsys, rows):
    env.rows = rows
    refused(capsys, start, "database db1", f"returned {len(rows)} rows")


def test_model_mismatch(env, capsys):
    env.rows = [{"model": "other", "dimension": DIM}]
    refused(capsys, start, "database db1", "'other'", "'m1'")


def test_dimension_mismatch(env, capsys):
    env.rows = [{"model": "m1", "dimension": 8}]
    refused(capsys, start, "database db1", "dimension 8")


def test_dimension_true_is_not_one(env, capsys, monkeypatch):
    env.rows = [{"model": "m1", "dimension": True}]
    monkeypatch.setattr(config, "EMBEDDING_DIMENSIONS", 1)
    (env.dir / "search.tql").write_text(SEARCH.replace("vector(4,", "vector(1,"))
    env.schema = 'attribute embedding-1, value vector(1, "float32") @index(hnsw:cosine);'
    refused(capsys, start, "database db1", "dimension True")


def test_schema_without_vector_length(env, capsys):
    env.schema = 'attribute embedding-8, value vector(8, "float32") @index(hnsw:cosine);'
    refused(capsys, start, "database db1", 'vector(4, "float32")')


def test_template_with_other_vector_length(env, capsys):
    (env.dir / "search.tql").write_text(SEARCH.replace("vector(4,", "vector(8,"))
    refused(capsys, retrieve.load_templates, "search.tql", "vector length 8")


def test_template_without_k(env, capsys):
    (env.dir / "search.tql").write_text(SEARCH.replace("@K@", "5"))
    refused(capsys, retrieve.load_templates, "search.tql", "@K@")


def test_template_with_other_placeholder(env, capsys):
    (env.dir / "search.tql").write_text(SEARCH.replace("0.1", "@THRESHOLD@"))
    refused(capsys, retrieve.load_templates, "search.tql", "only the placeholder @K@")


@pytest.mark.parametrize("name", ["Bad Name.tql", "UPPER.tql", "a.b.tql"])
def test_bad_file_name(env, capsys, name):
    (env.dir / name).write_text(SEARCH)
    refused(capsys, retrieve.load_templates, f"template file name not allowed: {name}")


def test_candidates_and_other_files_are_skipped(env):
    (env.dir / "search.candidates.tql").write_text("match $x isa y;")
    (env.dir / "README.md").write_text("notes")
    retrieve.load_templates()
    assert list(retrieve.TEMPLATES) == ["search"]


def test_empty_api_key(env, capsys, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    refused(capsys, start, "OPENAI_API_KEY is not set")


def test_typedb_unreachable_after_retries(env, capsys):
    env.always_down = True
    refused(capsys, start, "typedb is not reachable")


def test_wait_loop_retries_connection_errors(env):
    env.connect_errors = 3
    start()
    assert env.list_calls == 4


def test_wait_loop_does_not_retry_http_errors(env, capsys):
    env.list_status = 400
    refused(capsys, start, "HTTP 400")
    assert env.list_calls == 1


BASE = ["--typedb-address", "http://x"]
FULL = ["--embedding-provider", "openai", "--embedding-model", "m", "--embedding-dimensions", "4",
        "--queries-dir", "q", "--database", "db1"]


def test_flags_full_set_is_accepted():
    a = server.parse_args(BASE + FULL + ["--database", "db2"])
    assert a.database == ["db1", "db2"] and a.embedding_dimensions == 4


def test_flags_without_search_are_accepted():
    assert server.parse_args(BASE).embedding_provider is None


@pytest.mark.parametrize("drop", ["--database", "--embedding-model", "--embedding-dimensions", "--queries-dir"])
def test_provider_needs_every_other_search_flag(drop, capsys):
    argv = list(FULL)
    i = argv.index(drop)
    del argv[i:i + 2]
    with pytest.raises(SystemExit) as e:
        server.parse_args(BASE + argv)
    assert e.value.code == 2
    assert drop in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--database", "--embedding-model", "--embedding-dimensions", "--queries-dir"])
def test_search_flag_without_provider_is_an_error(flag, capsys):
    argv = list(FULL)
    i = argv.index("--embedding-provider")
    del argv[i:i + 2]
    with pytest.raises(SystemExit) as e:
        server.parse_args(BASE + argv)
    assert e.value.code == 2


@pytest.mark.parametrize("dim", ["0", "65536", "-1"])
def test_dimensions_out_of_range(dim):
    argv = list(FULL)
    argv[argv.index("--embedding-dimensions") + 1] = dim
    with pytest.raises(SystemExit) as e:
        server.parse_args(BASE + argv)
    assert e.value.code == 2
